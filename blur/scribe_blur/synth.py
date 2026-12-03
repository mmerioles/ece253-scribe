"""Synthetic degradation and synthetic test pages for the SCRIBE blur module.

* :func:`degrade` implements the forward model  y = k * x + n  (proposal Eq. in
  Sec. 3 "Blur"), with reflect padding at the borders, optional additive white
  Gaussian noise and optional JPEG re-compression (phone cameras store JPEG).
* :func:`render_text_page` draws a **synthetic, handwriting-like** grayscale page
  with PIL.  It is *not* real handwriting -- it is a typeset font with
  per-character jitter, slight per-line rotation, thin strokes, optional faint
  ruled lines and optional low-contrast "pencil" ink.  It exists only so the
  unit tests and the demo have a deterministic, licence-free text image that
  shares the statistics the L0 prior relies on (sparse ink, sparse gradients,
  mostly blank paper).  Real evaluation uses the collected dataset / IAM.
"""
from __future__ import annotations

import functools
import os
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import fftconvolve

from .psf import ensure_odd_kernel, normalize_kernel

__all__ = ["degrade", "render_text_page", "to_float", "to_uint8", "DEFAULT_LINES"]

DEFAULT_LINES = [
    "ECE 253 - Lecture 7: Image Restoration",
    "y = k * x + n   (blur + noise model)",
    "Wiener: X = conj(K) Y / (|K|^2 + NSR)",
    "Richardson-Lucy: multiplicative update",
    "Blind: alternate x-step and k-step,",
    "coarse-to-fine, L0 prior on x and grad x",
    "HW due Friday! bring calculator",
    "Note: ringing near strong edges...",
]

_FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu",
              "/usr/share/fonts/TTF", "/usr/share/fonts"]
_FONT_PREFS = ["DejaVuSerif-Italic.ttf", "DejaVuSans-Oblique.ttf",
               "DejaVuSans-ExtraLight.ttf", "DejaVuSans.ttf", "DejaVuSerif.ttf"]


def to_float(img: np.ndarray) -> np.ndarray:
    """Convert an image to float64 in [0, 1].

    Integer dtypes are divided by their type maximum (uint8 -> /255,
    uint16 -> /65535, ...); booleans become 0/1.  Float inputs are returned
    as float64 unchanged, but a float image whose maximum exceeds 1.5 (i.e. a
    0-255 image stored as float) raises ``ValueError`` instead of being
    silently mis-scaled -- every public entry point of the package routes its
    input through this function.  The tolerance up to 1.5 (rather than
    exactly 1) exists because legitimate [0, 1] images overshoot slightly
    after bicubic resizing or deconvolution; callers clip where it matters.
    """
    img = np.asarray(img)
    if img.dtype == np.bool_:
        return img.astype(np.float64)
    if np.issubdtype(img.dtype, np.integer):
        return img.astype(np.float64) / float(np.iinfo(img.dtype).max)
    out = img.astype(np.float64)
    if out.size and np.nanmax(out) > 1.5:
        raise ValueError("float image must be scaled to [0, 1] (got max %.3g); divide by 255 first"
                         % float(np.nanmax(out)))
    return out


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Clip a float image in [0, 1] and convert to uint8."""
    return np.clip(np.round(np.asarray(img, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)


@functools.lru_cache(maxsize=256)
def _load_font(fp: str | None, size: int):
    """Cached ``ImageFont.truetype`` (jittered glyph sizes reuse the same handful of fonts)."""
    if fp is None:
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(fp, size)
    except OSError:
        return ImageFont.load_default()


def _find_font(font_path: str | None) -> str | None:
    if font_path is not None and os.path.exists(font_path):
        return font_path
    for d in _FONT_DIRS:
        for name in _FONT_PREFS:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


def degrade(img: np.ndarray, kernel: np.ndarray, noise_sigma: float = 0.0,
            jpeg_quality: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply the blur forward model  y = k * x + n  to an image.

    Parameters
    ----------
    img : (H, W) or (H, W, C) array
        Sharp image, float in [0, 1] (uint8 is converted).
    kernel : (kh, kw) array
        Blur PSF (normalised to sum 1 inside this function; a zero/negative
        kernel falls back to a delta).  Even sides are zero-padded to odd by
        :func:`scribe_blur.psf.ensure_odd_kernel` so the centre convention
        matches ``psf2otf``.  True convolution (the kernel is flipped),
        matching ``scipy.signal.convolve``.
    noise_sigma : float
        Standard deviation of additive white Gaussian noise, in [0, 1] units
        (e.g. 0.01 ~ 2.5 grey levels of 255).
    jpeg_quality : int, optional
        If given (1-100), the result is JPEG-encoded/decoded with OpenCV at
        that quality to mimic phone storage.  Applied after the noise.
    rng : numpy Generator, optional
        Noise source; ``np.random.default_rng(0)`` if omitted and noise > 0.

    Returns
    -------
    y : float64 array, same shape as ``img``, clipped to [0, 1].

    Notes
    -----
    Borders are handled by reflect-padding ``img`` by half the kernel size on
    each side before a 'valid' FFT convolution, so the output has the same size
    as the input and no dark vignette (numpy's reflect mode repeats the
    reflection when the kernel is larger than the image).  A delta kernel
    with zero noise returns the input unchanged (up to float rounding).
    """
    x = to_float(img)
    if x.ndim not in (2, 3):
        raise ValueError(f"img must be 2-D or 3-D, got shape {x.shape}")
    k = normalize_kernel(ensure_odd_kernel(kernel))
    ph, pw = k.shape[0] // 2, k.shape[1] // 2
    if x.ndim == 2:
        xp = np.pad(x, ((ph, k.shape[0] - 1 - ph), (pw, k.shape[1] - 1 - pw)), mode="reflect")
        y = fftconvolve(xp, k, mode="valid")
    else:
        xp = np.pad(x, ((ph, k.shape[0] - 1 - ph), (pw, k.shape[1] - 1 - pw), (0, 0)), mode="reflect")
        y = fftconvolve(xp, k[:, :, None], mode="valid")
    if noise_sigma > 0:
        if rng is None:
            rng = np.random.default_rng(0)
        y = y + rng.normal(0.0, noise_sigma, size=y.shape)
    y = np.clip(y, 0.0, 1.0)
    if jpeg_quality is not None:
        q = int(np.clip(jpeg_quality, 1, 100))
        u8 = to_uint8(y)
        if u8.ndim == 3:  # OpenCV expects BGR; the channel order round-trips unchanged
            u8 = np.ascontiguousarray(u8[:, :, ::-1])
        ok, buf = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RuntimeError("cv2.imencode failed")
        dec = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if dec.ndim == 3:
            dec = dec[:, :, ::-1]
        y = to_float(dec)
    return y


def render_text_page(text_lines: Sequence[str] | None = None, size=(512, 640),
                     font_path: str | None = None, stroke_jitter: bool = True,
                     pencil: bool = False, ruled: bool = False,
                     rng: np.random.Generator | None = None, font_size: int | None = None,
                     margin: int = 24, fill_page: bool = True,
                     line_spacing: float = 1.7) -> np.ndarray:
    """Render a SYNTHETIC handwriting-like grayscale text page (for tests/demo).

    This is typeset text (DejaVu Serif Italic / Sans Oblique by default), not
    real handwriting.  To get closer to the statistics of notes it adds:

    * per-character vertical jitter and size variation and a small random
      rotation of each line (``stroke_jitter=True``),
    * thin strokes (regular font weight, dark ink ~0.05-0.15 for pen),
    * optional faint ruled lines every text row (``ruled=True``),
    * optional "pencil" ink: lower contrast (grey ~0.35-0.55) with per-pixel
      graphite texture, so the page is *not* two-tone (``pencil=True``).

    Parameters
    ----------
    text_lines : list of str, optional
        Lines to draw; defaults to :data:`DEFAULT_LINES`.  Lines are wrapped
        cyclically until the page is full.
    size : (H, W)
        Output size in pixels.
    font_path : str, optional
        TTF path; defaults to the first available DejaVu font.
    rng : numpy Generator, optional
        Seeded generator for reproducible jitter (default seed 0).
    font_size : int, optional
        Font pixel size (default: ~H/22, clipped to [12, 48]).
    margin : int
        Left/top margin in pixels.
    fill_page : bool
        If True (default) lines are wrapped cyclically until the page is
        full; if False exactly ``len(text_lines)`` lines are drawn (so the
        drawn lines match a ground-truth transcription one-to-one).
    line_spacing : float
        Row pitch as a multiple of the font size (1.7 is tight and lets
        descenders touch the next row, as in real notes; 2.0+ keeps rows apart).

    Returns
    -------
    page : (H, W) float64 array in [0, 1], paper ~1.0, ink dark.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if text_lines is None:
        text_lines = DEFAULT_LINES
    H, W = int(size[0]), int(size[1])
    if font_size is None:
        font_size = int(np.clip(H / 22, 12, 48))
    fp = _find_font(font_path)
    font = _load_font(fp, font_size)

    line_h = int(font_size * line_spacing)
    # Draw ink as a "coverage" map in [0,1] (1 = fully inked), then compose.
    page_ink = np.zeros((H, W), dtype=np.float64)
    n_lines = max(1, (H - 2 * margin) // line_h)
    if not fill_page:
        n_lines = min(n_lines, len(text_lines))
    for li in range(n_lines):
        text = text_lines[li % len(text_lines)]
        # Render this line onto its own canvas (with slack for rotation)
        canvas_w = W + 2 * font_size
        canvas_h = line_h + 2 * font_size
        canvas = Image.new("L", (canvas_w, canvas_h), 0)
        draw = ImageDraw.Draw(canvas)
        x = font_size
        base_y = font_size
        for ch in text:
            if stroke_jitter:
                fs = int(round(font_size * rng.uniform(0.9, 1.1)))
                f_ch = _load_font(fp, fs)
                dy = rng.normal(0, font_size * 0.04)
            else:
                f_ch, dy = font, 0.0
            draw.text((x, base_y + dy), ch, fill=255, font=f_ch)
            try:
                adv = f_ch.getlength(ch)
            except AttributeError:  # very old Pillow
                adv = f_ch.getsize(ch)[0]
            x += adv * (rng.uniform(0.95, 1.08) if stroke_jitter else 1.0) + (1 if ch == " " else 0)
            if x > canvas_w - 2 * font_size:
                break
        if stroke_jitter:
            ang = rng.normal(0, 0.6)  # degrees
            canvas = canvas.rotate(ang, resample=Image.BILINEAR, expand=False)
        ink = np.asarray(canvas, dtype=np.float64) / 255.0
        # Paste into the page at the row position (with small left jitter)
        y0 = margin + li * line_h - font_size // 2
        x0 = margin + (int(rng.integers(-3, 4)) if stroke_jitter else 0)
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(H, y0 + canvas_h), min(W, x0 + canvas_w)
        if ye <= ys or xe <= xs:
            continue
        crop = ink[(ys - y0):(ye - y0), (xs - x0):(xe - x0)]
        page_ink[ys:ye, xs:xe] = np.maximum(page_ink[ys:ye, xs:xe], crop)

    # Paper: near-white with a hint of texture
    paper = 1.0 - rng.uniform(0.0, 0.02, size=(H, W)) * 0.5
    if ruled:
        rule_val = 0.78  # faint blue-ish line rendered in grey
        for li in range(n_lines + 1):
            yr = margin + li * line_h + int(font_size * 1.5)  # approx. text baseline
            if 0 <= yr < H:
                paper[yr, :] = np.minimum(paper[yr, :], rule_val)
                if yr + 1 < H:
                    paper[yr + 1, :] = np.minimum(paper[yr + 1, :], (rule_val + 1.0) / 2)
    if pencil:
        # graphite: mid-grey ink with strong per-pixel texture -> not two-tone
        ink_val = rng.uniform(0.30, 0.55, size=(H, W))
        coverage = page_ink * rng.uniform(0.6, 1.0, size=(H, W))
    else:
        ink_val = rng.uniform(0.03, 0.15, size=(H, W))
        coverage = page_ink
    page = paper * (1.0 - coverage) + ink_val * coverage
    return np.clip(page, 0.0, 1.0)
