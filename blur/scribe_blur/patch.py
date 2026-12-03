"""High-ink patch selection for kernel estimation (SCRIBE project modification (ii)).

Most of a notebook page is blank paper.  Blind kernel estimation on a blank
or nearly blank region is degenerate (any kernel explains a constant image),
and running it on the whole page is slow.  Following the proposal we instead
estimate the kernel on one or a few automatically selected windows that
maximise

    score = ink_density * gradient_energy * (1 - ruled_line_penalty)

where

* ``ink_density``    = fraction of pixels darker than the Otsu threshold
  (i.e. the inverted Otsu mask; a page with no ink gives ~0),
* ``gradient_energy`` = mean Sobel gradient magnitude inside the window
  (favours sharp, high-contrast strokes over faint smudges),
* ``ruled_line_penalty`` down-weights windows whose gradient energy is
  dominated by horizontal edges (vertical derivative), which is what ruled
  lines look like: a patch whose energy is > ``ruled_frac`` horizontal is
  multiplied by ``ruled_weight``.  The penalty is only a heuristic;
  ruled-line removal proper is handled elsewhere in the pipeline.

Window sums are computed with box filters so the full-page scan is O(N);
pages larger than ~1000 px are scored on a 2-4x area-downsampled copy and the
window coordinates are rescaled (``downsample='auto'``), which keeps a
12 MP page under a second.
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .synth import to_float


def threshold_otsu(image):
    """Otsu threshold (skimage-compatible drop-in, uses OpenCV so the team uv
    environment needs no scikit-image). Works on float or integer arrays."""
    a = np.asarray(image, dtype=np.float64).ravel()
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return lo
    q = np.clip(((a - lo) / (hi - lo) * 255.0).round(), 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(q, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return lo + (t / 255.0) * (hi - lo)


__all__ = ["select_high_ink_patch", "patch_scores"]


def _to_gray_float(img: np.ndarray) -> np.ndarray:
    img = to_float(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {img.shape}")
    if img.ndim == 3:
        img = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return img


def patch_scores(img: np.ndarray, patch_size, ruled_frac: float = 0.8, ruled_weight: float = 0.2):
    """Dense score map for every top-left window position.

    Returns ``(score, ink, grad, horiz_frac)`` maps of shape
    ``(H - h + 1, W - w + 1)``; ``score[y, x]`` is the score of the window with
    top-left corner ``(y, x)``.  See the module docstring for the definition.
    """
    g = _to_gray_float(img)
    H, W = g.shape
    if np.isscalar(patch_size):
        ph = pw = int(patch_size)
    else:
        ph, pw = int(patch_size[0]), int(patch_size[1])
    ph, pw = min(ph, H), min(pw, W)

    # ink mask (dark = ink); Otsu on the whole page
    t = threshold_otsu(g) if g.max() > g.min() else g.max()
    ink = (g < t).astype(np.float64)

    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)

    def box(a):
        # mean over each (ph, pw) window; anchor at top-left; output cropped to valid positions
        s = cv2.boxFilter(a, cv2.CV_64F, (pw, ph), anchor=(0, 0), normalize=True,
                          borderType=cv2.BORDER_CONSTANT)
        return s[:H - ph + 1, :W - pw + 1]

    ink_d = box(ink)
    grad_e = box(mag)
    e_h = box(gy ** 2)   # energy of horizontal edges (vertical derivative)
    e_v = box(gx ** 2)
    horiz_frac = e_h / np.maximum(e_h + e_v, 1e-12)
    score = ink_d * grad_e
    score = np.where(horiz_frac > ruled_frac, score * ruled_weight, score)
    return score, ink_d, grad_e, horiz_frac


def _auto_downsample(H: int, W: int) -> int:
    return int(np.clip(round(max(H, W) / 1000.0), 1, 4))


def select_high_ink_patch(img: np.ndarray, patch_size, n: int = 1, stride: int | None = None,
                          ruled_frac: float = 0.8, ruled_weight: float = 0.2,
                          max_overlap: float = 0.25, downsample="auto") -> List[Tuple[int, int, int, int]]:
    """Return the ``n`` best windows for kernel estimation as ``(y0, x0, h, w)``.

    Parameters
    ----------
    img : (H, W) or (H, W, 3) image, float in [0, 1] or uint8; white paper,
        dark ink.
    patch_size : int or (h, w)
        Window size in pixels (should be several times the kernel size;
        256 is a reasonable default for 21-41 px kernels).
    n : int
        Number of windows to return (greedy, non-maximum suppressed).
    stride : int, optional
        Candidate grid step; default ``patch_size // 4``.  Smaller = finer
        search, slower.
    ruled_frac, ruled_weight : float
        Ruled-line penalty: windows whose gradient energy is more than
        ``ruled_frac`` horizontal get their score multiplied by ``ruled_weight``.
    max_overlap : float
        Maximum allowed intersection-over-union between returned windows.
    downsample : int or 'auto'
        Integer factor by which the page is area-downsampled before scoring
        (coordinates are rescaled back).  'auto' = 1 for pages up to ~1500 px,
        2-4 for larger ones.

    Returns
    -------
    list of (y0, x0, h, w) tuples sorted by decreasing score (length <= n),
    in full-resolution pixel coordinates.
    """
    g = _to_gray_float(img)
    H, W = g.shape
    if np.isscalar(patch_size):
        ph = pw = int(patch_size)
    else:
        ph, pw = int(patch_size[0]), int(patch_size[1])
    ph, pw = min(ph, H), min(pw, W)
    if stride is None:
        stride = max(1, min(ph, pw) // 4)
    ds = _auto_downsample(H, W) if downsample == "auto" else max(1, int(downsample))
    if ds > 1:
        g_s = cv2.resize(g, (max(1, W // ds), max(1, H // ds)), interpolation=cv2.INTER_AREA)
        ph_s, pw_s = max(1, ph // ds), max(1, pw // ds)
        picks = select_high_ink_patch(g_s, (ph_s, pw_s), n=n, stride=max(1, stride // ds),
                                      ruled_frac=ruled_frac, ruled_weight=ruled_weight,
                                      max_overlap=max_overlap, downsample=1)
        out = []
        for y0, x0, _, _ in picks:
            y0, x0 = min(y0 * ds, H - ph), min(x0 * ds, W - pw)
            out.append((int(y0), int(x0), ph, pw))
        return out
    score, _, _, _ = patch_scores(g, (ph, pw), ruled_frac, ruled_weight)
    ys = np.arange(0, score.shape[0], stride)
    xs = np.arange(0, score.shape[1], stride)
    # always include the last valid position so the right/bottom edge is covered
    if ys[-1] != score.shape[0] - 1:
        ys = np.append(ys, score.shape[0] - 1)
    if xs[-1] != score.shape[1] - 1:
        xs = np.append(xs, score.shape[1] - 1)
    cand = [(score[y, x], y, x) for y in ys for x in xs]
    cand.sort(key=lambda c: -c[0])

    def iou(a, b):
        ay, ax = a
        by, bx = b
        ih = max(0, min(ay + ph, by + ph) - max(ay, by))
        iw = max(0, min(ax + pw, bx + pw) - max(ax, bx))
        inter = ih * iw
        return inter / (2 * ph * pw - inter)

    chosen: List[Tuple[int, int, int, int]] = []
    for s, y, x in cand:
        if len(chosen) >= n:
            break
        if all(iou((y, x), (cy, cx)) <= max_overlap for cy, cx, _, _ in chosen):
            chosen.append((int(y), int(x), ph, pw))
    return chosen
