"""Blind text deblurring with an L0 intensity-and-gradient prior.

Python port of

    J. Pan, Z. Hu, Z. Su, M.-H. Yang, "Deblurring Text Images via
    L0-Regularized Intensity and Gradient Prior", CVPR 2014.

The method alternately minimises (paper Eq. 4 / proposal Eq. "pan")

    min_{x,k}  ||x * k - y||^2  +  sigma ||x||_0  +  lambda ||grad x||_0  +  gamma ||k||^2

over the latent image ``x`` and the kernel ``k``, coarse-to-fine.

Implementation notes (where this port deviates from, or has to pin down, the
MATLAB reference code ``L0Deblur_whole.m`` / ``blind_deconv_main.m``):

* **Ink-positive convention.**  The paper's intensity prior ``||x||_0``
  counts the non-zero pixels of ``x`` and is motivated by the two peaks (near
  0 and near 255) of a clean text histogram; applied to a white-paper image
  it hard-thresholds the *dark* pixels (ink) towards 0.  This port instead
  runs kernel estimation on the inverted image ``1 - y`` (ink bright, paper
  ~0), so the prior pushes the *paper* side (and ringing on it) to exactly
  zero while the sparse ink is left free -- the choice that matches the
  "mostly blank page" model of the proposal and that the TPAMI'17 extension
  of the paper sanctions.  It only changes which side is hard-thresholded:
  because ``k`` sums to 1, ``k * (1 - x) = 1 - k * x``, so neither the
  forward model nor the kernel is affected, and the final non-blind step is
  applied to the original ``y``.
* **Latent image (x-step)** -- :func:`l0_latent`: half-quadratic splitting
  with auxiliary ``u`` (intensity) and ``g = (gh, gv)`` (gradients), both
  updated by hard thresholding (paper Eqs. 9-11), and a closed-form FFT
  x-update (paper Eq. 12).  The penalty weights ``beta_u`` and ``beta_g``
  grow geometrically by ``kappa = 2`` (``beta_u``: 2*sigma -> 8,
  ``beta_g``: 2*lambda -> 1e5), nested exactly as in the reference code.
* **Kernel (k-step)** -- :func:`estimate_psf`: least squares in the gradient
  domain (paper Eq. 13), ``min_k ||grad x * k - grad y||^2 + gamma ||k||^2``,
  solved by conjugate gradients with FFT-based operator application and the
  kernel constrained to its ``kernel_size`` support (as ``estimate_psf.m``
  does; a plain FFT division would not respect the support).  Afterwards
  entries below 5 % of the maximum are zeroed, 8-connected components whose
  mass is below ``cc_min_mass`` are removed, negatives are clipped and the
  kernel is renormalised to sum 1.
* **Gradient selection** -- :func:`select_gradients`: before the k-step the
  latent gradients are thresholded so that each of four orientation bins
  keeps at least ``2 * kernel_size**2`` pixels (Xu & Jia, ECCV 2010, used by
  the reference code as ``threshold_pxpy_v1``); the threshold decays by 1.1
  per iteration.
* **Coarse-to-fine**: pyramid with scale factor ``1/sqrt(2)``; with
  ``levels=None`` the number of levels follows the reference rule (coarsest
  kernel ~5 px, ``blind_deconv.m``); ``iters`` (default 5) x/k alternations
  per level; ``sigma`` and ``lambda`` are divided by 1.1 after every
  alternation (floor 1e-4) and carried over between levels.  Images are
  downsampled with area averaging (OpenCV ``INTER_AREA``) instead of the
  reference Gaussian + bicubic.
* **Boundaries**: the blurred image is reflect-padded by one kernel size and
  edge-tapered (:func:`scribe_blur.nonblind.pad_for_fft`) in place of
  ``wrap_boundary_liu``.  Using the un-padded image with circular wrap for the
  k-step (as the reference does) was clearly worse on our small crops.
* **Final non-blind step** (:func:`deblur`): by default the hyper-Laplacian
  deconvolution of Krishnan & Fergus 2009
  (:func:`scribe_blur.nonblind.hyper_laplacian_deconv`, ``alpha = 2/3``,
  ``lam = 1e-3``); Pan et al.'s own ringing-removal scheme
  (:func:`final_restoration`: TV result minus the bilateral-filtered
  difference to the L0 result) is available as ``final='pan'``, as are
  Richardson-Lucy (``'rl'``) and the L0 latent estimator alone (``'l0'``,
  two-tone output).  On our synthetic pages 'hyper' was ~2 dB better than
  'pan'.

Two changes to the reference pyramid were needed to make the alternation
converge on *thin-stroke* text (our synthetic pages have 1-2 px strokes,
much thinner than the printed text of the paper; both are on by default and
can be switched off to recover the reference behaviour):

* ``interior_only=True``: the k-step residual is restricted to the real image
  area (the synthetic padding ring is given zero weight) -- the reference
  fits the ring as if it were observed data.
* ``init_from_latent=True``: when moving to a finer level the kernel is
  re-estimated from the *bicubically upsampled latent image* of the coarser
  level instead of being obtained by interpolating the coarse kernel.  A thin
  line kernel loses ~10 % NCC when interpolated 15 -> 21 px even without any
  estimation error; sharp strokes survive interpolation much better.

Hyper-parameters: the paper parametrises the prior as
``lambda (sigma ||x||_0 + ||grad x||_0)`` with ``lambda = 4e-3`` and
``sigma = 1`` (Pan et al. 2014, Sec. 5 "Experimental settings"); the reference
code equivalently uses ``lambda_pixel = lambda_grad = 4e-3``.  This port's
``sigma`` is the paper's product ``lambda * sigma = 4e-3`` (the weight on
``||x||_0``), so the hard-threshold on intensities is ``sigma / beta_u``,
identical to the paper's ``lambda sigma / beta``; ``lam`` is the weight on
``||grad x||_0``; ``gamma = 2`` is the reference k-step Tikhonov weight.
They are exposed
because the SCRIBE "handwriting-tuned" variant re-tunes them and, with
``pencil_adapt=True``, weakens the intensity prior automatically when the page
is not two-tone (pencil).  ``patch=(y0, x0, h, w)`` estimates the kernel on a
sub-window only (see :mod:`scribe_blur.patch`) and then deconvolves the whole
image under a spatially uniform blur assumption.

Synthetic sanity check (256x256 crop of a synthetic page, 11 px / 30 deg motion
blur, kernel support 21, noise 0.005; ``levels=4, iters=8, beta_g_max=1e3``):
kernel NCC ~0.93, PSNR 14.6 dB (blurred) -> ~20 dB.  A noisier crop
(sigma_n = 0.01) only reached NCC ~0.84 and did not beat the blurred PSNR.
These are not evaluation results.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import warnings

import cv2
import numpy as np
import scipy.fft as sfft
from scipy.ndimage import label as nd_label

from . import nonblind
from .nonblind import crop_from_fft, pad_for_fft, psf2otf, psf2otf_r
from .psf import center_kernel, ensure_odd_kernel, normalize_kernel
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


__all__ = [
    "PAPER_SIGMA",
    "PAPER_LAMBDA",
    "PAPER_GAMMA",
    "l0_latent",
    "select_gradients",
    "estimate_psf",
    "otsu_separability",
    "pencil_sigma_scale",
    "estimate_kernel",
    "final_restoration",
    "deblur",
]

#: Text-image default from Pan et al. (CVPR 2014): weight of ||x||_0 (= paper's lambda*sigma).
PAPER_SIGMA = 4e-3
#: Text-image defaults from Pan et al. (CVPR 2014): weight of ||grad x||_0.
PAPER_LAMBDA = 4e-3
#: Tikhonov weight on the kernel in the k-step (reference code: 2).
PAPER_GAMMA = 2.0

_WORKERS = 2  # scipy.fft thread count (2 CPUs available)


def _fft2(a):
    return sfft.fft2(a, workers=_WORKERS)


def _ifft2(a):
    return np.real(sfft.ifft2(a, workers=_WORKERS))


def _rfft2(a):
    return sfft.rfft2(a, workers=_WORKERS)


def _irfft2(a, shape):
    return sfft.irfft2(a, s=shape, workers=_WORKERS)


def _psf2otf_r(k: np.ndarray, shape) -> np.ndarray:
    """Half-spectrum (rfft2) OTF of an (odd-padded) kernel; see :func:`nonblind.psf2otf_r`."""
    return psf2otf_r(k, shape)


def _odd(n: int) -> int:
    n = int(max(1, n))
    return n if n % 2 == 1 else n + 1


def _to_gray(img: np.ndarray) -> np.ndarray:
    """Float64 luminance in [0, 1]; integer inputs are scaled, out-of-range floats raise."""
    img = to_float(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {img.shape}")
    if img.ndim == 3:
        if img.shape[2] == 1:
            return img[..., 0]
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return img


# ----------------------------------------------------------------------------
# (a) latent image estimation
# ----------------------------------------------------------------------------
def l0_latent(y: np.ndarray, k: np.ndarray, sigma: float, lam: float, kappa: float = 2.0,
              beta_u_max: float = 8.0, beta_g_max: float = 1e5, pad: int | None = None) -> np.ndarray:
    """Latent image x-step of Pan et al. 2014 (paper Alg. 1, ``L0Deblur_whole.m``).

    Solves  min_x ||x*k - y||^2 + sigma ||x||_0 + lam ||grad x||_0  by
    half-quadratic splitting:

        min_{x,u,g} ||x*k - y||^2 + beta_u ||x - u||^2 + beta_g ||grad x - g||^2
                    + sigma ||u||_0 + lam ||g||_0

    * u-step (Eq. 10):  u = x  where x^2 >= sigma/beta_u, else 0
    * g-step (Eq. 11):  g = grad x  where |grad x|^2 >= lam/beta_g, else 0
    * x-step (Eq. 12):  X = (conj(K) Y + beta_u U + beta_g (conj(Fh) Gh + conj(Fv) Gv))
                            / (|K|^2 + beta_u + beta_g (|Fh|^2 + |Fv|^2))

    with ``beta_u`` increased by ``kappa`` from ``2*sigma`` to ``beta_u_max``
    and, nested inside it, ``beta_g`` from ``2*lam`` to ``beta_g_max``.

    Parameters
    ----------
    y : (H, W) float image.  For the intensity prior to be meaningful the
        background must be ~0 (pass the *inverted* page, ink bright).
    k : PSF summing to 1.
    sigma, lam : float
        L0 weights on intensity and gradient (``sigma = 0`` disables the
        intensity prior, giving the Xu et al. 2013 L0-gradient restoration).
    kappa : float
        Growth factor for both penalty weights (reference: 2).
    pad : int, optional
        Reflect/taper padding (default: one kernel size).  Set to 0 if ``y``
        is already padded.

    Returns
    -------
    x : (H, W) float array (not clipped).

    Cost: each inner step is three real 2-D FFTs of the padded image; with the
    reference schedule (``beta_g_max=1e5``) there are ~10 x 24 = 240 steps,
    i.e. ~1 s for a 300x300 image and ~15 s for a 1200x1600 page.
    ``beta_g_max=1e3`` (17 inner steps) is 30 % cheaper and was as good in
    our synthetic checks.
    """
    y = to_float(y)
    if y.ndim != 2:
        raise ValueError("l0_latent expects a 2-D image")
    k = normalize_kernel(ensure_odd_kernel(k))
    if pad is None:
        pad = max(k.shape)
    yp = pad_for_fft(y, pad)
    shape = yp.shape
    # real-input FFTs (half spectrum) for the hot loop
    K = _psf2otf_r(k, shape)
    Fh = _psf2otf_r(np.array([[1.0, -1.0]]), shape)
    Fv = _psf2otf_r(np.array([[1.0], [-1.0]]), shape)
    Y = _rfft2(yp)
    normin1 = np.conj(K) * Y
    den_k = np.abs(K) ** 2
    den_g = np.abs(Fh) ** 2 + np.abs(Fv) ** 2
    Fh_c, Fv_c = np.conj(Fh), np.conj(Fv)

    S = yp.copy()
    beta_u = 2.0 * sigma if sigma > 0 else beta_u_max  # sigma=0 -> single pass, no u term
    while True:
        if sigma > 0:
            u = np.where(S ** 2 < sigma / beta_u, 0.0, S)
            U_term = beta_u * _rfft2(u)
            bu = beta_u
        else:
            U_term, bu = 0.0, 0.0
        beta_g = 2.0 * lam
        while beta_g < beta_g_max:
            # forward differences with circular wrap (consistent with the OTFs)
            h = np.roll(S, -1, axis=1) - S
            v = np.roll(S, -1, axis=0) - S
            small = (h ** 2 + v ** 2) < lam / beta_g
            h[small] = 0.0
            v[small] = 0.0
            num = normin1 + U_term + beta_g * (Fh_c * _rfft2(h) + Fv_c * _rfft2(v))
            den = den_k + bu + beta_g * den_g
            S = _irfft2(num / den, shape)
            beta_g *= kappa
        beta_u *= kappa
        if sigma <= 0 or beta_u >= beta_u_max:
            break
    return crop_from_fft(S, pad, y.shape)


# ----------------------------------------------------------------------------
# gradient selection (Xu & Jia 2010, as used by the reference code)
# ----------------------------------------------------------------------------
def _grad_valid(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Forward differences cropped to a common (H-1, W-1) size (no wrap-around)."""
    gx = (img[:, 1:] - img[:, :-1])[:-1, :]
    gy = (img[1:, :] - img[:-1, :])[:, :-1]
    return gx, gy


def select_gradients(latent: np.ndarray, kernel_size: int, threshold: float | None = None,
                     decay: float = 1.1) -> Tuple[np.ndarray, np.ndarray, float]:
    """Keep only salient gradients of the latent image for kernel estimation.

    Follows ``threshold_pxpy_v1`` (Xu & Jia, "Two-phase kernel estimation for
    robust motion deblurring", ECCV 2010): gradient magnitudes are quantised
    into four orientation bins and the threshold is the smallest value such
    that every bin keeps at least ``2 * kernel_size**2`` pixels (capped at an
    eighth of the image so tiny coarse levels keep some selectivity).
    Gradients below the threshold are set to zero.  On later calls pass the
    returned ``threshold``; it is divided by ``decay`` each time so more
    gradients are admitted as the kernel improves.

    NOTE: the reference ``threshold_pxpy_v1.m`` could not be consulted while
    writing this port; the choice of the *minimum* over the per-bin
    thresholds and the ``2 * kernel_size**2`` count are reconstructed from
    the Xu & Jia paper and should be verified against the MATLAB file.

    Returns ``(gx, gy, next_threshold)``; ``gx, gy`` have shape ``(H-1, W-1)``.
    """
    gx, gy = _grad_valid(latent)
    mag = gx ** 2 + gy ** 2
    if threshold is None:
        n_keep = int(2 * kernel_size ** 2)
        n_keep = max(1, min(n_keep, mag.size // 8))
        ang = np.mod(np.arctan2(gy, gx), np.pi)  # orientation in [0, pi)
        bins = np.minimum((ang / (np.pi / 4)).astype(int), 3)
        ths = []
        for b in range(4):
            m = mag[bins == b]
            if m.size == 0:
                continue
            kth = min(n_keep, m.size) - 1
            ths.append(np.partition(m, m.size - 1 - kth)[m.size - 1 - kth])
        threshold = float(min(ths)) if ths else 0.0
    drop = mag < threshold
    gx = np.where(drop, 0.0, gx)
    gy = np.where(drop, 0.0, gy)
    return gx, gy, threshold / decay


# ----------------------------------------------------------------------------
# (b) kernel estimation
# ----------------------------------------------------------------------------
def _otf2psf(F: np.ndarray, psf_size: Tuple[int, int]) -> np.ndarray:
    """Inverse of :func:`psf2otf`: iFFT and crop the centred ``psf_size`` window."""
    p = _ifft2(F)
    kh, kw = psf_size
    p = np.roll(p, (kh // 2, kw // 2), axis=(0, 1))
    return p[:kh, :kw]


def _clean_kernel(k: np.ndarray, rel_thresh: float = 0.05, cc_min_mass: float = 0.1) -> np.ndarray:
    """Threshold, remove light connected components, clip, normalise (reference post-processing)."""
    k = np.where(k < rel_thresh * k.max(), 0.0, k) if k.max() > 0 else k
    k = np.clip(k, 0.0, None)
    s = k.sum()
    if s <= 0:
        out = np.zeros_like(k)
        out[k.shape[0] // 2, k.shape[1] // 2] = 1.0
        return out
    k = k / s
    if cc_min_mass > 0:
        lab, n = nd_label(k > 0, structure=np.ones((3, 3)))
        if n > 1:
            masses = np.array([k[lab == i].sum() for i in range(1, n + 1)])
            keep = masses >= cc_min_mass
            if not keep.any():
                keep[np.argmax(masses)] = True
            for i in range(n):
                if not keep[i]:
                    k[lab == (i + 1)] = 0.0
            k = k / k.sum()
    return k


def estimate_psf(bx: np.ndarray, by: np.ndarray, lx: np.ndarray, ly: np.ndarray,
                 psf_size: Tuple[int, int], gamma: float = PAPER_GAMMA, cg_iters: int = 20,
                 cg_tol: float = 1e-5, weight: np.ndarray | None = None) -> np.ndarray:
    """Kernel k-step (paper Eq. 13, ``estimate_psf.m``).

    Solves   min_k  ||lx * k - bx||^2 + ||ly * k - by||^2 + gamma ||k||^2
    for a kernel of support ``psf_size`` by conjugate gradients, where
    ``(bx, by)`` are gradients of the blurred image and ``(lx, ly)`` the
    (selected) gradients of the current latent image.  The normal-equation
    operator  A k = sum_i conj(L_i) L_i k + gamma k  is applied with FFTs and
    cropped back to the kernel support each iteration.  The raw solution is
    then thresholded at 5 % of its maximum, clipped and normalised to sum 1.

    ``weight`` (optional, same shape as ``bx``, values in [0, 1]) weights the
    residual per pixel, e.g. to ignore a synthetic padding ring:
    ``||W^(1/2) (lx * k - bx)||^2``.  The operator becomes
    ``A k = sum_i L_i^T W L_i k + gamma k``.
    """
    shape = bx.shape
    LX, LY = _fft2(lx), _fft2(ly)

    if weight is None:
        BX, BY = _fft2(bx), _fft2(by)
        b = _otf2psf(np.conj(LX) * BX + np.conj(LY) * BY, psf_size)
        M = np.abs(LX) ** 2 + np.abs(LY) ** 2

        def A(kk):
            return _otf2psf(M * psf2otf(kk, shape), psf_size) + gamma * kk
    else:
        W = np.asarray(weight, dtype=np.float64)
        b = _otf2psf(np.conj(LX) * _fft2(W * bx) + np.conj(LY) * _fft2(W * by), psf_size)

        def A(kk):
            Kf = psf2otf(kk, shape)
            rx = W * _ifft2(LX * Kf)
            ry = W * _ifft2(LY * Kf)
            return _otf2psf(np.conj(LX) * _fft2(rx) + np.conj(LY) * _fft2(ry), psf_size) + gamma * kk

    k = np.full(psf_size, 1.0 / (psf_size[0] * psf_size[1]))
    r = b - A(k)
    p = r.copy()
    rs = np.vdot(r, r)
    for _ in range(cg_iters):
        if np.sqrt(rs) < cg_tol:
            break
        Ap = A(p)
        alpha = rs / max(np.vdot(p, Ap), 1e-30)
        k = k + alpha * p
        r = r - alpha * Ap
        rs_new = np.vdot(r, r)
        p = r + (rs_new / rs) * p
        rs = rs_new
    k = np.where(k < 0.05 * k.max(), 0.0, k) if k.max() > 0 else np.zeros_like(k)
    k = np.clip(k, 0, None)
    s = k.sum()
    if s <= 0:
        k = np.zeros(psf_size)
        k[psf_size[0] // 2, psf_size[1] // 2] = 1.0
        return k
    return k / s


# ----------------------------------------------------------------------------
# project modification: pencil adaptation
# ----------------------------------------------------------------------------
def otsu_separability(img: np.ndarray) -> Dict[str, float]:
    """Two-class (Otsu) histogram statistics used as a cheap bimodality test.

    Returns a dict with

    * ``t``    - Otsu threshold,
    * ``gap``  - difference of the class means (light paper minus dark ink),
                 i.e. the ink contrast,
    * ``eta``  - Otsu's separability  sigma_B^2 / sigma_T^2  in [0, 1]
                 (Otsu 1979, Eq. 20): fraction of the intensity variance
                 explained by the two-class split,
    * ``dark_std`` - spread of the dark (ink) class,
    * ``contrast`` - median (paper) minus the 1st percentile (darkest
                 strokes); a more blur-robust ink-contrast measure than
                 ``gap`` because the darkest stroke cores survive a blur
                 longer than the class mean does.

    A clean two-tone page (black ink on white) has a large ``gap`` (~0.7) and
    ``contrast`` (~0.9); grey pencil strokes give ~0.35 / ~0.5 on the
    synthetic pages.  NOTE: motion/defocus blur also shrinks both (an 11 px
    blur of 1-2 px pen strokes gives gap ~0.25, contrast ~0.4), so on a
    *blurred* input these statistics measure "how dark and two-tone the ink
    still looks", not pencil vs. pen per se.
    """
    g = _to_gray(img).ravel()
    contrast = float(np.median(g) - np.percentile(g, 1.0))
    tot = g.var()
    if tot <= 1e-12:
        return {"t": float(g.mean()), "gap": 0.0, "eta": 0.0, "dark_std": 0.0, "contrast": 0.0}
    t = threshold_otsu(g)
    m = g >= t
    w1 = m.mean()
    w0 = 1.0 - w1
    if w0 == 0 or w1 == 0:
        return {"t": float(t), "gap": 0.0, "eta": 0.0, "dark_std": 0.0, "contrast": contrast}
    mu0, mu1 = g[~m].mean(), g[m].mean()
    sb = w0 * w1 * (mu1 - mu0) ** 2
    return {"t": float(t), "gap": float(mu1 - mu0), "eta": float(np.clip(sb / tot, 0.0, 1.0)),
            "dark_std": float(g[~m].std()), "contrast": contrast}


def pencil_sigma_scale(img: np.ndarray, contrast_ink: float = 0.5, contrast_pencil: float = 0.25,
                       min_scale: float = 0.25) -> Tuple[float, Dict[str, float]]:
    """Scale factor for the intensity-prior weight ``sigma`` from a histogram test.

    Project modification (proposal "Our modifications" (i)): the L0 intensity
    prior assumes two-tone ink-on-paper, and hard-thresholding intensities is
    harmful when the ink is grey (pencil) rather than black.  The ink
    ``contrast`` statistic of :func:`otsu_separability` (median minus 1st
    percentile of the *input*) is mapped linearly to a scale in
    ``[min_scale, 1]``: ``contrast >= contrast_ink`` -> 1,
    ``contrast <= contrast_pencil`` -> ``min_scale``.

    What this test can and cannot do (measured on the synthetic pages, 11 px
    and 5 px motion blur, see ``tests/test_l0_deblur.py``): at a *given* blur
    strength pencil gives roughly 0.5-0.6x the contrast of pen, so pen and
    pencil are separated; but blur itself lowers the statistic by a similar
    factor, so no fixed breakpoint separates them across blur strengths
    (an 11 px-blurred pen page scores like a 5 px-blurred pencil page).
    Blur-robust proxies were tried and rejected: the coarsest-level L0
    latent saturates pencil to full contrast (the L0 prior makes everything
    two-tone), and a Richardson-Lucy pass overshoots at the darkest
    percentile.  With the default breakpoints the test therefore behaves as a
    **"weaken the intensity prior for low-contrast input" switch**: it fires
    for pencil under any noticeable blur and also for pen under strong
    (>~8 px) blur -- which in our synthetic checks was harmless, since the
    gradient prior does most of the work for thin strokes.  The breakpoints
    are PLACEHOLDERS to be re-calibrated on the collected dataset.

    Returns ``(scale, stats)`` where ``stats`` is the dict from
    :func:`otsu_separability`.
    """
    st = otsu_separability(img)
    c = st["contrast"]
    if c >= contrast_ink:
        return 1.0, st
    t = (c - contrast_pencil) / max(contrast_ink - contrast_pencil, 1e-9)
    return float(np.clip(min_scale + (1.0 - min_scale) * t, min_scale, 1.0)), st


# ----------------------------------------------------------------------------
# (c) coarse-to-fine blind kernel estimation
# ----------------------------------------------------------------------------
def _init_kernel(size: int) -> np.ndarray:
    """Reference ``init_kernel``: two adjacent centre pixels of weight 1/2 (tiny horizontal blur)."""
    k = np.zeros((size, size))
    c = size // 2
    k[c, c] = 0.5
    k[c, c + 1 if c + 1 < size else c] += 0.5
    return k / k.sum()


def _resize_kernel(k: np.ndarray, size: int) -> np.ndarray:
    """Kernel upsampling between pyramid levels (reference ``resizeKer`` uses bilinear;
    bicubic keeps a thin line noticeably sharper, so it is used here)."""
    kr = cv2.resize(k.astype(np.float64), (size, size), interpolation=cv2.INTER_CUBIC)
    kr = np.clip(kr, 0, None)
    s = kr.sum()
    return kr / s if s > 0 else _init_kernel(size)


def _downsample(img: np.ndarray, scale: float) -> np.ndarray:
    H, W = img.shape
    h, w = max(8, int(round(H * scale))), max(8, int(round(W * scale)))
    if scale >= 1.0:
        return img.copy()
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _pyramid_sizes(kernel_size: int, levels: int | None) -> list:
    """Kernel size per level, finest first (reference ``blind_deconv.m``)."""
    ret = np.sqrt(0.5)
    if levels is None:
        max_itr = max(int(np.floor(np.log(5.0 / kernel_size) / np.log(ret))), 0)
        levels = max_itr + 1
    levels = max(1, int(levels))
    sizes = [_odd(int(np.ceil(kernel_size * ret ** s))) for s in range(levels)]
    sizes[0] = _odd(kernel_size)
    # make sure sizes are strictly decreasing and >= 3
    out = []
    for s in sizes:
        s = max(3, s)
        if out and s >= out[-1]:
            s = out[-1] - 2
        if s < 3:
            break
        out.append(s)
    if len(out) < levels:
        warnings.warn(f"kernel_size={kernel_size} supports only {len(out)} pyramid level(s) "
                      f"(requested {levels}); using {out}", RuntimeWarning, stacklevel=3)
    return out


def estimate_kernel(y: np.ndarray, kernel_size: int, sigma: float = PAPER_SIGMA, lam: float = PAPER_LAMBDA,
                    gamma: float = PAPER_GAMMA, levels: int | None = None, iters: int = 5,
                    pencil_adapt: bool = False, patch: Optional[Tuple[int, int, int, int]] = None,
                    kappa: float = 2.0, beta_g_max: float = 1e5, cc_min_mass: float = 0.1,
                    param_decay: float = 1.1, param_floor: float = 1e-4, interior_only: bool = True,
                    init_from_latent: bool = True, return_info: bool = False, verbose: bool = False):
    """Blind kernel estimation, coarse-to-fine (Pan et al. 2014, Alg. 2 / ``blind_deconv.m``).

    Parameters
    ----------
    y : (H, W) or (H, W, 3) float image in [0, 1], white paper / dark ink.
        Colour is converted to luminance for estimation.
    kernel_size : int
        Odd side length of the kernel support at full resolution (must be
        larger than the blur extent; 21-41 typical for phone shake).
    sigma, lam : float
        L0 weights on intensity and gradient; paper defaults 4e-3 / 4e-3.
    gamma : float
        Tikhonov weight in the k-step (paper/code: 2).
    levels : int, optional
        Pyramid levels; default follows the reference rule (coarsest kernel
        ~5 px, i.e. 5 levels for a 21 px kernel).  For thin-stroke text on
        small crops 3-4 levels worked better in our synthetic checks, because
        the coarsest levels then still contain resolvable strokes.
    iters : int or sequence of int
        x/k alternations per level (reference: 5).  A sequence gives one
        value per level, finest first.
    pencil_adapt : bool
        Project modification (i): scale ``sigma`` by :func:`pencil_sigma_scale`
        when the page is not clearly two-tone.
    patch : (y0, x0, h, w), optional
        Project modification (ii): estimate the kernel from this window only
        (e.g. from :func:`scribe_blur.patch.select_high_ink_patch`).
    kappa, beta_g_max : float
        Half-quadratic continuation parameters passed to :func:`l0_latent`.
    cc_min_mass : float
        Connected components of the kernel lighter than this are removed
        after every k-step (reference: 0.1).  0 disables.
    param_decay, param_floor : float
        ``sigma`` and ``lam`` are divided by ``param_decay`` after every
        alternation down to ``param_floor`` (reference: 1.1, 1e-4).
    interior_only : bool
        Give the synthetic padding ring zero weight in the k-step residual
        (this port's change, see module docstring; False = reference).
    init_from_latent : bool
        Initialise each finer level's kernel by a k-step on the upsampled
        latent image instead of interpolating the coarse kernel (this port's
        change; False = reference bilinear-style kernel upsampling, here bicubic).
    return_info : bool
        Also return a dict with ``latent`` (finest-level L0 latent image,
        ink-positive), ``kernels`` per level (coarsest first),
        ``pencil_stats``, ``sigma_scale`` and ``pyramid_kernel_sizes``.

    Returns
    -------
    k : (kernel_size, kernel_size) float64 PSF, sum 1, centroid centred.
    info : dict (only if ``return_info``)
    """
    kernel_size = _odd(kernel_size)
    g = _to_gray(y)
    if patch is not None:
        y0, x0, h, w = [int(v) for v in patch]
        if h <= 0 or w <= 0 or y0 < 0 or x0 < 0 or y0 + h > g.shape[0] or x0 + w > g.shape[1]:
            raise ValueError(f"patch {patch} is outside the {g.shape} image")
        g = g[y0:y0 + h, x0:x0 + w]
    if min(g.shape) < 2 * kernel_size:
        raise ValueError("image/patch too small for the requested kernel size")
    # ink-positive image for the L0 intensity prior (see module docstring)
    g_inv = 1.0 - np.clip(g, 0.0, 1.0)

    sigma_scale, pencil_stats = 1.0, None
    if pencil_adapt:
        sigma_scale, pencil_stats = pencil_sigma_scale(g)
    sigma_cur = sigma * sigma_scale
    lam_cur = lam

    sizes = _pyramid_sizes(kernel_size, levels)
    if np.isscalar(iters):
        iters_per_level = [int(iters)] * len(sizes)
    else:  # sequence, finest level first (like ``sizes``); last entry repeats
        iters = list(iters)
        iters_per_level = [int(iters[min(i, len(iters) - 1)]) for i in range(len(sizes))]
    if min(iters_per_level) < 1:
        raise ValueError("iters must be >= 1 for every pyramid level")
    kernels = []
    k = None
    latent = None
    for lvl in range(len(sizes) - 1, -1, -1):
        ks = sizes[lvl]
        scale = ks / kernel_size
        ys = _downsample(g_inv, scale)
        pad = ks
        yp = pad_for_fft(ys, pad)
        # k-step data: gradients of the padded + tapered blurred image, with
        # the padding ring optionally given zero weight in the residual
        bx, by = _grad_valid(yp)
        weight = None
        if interior_only:
            weight = np.zeros(bx.shape)
            weight[pad:pad + ys.shape[0] - 1, pad:pad + ys.shape[1] - 1] = 1.0

        def k_step(S_lat, thr):
            lx, ly, thr = select_gradients(S_lat, ks, thr)
            kk = estimate_psf(bx, by, lx, ly, (ks, ks), gamma=gamma, weight=weight)
            return _clean_kernel(kk, rel_thresh=0.0, cc_min_mass=cc_min_mass), thr

        if k is None:
            k = _init_kernel(ks)
        elif init_from_latent and latent is not None:
            # upsample the previous level's latent image (sharp strokes survive
            # bicubic interpolation much better than a thin kernel does) and
            # re-run the k-step against the finer blurred image
            S_up = cv2.resize(latent, (ys.shape[1], ys.shape[0]), interpolation=cv2.INTER_CUBIC)
            k, _ = k_step(pad_for_fft(S_up, pad), None)
        else:
            k = _resize_kernel(k, ks)

        threshold = None
        for it in range(iters_per_level[lvl]):
            S = l0_latent(yp, k, sigma_cur, lam_cur, kappa=kappa, beta_g_max=beta_g_max, pad=0)
            k, threshold = k_step(S, threshold)
            if sigma_cur > 0:
                sigma_cur = max(sigma_cur / param_decay, param_floor)
            if lam_cur > 0:
                lam_cur = max(lam_cur / param_decay, param_floor)
            if verbose:
                print(f"level {lvl} (k={ks}) iter {it}: nnz(k)={int((k > 0).sum())}, "
                      f"sigma={sigma_cur:.2e}, lam={lam_cur:.2e}")
        kernels.append(k.copy())
        latent = crop_from_fft(S, pad, ys.shape)
    k = center_kernel(k, subpixel=False)  # integer centring, as the reference adjust_psf_center
    k = _clean_kernel(k, rel_thresh=0.0, cc_min_mass=0.0)
    if return_info:
        return k, {"latent": latent, "kernels": kernels, "pencil_stats": pencil_stats,
                   "sigma_scale": sigma_scale, "pyramid_kernel_sizes": sizes}
    return k


# ----------------------------------------------------------------------------
# (d) full pipeline
# ----------------------------------------------------------------------------
def final_restoration(y: np.ndarray, k: np.ndarray, lam_hl: float = 1e-3, lam_l0: float = 2e-3,
                      weight_ring: float = 1.0, bilateral_d: int = 9, sigma_color: float = 0.1,
                      sigma_space: float = 5.0, beta_g_max: float = 1e3) -> np.ndarray:
    """Final non-blind step of Pan et al. 2014 (Sec. 4.2, ``ringing_artifacts_removal.m``).

    Two restorations are computed with the estimated kernel: a
    hyper-Laplacian one ``x_hl`` (:func:`nonblind.hyper_laplacian_deconv`,
    ``alpha = 2/3``; sharp and detailed but with ringing) and the
    *gradient-only* L0 one ``x_l0`` (:func:`l0_latent` with ``sigma = 0``;
    ringing-free but cartoon-like).  Their difference contains the ringing
    plus fine detail; a bilateral filter keeps the smooth, large-scale
    ringing component and discards the detail, and that ringing layer is
    subtracted:

        x = x_hl - weight_ring * bilateral(x_hl - x_l0)

    The bilateral filter parameters and ``beta_g_max = 1e3`` for the L0 pass
    (the reference uses 1e5; see the cost note in :func:`l0_latent`) are this
    port's choices.  Works per channel for colour input; integer input is
    scaled by :func:`scribe_blur.synth.to_float`.
    """
    y = to_float(y)
    if y.ndim == 3:
        return np.stack([final_restoration(y[..., c], k, lam_hl, lam_l0, weight_ring, bilateral_d,
                                           sigma_color, sigma_space, beta_g_max) for c in range(y.shape[2])],
                        axis=-1)
    x_hl = nonblind.hyper_laplacian_deconv(y, k, lam=lam_hl, alpha=2.0 / 3.0, clip=False)
    x_l0 = 1.0 - l0_latent(1.0 - y, k, 0.0, lam_l0, beta_g_max=beta_g_max)
    diff = (x_hl - x_l0).astype(np.float32)
    ring = cv2.bilateralFilter(diff, bilateral_d, sigma_color, sigma_space).astype(np.float64)
    return np.clip(x_hl - weight_ring * ring, 0.0, 1.0)


def deblur(y: np.ndarray, kernel_size: int, final: str = "hyper", final_lam: float | None = None,
           final_iters: int = 30, final_beta_g_max: float = 1e3, **kw) -> Tuple[np.ndarray, np.ndarray]:
    """Blind deblurring: estimate the kernel, then non-blind deconvolve.

    Parameters
    ----------
    y : image in [0, 1] (or integer dtype), gray or colour (colour channels
        are deconvolved independently with the kernel estimated from luminance).
    kernel_size : int
        Kernel support (odd).
    final : {'hyper', 'pan', 'rl', 'l0'}
        Non-blind solver for the final image: hyper-Laplacian prior
        (Krishnan & Fergus 2009, alpha = 2/3; default -- it beat the other
        options by ~2 dB in our synthetic checks), Pan et al.'s
        hyper-Laplacian + L0 ringing removal (:func:`final_restoration`),
        Richardson-Lucy, or the L0 latent estimator alone (two-tone output).
    final_lam : float, optional
        Prior weight: ``lam_hl`` for 'pan' (default 1e-3), ``lam`` for
        'hyper' (default 1e-3; larger than the clean-kernel optimum because
        the estimated kernel is imperfect), L0 weight for 'l0' (default 2e-3).
    final_iters : int
        Iterations for ``final='rl'``.
    final_beta_g_max : float
        Continuation cap for the full-page L0 passes of 'pan' / 'l0'
        (1e3 instead of the reference 1e5: ~30 % cheaper, see
        :func:`l0_latent`; a 1200x1600 page still takes ~10 s per pass).
    **kw
        Forwarded to :func:`estimate_kernel` (``sigma``, ``lam``, ``gamma``,
        ``levels``, ``iters``, ``pencil_adapt``, ``patch`` ...).

    Returns
    -------
    x_hat : float array like ``y`` in [0, 1]
    k_hat : estimated PSF
    """
    kw.pop("return_info", None)
    y = to_float(y)
    k_hat = estimate_kernel(y, kernel_size, **kw)
    if final == "pan":
        x_hat = final_restoration(y, k_hat, lam_hl=1e-3 if final_lam is None else final_lam,
                                  beta_g_max=final_beta_g_max)
    elif final == "hyper":
        x_hat = nonblind.hyper_laplacian_deconv(y, k_hat, lam=1e-3 if final_lam is None else final_lam)
    elif final == "rl":
        x_hat = nonblind.richardson_lucy(y, k_hat, iters=final_iters)
    elif final == "l0":
        w = 2e-3 if final_lam is None else final_lam
        if y.ndim == 2:
            x_hat = 1.0 - l0_latent(1.0 - y, k_hat, w, w, beta_g_max=final_beta_g_max)
        else:
            x_hat = np.stack([1.0 - l0_latent(1.0 - y[..., c], k_hat, w, w, beta_g_max=final_beta_g_max)
                              for c in range(y.shape[2])], axis=-1)
        x_hat = np.clip(x_hat, 0, 1)
    else:
        raise ValueError(f"unknown final solver {final!r}")
    return x_hat, k_hat
