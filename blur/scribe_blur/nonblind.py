"""Non-blind deconvolution (known kernel) for the SCRIBE blur module.

All functions take a float image in [0, 1] (grayscale ``(H, W)`` or colour
``(H, W, C)``, processed per channel) and a PSF ``k`` that sums to 1, and run in
the Fourier domain.  Because the FFT assumes a periodic image, every solver
first extends the image with reflect padding plus a cosine edge taper
(:func:`pad_for_fft`) so that the wrap-around seam is smooth; this is the
cheap alternative to MATLAB's ``edgetaper`` / Liu & Jia's boundary wrapping and
greatly reduces boundary ringing.

Implemented:

* :func:`wiener_deconv`            -- Wiener filter with a scalar noise-to-signal ratio.
* :func:`richardson_lucy`          -- Richardson (1972) / Lucy (1974) EM iterations.
* :func:`hyper_laplacian_deconv`   -- Krishnan & Fergus, "Fast image deconvolution
  using hyper-Laplacian priors", NIPS 2009 (half-quadratic splitting; the
  1-D ``|w|^alpha`` shrinkage sub-problem is solved by a look-up table).
  This is the final non-blind step used by :mod:`scribe_blur.l0_deblur`.
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from .psf import ensure_odd_kernel, normalize_kernel
from .synth import to_float

__all__ = [
    "psf2otf",
    "psf2otf_r",
    "gradient_spectrum_r",
    "pad_for_fft",
    "crop_from_fft",
    "wiener_deconv",
    "richardson_lucy",
    "hyper_laplacian_deconv",
]


# ----------------------------------------------------------------------------
# FFT helpers
# ----------------------------------------------------------------------------
def psf2otf(k: np.ndarray, shape) -> np.ndarray:
    """Zero-pad a centred PSF to ``shape`` and FFT it (MATLAB ``psf2otf``).

    The kernel centre pixel ``(kh // 2, kw // 2)`` is moved to index (0, 0) so
    that multiplying by the OTF implements a *centred* circular convolution.
    Even-sized kernels are zero-padded to odd first
    (:func:`scribe_blur.psf.ensure_odd_kernel`) so the centre convention is
    the same as in :func:`scribe_blur.synth.degrade`.  With ``real=True`` the
    half spectrum (``rfft2``) is returned instead.
    """
    return _psf2otf_impl(k, shape, real=False)


def _psf2otf_impl(k: np.ndarray, shape, real: bool) -> np.ndarray:
    k = ensure_odd_kernel(k)
    H, W = int(shape[0]), int(shape[1])
    kh, kw = k.shape
    if kh > H or kw > W:
        raise ValueError("kernel larger than image for psf2otf")
    pad = np.zeros((H, W), dtype=np.float64)
    pad[:kh, :kw] = k
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return sfft.rfft2(pad) if real else sfft.fft2(pad)


def psf2otf_r(k: np.ndarray, shape) -> np.ndarray:
    """Half-spectrum (``rfft2``) variant of :func:`psf2otf` for real-input solvers."""
    return _psf2otf_impl(k, shape, real=True)


def gradient_spectrum_r(shape) -> np.ndarray:
    """``|F_h|^2 + |F_v|^2`` of the forward-difference operators on the rfft2 grid.

    Analytic: ``|1 - e^{-2 pi i u/W}|^2 = 2 - 2 cos(2 pi u / W)`` (and likewise
    for v), so no FFT of the difference kernels is needed.
    """
    H, W = int(shape[0]), int(shape[1])
    v = np.arange(H)
    u = np.arange(W // 2 + 1)
    dv = 2.0 - 2.0 * np.cos(2.0 * np.pi * v / H)
    du = 2.0 - 2.0 * np.cos(2.0 * np.pi * u / W)
    return dv[:, None] + du[None, :]


def _taper_window(n: int, pad: int) -> np.ndarray:
    """1-D window: 1 in the interior, raised-cosine down to 0 at both ends over ``pad``."""
    w = np.ones(n)
    if pad > 0:
        t = np.linspace(0, np.pi / 2, pad, endpoint=False)
        ramp = np.sin(t) ** 2
        w[:pad] = ramp
        w[n - pad:] = ramp[::-1]
    return w


def pad_for_fft(img: np.ndarray, pad: int, fast: bool = True) -> np.ndarray:
    """Reflect-pad a 2-D image by at least ``pad`` pixels per side and taper the
    padded ring towards the image mean so the periodic extension has no seam.

    With ``fast=True`` the padded size is rounded up to an FFT-friendly length
    (``scipy.fft.next_fast_len``); the extra rows/columns go to the bottom /
    right so that the top-left offset is always exactly ``pad``.  Use
    :func:`crop_from_fft` with the original shape to undo.
    """
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape
    if pad <= 0:
        return img.copy()
    Hp, Wp = H + 2 * pad, W + 2 * pad
    if fast:
        Hp, Wp = sfft.next_fast_len(Hp), sfft.next_fast_len(Wp)
    pt, pl = pad, pad
    pb, pr = Hp - H - pt, Wp - W - pl
    out = img
    # np.pad 'reflect' needs pad < dim; apply in chunks for tiny images
    need = [pt, pb, pl, pr]
    while any(n > 0 for n in need):
        h, w = out.shape
        a = [min(need[0], h - 1), min(need[1], h - 1), min(need[2], w - 1), min(need[3], w - 1)]
        out = np.pad(out, ((a[0], a[1]), (a[2], a[3])), mode="reflect")
        need = [n - m for n, m in zip(need, a)]
    wy = _taper_window(Hp, pad)
    wx = _taper_window(Wp, pad)
    win = wy[:, None] * wx[None, :]
    mean = img.mean()
    return win * out + (1.0 - win) * mean


def crop_from_fft(img: np.ndarray, pad: int, shape=None) -> np.ndarray:
    """Inverse of :func:`pad_for_fft`.

    ``shape`` is the original ``(H, W)``; if omitted the padding is assumed to
    be exactly ``pad`` on every side.
    """
    if pad <= 0:
        return img
    if shape is None:
        return img[pad:-pad, pad:-pad]
    H, W = shape[0], shape[1]
    return img[pad:pad + H, pad:pad + W]


def _per_channel(fn, y: np.ndarray, *args, **kw) -> np.ndarray:
    """Apply a 2-D restoration function to every channel of ``y``.

    ``y`` is routed through :func:`scribe_blur.synth.to_float` (integer types
    are scaled by their maximum; a float image outside [0, 1] raises).
    """
    y = to_float(y)
    if y.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {y.shape}")
    if y.ndim == 2:
        return fn(y, *args, **kw)
    out = np.empty_like(y)
    for c in range(y.shape[2]):
        out[..., c] = fn(y[..., c], *args, **kw)
    return out


def _prep_kernel(k: np.ndarray) -> np.ndarray:
    """Odd-sized, non-negative, sum-1 kernel (delta fallback for a zero kernel)."""
    return normalize_kernel(ensure_odd_kernel(k))


# ----------------------------------------------------------------------------
# Wiener
# ----------------------------------------------------------------------------
def _wiener2d(y, k, nsr, pad):
    yp = pad_for_fft(y, pad)
    K = psf2otf(k, yp.shape)
    Y = sfft.fft2(yp)
    X = np.conj(K) * Y / (np.abs(K) ** 2 + nsr)
    x = np.real(sfft.ifft2(X))
    return crop_from_fft(x, pad, y.shape)


def wiener_deconv(y: np.ndarray, k: np.ndarray, nsr: float = 1e-2, clip: bool = True) -> np.ndarray:
    """Wiener deconvolution with a constant noise-to-signal power ratio.

    Implements  X(f) = conj(K(f)) Y(f) / (|K(f)|^2 + nsr),  the Wiener filter
    for white signal/noise spectra (Gonzalez & Woods, Eq. 5.8-6, with
    S_n/S_f replaced by the scalar ``nsr``).  Larger ``nsr`` = more
    regularisation (less ringing / noise amplification, less sharpening).

    Parameters
    ----------
    y : (H, W) or (H, W, C) float image in [0, 1]
    k : PSF (any odd size), normalised internally
    nsr : float
        Noise-to-signal ratio; typical 1e-3 (clean) .. 1e-1 (noisy / JPEG).
    clip : bool
        Clip the result to [0, 1].
    """
    k = _prep_kernel(k)
    pad = max(k.shape)
    x = _per_channel(_wiener2d, y, k, float(nsr), pad)
    return np.clip(x, 0, 1) if clip else x


# ----------------------------------------------------------------------------
# Richardson-Lucy
# ----------------------------------------------------------------------------
def _rl2d(y, k, iters, pad, eps):
    yp = pad_for_fft(y, pad)
    K = psf2otf(k, yp.shape)
    Kc = np.conj(K)
    x = np.full_like(yp, yp.mean())  # flat start (standard choice)
    for _ in range(iters):
        blurred = np.real(sfft.ifft2(sfft.fft2(x) * K))
        ratio = yp / np.maximum(blurred, eps)
        corr = np.real(sfft.ifft2(sfft.fft2(ratio) * Kc))
        x = np.maximum(x * corr, 0.0)
    return crop_from_fft(x, pad, y.shape)


def richardson_lucy(y: np.ndarray, k: np.ndarray, iters: int = 30, clip: bool = True,
                    eps: float = 1e-6) -> np.ndarray:
    """Richardson-Lucy (EM / maximum-likelihood under Poisson noise) deconvolution.

    Multiplicative update (Richardson 1972; Lucy 1974):
        x_{t+1} = x_t * ( k^T * ( y / (k * x_t) ) )
    where ``k^T`` is the flipped kernel (implemented as the conjugate OTF).
    Convolutions are FFT-based on the reflect-padded, edge-tapered image
    (:func:`pad_for_fft`) to limit boundary ringing.  Non-negativity is
    maintained at every step; more iterations = sharper but noisier.

    Parameters
    ----------
    y : float image in [0, 1], gray or colour (per channel)
    k : PSF, normalised internally
    iters : int
        Number of iterations (10-50 typical for text).
    clip : bool
        Clip the output to [0, 1].
    eps : float
        Floor on the re-blurred estimate to avoid division by zero.
    """
    k = _prep_kernel(k)
    pad = max(k.shape)
    x = _per_channel(_rl2d, y, k, int(iters), pad, eps)
    return np.clip(x, 0, 1) if clip else x


# ----------------------------------------------------------------------------
# Hyper-Laplacian (Krishnan & Fergus 2009)
# ----------------------------------------------------------------------------
def _shrink_lut(v: np.ndarray, c: float, alpha: float, n_v: int = 2048, n_t: int = 1024) -> np.ndarray:
    """Solve  w* = argmin_w  c*|w|^alpha + (w - v)^2  element-wise for 0<alpha<2.

    The problem is odd-symmetric in v and the minimiser satisfies
    0 <= w*/v <= 1, so we tabulate w*(|v|) on a grid by brute-force search over
    the ratio t = w/v (vectorised), then interpolate.  This mirrors the LUT
    solver of Krishnan & Fergus (NIPS 2009, Sec. 3.2) and is exact up to the
    grid resolution; the jump of the minimiser from 0 to a finite value (for
    alpha < 1) is smeared over one table cell by the linear interpolation.
    """
    av = np.abs(v)
    vmax = max(float(av.max()), 1e-6)
    vg = np.linspace(0.0, vmax, n_v)[:, None]
    t = np.linspace(0.0, 1.0, n_t)[None, :]
    w = vg * t
    cost = c * np.power(w, alpha) + (vg * (1.0 - t)) ** 2
    best = np.argmin(cost, axis=1)
    w_tab = (vg[:, 0] * t[0, best])
    out = np.interp(av.ravel(), vg[:, 0], w_tab).reshape(av.shape)
    return np.sign(v) * out


def _shrink(v: np.ndarray, c: float, alpha: float) -> np.ndarray:
    """Proximal step for  c*|w|^alpha + (w - v)^2  (see :func:`_shrink_lut`)."""
    if alpha == 2.0:
        return v / (1.0 + c)
    if alpha == 1.0:  # soft threshold with threshold c/2
        return np.sign(v) * np.maximum(np.abs(v) - c / 2.0, 0.0)
    return _shrink_lut(v, c, alpha)


def _hyper2d(y, k, lam, alpha, beta0, beta_max, beta_rate, pad):
    yp = pad_for_fft(y, pad)
    shape = yp.shape
    # real-input FFTs (half spectrum) throughout: half the memory and time
    K = psf2otf_r(k, shape)
    Fx = psf2otf_r(np.array([[1.0, -1.0]]), shape)   # horizontal forward difference
    Fy = psf2otf_r(np.array([[1.0], [-1.0]]), shape)  # vertical forward difference
    Fx_c, Fy_c = np.conj(Fx), np.conj(Fy)
    KtY = np.conj(K) * sfft.rfft2(yp)
    den_k = np.abs(K) ** 2
    den_g = gradient_spectrum_r(shape)                # analytic |Fx|^2 + |Fy|^2
    x = yp.copy()
    # Krishnan & Fergus write the objective as (lam_KF/2)||k*x-y||^2 + sum|w|^alpha
    # with beta from 1 to 256.  Dividing by lam_KF/2 gives our form with
    # lam = 2/lam_KF, and their (beta/2)||grad x - w||^2 becomes
    # (beta*lam/2)||grad x - w||^2, i.e. their beta corresponds to beta*lam here.
    beta = beta0 * lam
    beta_max = beta_max * lam
    while beta <= beta_max * (1 + 1e-9):
        X = sfft.rfft2(x)
        gx = sfft.irfft2(Fx * X, s=shape)
        gy = sfft.irfft2(Fy * X, s=shape)
        # w-step:  min_w  lam*|w|^alpha + (beta/2)(w - g)^2
        c = 2.0 * lam / beta
        wx = _shrink(gx, c, alpha)
        wy = _shrink(gy, c, alpha)
        # x-step (closed form in Fourier domain)
        num = KtY + (beta / 2.0) * (Fx_c * sfft.rfft2(wx) + Fy_c * sfft.rfft2(wy))
        den = den_k + (beta / 2.0) * den_g
        x = sfft.irfft2(num / den, s=shape)
        beta *= beta_rate
    return crop_from_fft(x, pad, y.shape)


def hyper_laplacian_deconv(y: np.ndarray, k: np.ndarray, lam: float = 6.7e-4, alpha: float = 2.0 / 3.0,
                           beta0: float = 1.0, beta_max: float = 256.0, beta_rate: float = 2.0 * np.sqrt(2.0),
                           clip: bool = True) -> np.ndarray:
    """Non-blind deconvolution with a hyper-Laplacian gradient prior.

    Solves   min_x  ||k * x - y||^2 + lam * sum_i ( |D_h x|_i^alpha + |D_v x|_i^alpha )
    by half-quadratic splitting (Krishnan & Fergus, NIPS 2009): auxiliary
    variables w ~ grad x are coupled with a quadratic penalty beta/2 that is
    increased geometrically from ``beta0`` to ``beta_max``; the w-step is a
    1-D shrinkage solved by look-up table and the x-step is a single FFT
    division.  ``alpha = 2/3`` matches the heavy-tailed gradient statistics of
    natural and text images and produces sharp edges with little ringing;
    ``alpha = 1`` gives TV, ``alpha = 2`` a Tikhonov (L2-gradient) solution.

    Parameters
    ----------
    y : float image in [0, 1] (gray or colour)
    k : PSF (normalised internally)
    lam : float
        Prior weight; larger = smoother.  Krishnan & Fergus's default
        lam_KF = 3000 on ``(lam_KF/2)||k*x-y||^2 + sum|w|^alpha`` corresponds to
        ``lam = 2/lam_KF ~ 6.7e-4`` in this form (the default).  2e-4..1e-3
        suits text in [0, 1] with mild noise; raise to ~2e-3 for noisy/JPEG
        inputs or an uncertain (blind-estimated) kernel.
    alpha : float in (0, 2]
        Exponent of the gradient prior.
    beta0, beta_max, beta_rate : float
        Continuation schedule for the splitting penalty, expressed relative
        to the prior weight exactly as in Krishnan & Fergus (beta: 1 -> 256,
        x 2*sqrt(2) per step); internally it is multiplied by ``lam``.
    clip : bool
        Clip the result to [0, 1].
    """
    k = _prep_kernel(k)
    pad = max(k.shape)
    x = _per_channel(_hyper2d, y, k, float(lam), float(alpha), float(beta0), float(beta_max),
                     float(beta_rate), pad)
    return np.clip(x, 0, 1) if clip else x
