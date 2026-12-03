"""Point-spread-function (blur kernel) generators for the SCRIBE blur module.

All kernels returned here are 2-D ``float64`` arrays of odd size that are
non-negative and sum to 1, so that ``y = k * x`` preserves the mean intensity
of a page.  Anti-aliasing is done by super-sampling each pixel on an ``ss x ss``
sub-grid and counting the fraction of sub-samples that fall inside the ideal
(continuous) PSF support; this keeps the kernels exactly symmetric, so that e.g.
``motion_kernel(L, 0)`` is the transpose of ``motion_kernel(L, 90)``.

Model (proposal Sec. 3, "Blur"):  y = k * x + n, with k one of
  * a line segment (uniform motion blur, Xu & Jia 2010 / Pan et al. 2014 test sets),
  * a disk (defocus / out-of-focus blur),
  * a Gaussian (mild optical blur, used mainly as a smoothing kernel),
  * a random camera-shake trajectory (Boracchi & Foi 2012 style random walk),
or the convolution of a motion and a defocus kernel ("mixed").
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

__all__ = [
    "motion_kernel",
    "defocus_kernel",
    "gaussian_kernel",
    "shake_kernel",
    "random_kernel",
    "pad_kernel",
    "center_kernel",
    "kernel_ncc",
    "normalize_kernel",
    "ensure_odd_kernel",
]


def _odd(n: int) -> int:
    """Smallest odd integer >= n (and >= 1)."""
    n = int(max(1, n))
    return n if n % 2 == 1 else n + 1


def _subpixel_grid(size: int, ss: int):
    """Coordinates of ``ss x ss`` sub-samples per pixel, centred so that the
    kernel centre pixel is at (0, 0).  Returns arrays of shape (size*ss,)."""
    half = (size - 1) / 2.0
    # pixel i covers [i-0.5, i+0.5); sub-sample centres inside it
    offs = (np.arange(ss) + 0.5) / ss - 0.5
    coords = (np.arange(size)[:, None] - half + offs[None, :]).ravel()
    return coords


def _downsample_mask(mask: np.ndarray, ss: int) -> np.ndarray:
    """Average an (size*ss, size*ss) boolean/float mask down to (size, size)."""
    n = mask.shape[0] // ss
    return mask.reshape(n, ss, n, ss).mean(axis=(1, 3))


def normalize_kernel(k: np.ndarray) -> np.ndarray:
    """Clip a kernel to >= 0 and scale it to sum 1.

    A degenerate kernel (all zeros / negative, e.g. zero blur length) falls
    back to a delta at the centre pixel instead of producing NaNs.
    """
    k = np.clip(np.asarray(k, dtype=np.float64), 0, None)
    s = k.sum()
    if not np.isfinite(s) or s <= 0:  # degenerate request -> delta kernel
        k = np.zeros_like(k)
        k[k.shape[0] // 2, k.shape[1] // 2] = 1.0
        return k
    return k / s


_normalize = normalize_kernel  # short internal alias


def ensure_odd_kernel(k: np.ndarray) -> np.ndarray:
    """Return ``k`` as a 2-D float64 array with odd side lengths.

    Every FFT routine in this package places the kernel centre at index
    ``(kh // 2, kw // 2)``; for an even side that index is ambiguous (the
    "centre" lies between two pixels), and different conventions would shift
    the output by one pixel.  An even side is therefore zero-padded by one
    row/column at the bottom/right, which makes the convention unambiguous
    and identical everywhere (``degrade``, ``psf2otf``, the deconvolvers).
    """
    k = np.asarray(k, dtype=np.float64)
    if k.ndim != 2:
        raise ValueError(f"kernel must be 2-D, got shape {k.shape}")
    ph = k.shape[0] % 2 == 0
    pw = k.shape[1] % 2 == 0
    if ph or pw:
        k = np.pad(k, ((0, int(ph)), (0, int(pw))), mode="constant")
    return k


def motion_kernel(length: float, angle_deg: float, size: int | None = None,
                  ss: int = 8) -> np.ndarray:
    """Anti-aliased straight-line (uniform linear motion) PSF.

    The PSF is the indicator of a line segment of the given ``length`` (in
    pixels) and 1-pixel width, centred on the kernel centre and rotated by
    ``angle_deg`` counter-clockwise from the +x (column) axis, rasterised by
    super-sampling.  ``length <= 1`` gives a delta.

    Parameters
    ----------
    length : float
        Blur extent in pixels (the segment spans ``length`` pixels end to end).
    angle_deg : float
        Direction of motion in degrees; 0 = horizontal, 90 = vertical.
    size : int, optional
        Odd kernel side length.  Defaults to the smallest odd integer that
        contains the segment plus a 1-pixel margin.
    ss : int
        Super-sampling factor per axis for anti-aliasing.

    Returns
    -------
    k : (size, size) float64 array, non-negative, sums to 1.
    """
    if size is None:
        size = _odd(int(np.ceil(length)) + 2)
    size = _odd(size)
    if length <= 1.0:
        k = np.zeros((size, size))
        k[size // 2, size // 2] = 1.0
        return k
    th = np.deg2rad(angle_deg)
    ux, uy = np.cos(th), np.sin(th)          # unit direction (x = col, y = row)
    c = _subpixel_grid(size, ss)
    X, Y = np.meshgrid(c, c)                  # X: column coord, Y: row coord
    # image rows grow downwards; use mathematical convention (y up) for the angle
    Y = -Y
    along = X * ux + Y * uy                   # signed distance along the line
    across = -X * uy + Y * ux                 # signed distance across the line
    inside = (np.abs(along) <= length / 2.0) & (np.abs(across) <= 0.5)
    k = _downsample_mask(inside.astype(np.float64), ss)
    return _normalize(k)


def defocus_kernel(radius: float, size: int | None = None, ss: int = 8) -> np.ndarray:
    """Anti-aliased disk (pillbox) PSF modelling defocus blur.

    Parameters
    ----------
    radius : float
        Disk radius in pixels (``radius <= 0.5`` gives a delta).
    size : int, optional
        Odd kernel side; default ``2*ceil(radius)+3``.
    ss : int
        Super-sampling factor for the anti-aliased edge.

    Returns
    -------
    k : (size, size) float64 array, non-negative, sums to 1.
    """
    if size is None:
        size = _odd(2 * int(np.ceil(radius)) + 3)
    size = _odd(size)
    if radius <= 0.5:
        k = np.zeros((size, size))
        k[size // 2, size // 2] = 1.0
        return k
    c = _subpixel_grid(size, ss)
    X, Y = np.meshgrid(c, c)
    inside = (X ** 2 + Y ** 2) <= radius ** 2
    k = _downsample_mask(inside.astype(np.float64), ss)
    return _normalize(k)


def gaussian_kernel(sigma: float, size: int | None = None) -> np.ndarray:
    """Isotropic Gaussian PSF with standard deviation ``sigma`` (pixels).

    ``size`` defaults to ``2*ceil(3*sigma)+1`` (covers +-3 sigma).  Returned
    kernel is normalised to sum 1; ``sigma <= 0`` gives a delta.
    """
    if size is None:
        size = _odd(2 * int(np.ceil(3 * max(sigma, 0))) + 1)
    size = _odd(size)
    if sigma <= 0:
        k = np.zeros((size, size))
        k[size // 2, size // 2] = 1.0
        return k
    r = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-0.5 * (r / sigma) ** 2)
    return _normalize(np.outer(g, g))


def shake_kernel(rng: np.random.Generator, size: int = 21, n_steps: int = 200,
                 step_sigma: float = 0.5, momentum: float = 0.8) -> np.ndarray:
    """Random camera-shake PSF from a smoothed 2-D random walk.

    A trajectory is generated as a random walk with velocity ``momentum``
    (correlated steps give the smooth curvy trajectories typical of hand-held
    shake; cf. Boracchi & Foi, "Modeling the performance of image restoration
    from motion blur", IEEE TIP 2012).  The trajectory is rasterised with
    bilinear splatting, lightly smoothed and normalised.  The kernel is
    re-centred so its centroid is at the kernel centre.
    """
    size = _odd(size)
    pos = np.zeros(2)
    vel = np.zeros(2)
    pts = [pos.copy()]
    for _ in range(n_steps):
        vel = momentum * vel + rng.normal(0, step_sigma, 2)
        pos = pos + vel
        pts.append(pos.copy())
    pts = np.array(pts)
    pts -= pts.mean(axis=0)
    # scale so the trajectory fits inside the kernel with a margin
    extent = np.abs(pts).max()
    if extent > 0:
        pts *= (size // 2 - 1.5) / extent * rng.uniform(0.4, 1.0)
    k = np.zeros((size, size))
    c = size // 2
    for (x, y) in pts:
        xf, yf = x + c, y + c
        x0, y0 = int(np.floor(xf)), int(np.floor(yf))
        dx, dy = xf - x0, yf - y0
        for (ii, jj, w) in ((y0, x0, (1 - dx) * (1 - dy)), (y0, x0 + 1, dx * (1 - dy)),
                            (y0 + 1, x0, (1 - dx) * dy), (y0 + 1, x0 + 1, dx * dy)):
            if 0 <= ii < size and 0 <= jj < size:
                k[ii, jj] += w
    k = fftconvolve(k, gaussian_kernel(0.5, 3), mode="same")
    return center_kernel(_normalize(k))


def random_kernel(rng: np.random.Generator, kind: str = "motion", size: int | None = None,
                  length_range=(3.0, 25.0), radius_range=(1.0, 6.0)) -> np.ndarray:
    """Draw a random PSF for synthetic training / test data.

    Parameters
    ----------
    rng : numpy Generator
    kind : {'motion', 'defocus', 'mixed', 'shake'}
        'motion'  - straight line, length ~ U(length_range), angle ~ U(0, 180);
        'defocus' - disk, radius ~ U(radius_range);
        'mixed'   - convolution of a motion and a (smaller) defocus kernel,
                    i.e. shaky *and* slightly out of focus;
        'shake'   - random-walk camera shake trajectory (see ``shake_kernel``).
    size : int, optional
        Force the output side length (odd).  Default is the natural support.

    Returns
    -------
    k : odd-sized float64 array summing to 1.
    """
    if kind == "motion":
        L = rng.uniform(*length_range)
        k = motion_kernel(L, rng.uniform(0, 180), size)
    elif kind == "defocus":
        k = defocus_kernel(rng.uniform(*radius_range), size)
    elif kind == "mixed":
        L = rng.uniform(*length_range)
        km = motion_kernel(L, rng.uniform(0, 180))
        kd = defocus_kernel(rng.uniform(0.5, 0.5 * radius_range[1]))
        k = fftconvolve(km, kd, mode="full")
        k = _normalize(k)
        if size is not None:
            k = pad_kernel(k, size)
    elif kind == "shake":
        k = shake_kernel(rng, size if size is not None else 21)
    else:
        raise ValueError(f"unknown kernel kind {kind!r}")
    return k


def pad_kernel(k: np.ndarray, size: int) -> np.ndarray:
    """Zero-pad (or centre-crop) a kernel to an odd ``size x size`` support.

    Cropping renormalises so the result still sums to 1.
    """
    size = _odd(size)
    h, w = k.shape
    out = np.zeros((size, size))
    cy, cx = size // 2, size // 2
    ky, kx = h // 2, w // 2
    # overlapping region
    y0, x0 = cy - ky, cx - kx
    ys, xs = max(0, -y0), max(0, -x0)
    ye, xe = min(h, size - y0), min(w, size - x0)
    out[y0 + ys:y0 + ye, x0 + xs:x0 + xe] = k[ys:ye, xs:xe]
    return _normalize(out)


def center_kernel(k: np.ndarray, subpixel: bool = False) -> np.ndarray:
    """Shift a kernel so its centre of mass sits on the centre pixel.

    This removes the translation ambiguity of blind deconvolution
    (x * k == (x shifted) * (k shifted the other way)); Pan et al.'s code does
    the same (``adjust_psf_center``).  By default the centroid offset is
    rounded to whole pixels and the kernel is shifted losslessly (zero fill),
    as the reference does.  ``subpixel=True`` instead shifts by bilinear
    interpolation (``scipy.ndimage.shift``, order 1), which centres exactly
    but smears a thin kernel (self-NCC drops to ~0.97) -- opt-in only.
    """
    k = _normalize(k)
    h, w = k.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (k * yy).sum(), (k * xx).sum()
    dy, dx = (h - 1) / 2.0 - cy, (w - 1) / 2.0 - cx
    if not subpixel:
        dy, dx = int(np.round(dy)), int(np.round(dx))
        if dy == 0 and dx == 0:
            return k
        ks = np.zeros_like(k)
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        yd, xd = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        ks[ys, xs] = k[yd, xd]
        return _normalize(ks)
    from scipy.ndimage import shift as nd_shift

    if abs(dy) < 1e-3 and abs(dx) < 1e-3:
        return k
    ks = nd_shift(k, (dy, dx), order=1, mode="constant", cval=0.0)
    return _normalize(ks)


def kernel_ncc(k_est: np.ndarray, k_true: np.ndarray, max_shift: int | None = None) -> float:
    """Normalised cross-correlation between two kernels, maximised over shifts.

    Both kernels are zero-padded to a common odd size and unit-normalised
    (L2); the maximum of their cross-correlation over all integer shifts up
    to ``max_shift`` (default: half the common size) is returned:

        ncc = max_s  sum_p k_est[p] k_true[p + s] / (||k_est|| ||k_true||)

    This is the "kernel similarity" of Hu & Yang (ECCV 2012) used to compare
    estimated and ground-truth PSFs; it tolerates the translation ambiguity
    of blind deblurring.  Values are in [0, 1] for non-negative kernels;
    1 = identical up to a shift.
    """
    size = _odd(max(k_est.shape[0], k_est.shape[1], k_true.shape[0], k_true.shape[1]))
    a = pad_kernel(k_est, size)
    b = pad_kernel(k_true, size)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    xc = fftconvolve(a, b[::-1, ::-1], mode="full") / (na * nb)
    if max_shift is None:
        max_shift = size // 2
    c = size - 1
    win = xc[c - max_shift:c + max_shift + 1, c - max_shift:c + max_shift + 1]
    return float(win.max())
