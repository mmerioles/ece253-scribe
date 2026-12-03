"""Blur detection for gating the SCRIBE deblurring module (project modification (iv)).

The detector is the variance of the Laplacian (Pech-Pacheco et al., ICPR 2000;
evaluated among focus measures by Pertuz, Puig & Garcia, Pattern Recognition
2013): a sharp image has strong second derivatives at stroke edges, a blurred
one does not, so ``Var(Laplacian(img))`` drops monotonically with blur
strength.  In the combined pipeline the deblurring module is applied, and its
strength increased, only when this measure indicates blur.

Two caveats are handled explicitly:

* **Resolution.**  The raw measure grows with image resolution (edges span
  fewer pixels), so :func:`variance_of_laplacian_normalized` first resizes the
  image to a fixed long side (default 1024 px, about the size at which phone
  photos of a page are processed downstream) and optionally divides by the
  image's intensity variance so that global contrast cancels.
* **Thresholds.**  The default thresholds in :func:`is_blurred` and
  :func:`blur_severity` are PLACEHOLDERS taken from common practice for
  8-bit images (~100 for "blurry"); they are NOT calibrated for handwriting
  photos.  They must be calibrated on the collected SCRIBE dataset
  (blurred/sharp pairs) before being relied upon, and they are therefore
  exposed as parameters everywhere.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .synth import to_float

__all__ = [
    "variance_of_laplacian",
    "variance_of_laplacian_normalized",
    "is_blurred",
    "blur_severity",
    "DEFAULT_SEVERITY_THRESHOLDS",
]

#: Placeholder severity thresholds on the *normalized* measure (long side 1024,
#: 0-255 scale, no contrast normalisation).  NOT calibrated; see module docstring.
DEFAULT_SEVERITY_THRESHOLDS = (300.0, 100.0, 30.0)  # none >= 300 > mild >= 100 > medium >= 30 > severe


def _gray_u8_scale(img: np.ndarray) -> np.ndarray:
    """Grayscale float64 image on the 0-255 scale.

    Any integer dtype is scaled by its maximum and float input must be in
    [0, 1] (:func:`scribe_blur.synth.to_float`), then multiplied by 255.
    """
    g = to_float(img)
    if g.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {g.shape}")
    if g.ndim == 3:
        g = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
    return g * 255.0


def variance_of_laplacian(img: np.ndarray) -> float:
    """Raw variance of the 3x3 Laplacian (classic focus measure, 0-255 scale).

    ``img`` may be uint8 or float in [0, 1], gray or RGB (converted to gray).
    Float inputs are rescaled to 0-255 so the value is comparable with the
    widely quoted uint8 convention (e.g. "< 100 means blurry").  The value
    depends on resolution and contrast; prefer
    :func:`variance_of_laplacian_normalized` for decisions.
    """
    g = _gray_u8_scale(img)
    lap = cv2.Laplacian(g, cv2.CV_64F, ksize=3)
    return float(lap.var())


def variance_of_laplacian_normalized(img: np.ndarray, long_side: int = 1024,
                                     contrast_normalize: bool = False) -> float:
    """Resolution-robust variance of the Laplacian.

    The image is resized so that its longer side equals ``long_side`` (area
    interpolation when shrinking, linear when enlarging) before the measure
    is computed, so that the same page photographed at 12 MP and at 2 MP gives
    comparable numbers.  With ``contrast_normalize=True`` the result is
    divided by the image intensity variance (both on the 0-255 scale), which
    removes the dependence on exposure/ink darkness but makes a blank page
    with sensor noise score high -- use with care (documented choice: off by
    default; the SCRIBE pipeline runs the detector after shadow removal, so
    contrast is already roughly normalised).
    """
    g = _gray_u8_scale(img)
    H, W = g.shape
    scale = long_side / max(H, W)
    if abs(scale - 1.0) > 1e-3:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        g = cv2.resize(g, (max(1, int(round(W * scale))), max(1, int(round(H * scale)))), interpolation=interp)
    lap = cv2.Laplacian(g, cv2.CV_64F, ksize=3)
    v = float(lap.var())
    if contrast_normalize:
        v = v / max(float(g.var()), 1e-6)
    return v


def is_blurred(img: np.ndarray, threshold: float = 100.0, long_side: int = 1024) -> bool:
    """True if the normalized variance of the Laplacian is below ``threshold``.

    ``threshold`` defaults to the folk value 100 (0-255 scale, long side 1024).
    This default is a PLACEHOLDER and must be calibrated on the project
    dataset; it is a parameter for exactly that reason.
    """
    return variance_of_laplacian_normalized(img, long_side=long_side) < threshold


def blur_severity(img: np.ndarray, thresholds: Sequence[float] = DEFAULT_SEVERITY_THRESHOLDS,
                  long_side: int = 1024) -> str:
    """Classify blur as 'none', 'mild', 'medium' or 'severe'.

    ``thresholds = (t_none, t_mild, t_medium)`` are decreasing cut-points on
    the normalized variance of the Laplacian: ``v >= t_none`` -> 'none',
    ``v >= t_mild`` -> 'mild', ``v >= t_medium`` -> 'medium', else 'severe'.
    The defaults are PLACEHOLDERS (not calibrated on real handwriting
    photos); calibrate them on the collected dataset and pass them in.
    """
    t_none, t_mild, t_medium = thresholds
    if not (t_none > t_mild > t_medium):
        raise ValueError("thresholds must be strictly decreasing (t_none > t_mild > t_medium)")
    v = variance_of_laplacian_normalized(img, long_side=long_side)
    if v >= t_none:
        return "none"
    if v >= t_mild:
        return "mild"
    if v >= t_medium:
        return "medium"
    return "severe"
