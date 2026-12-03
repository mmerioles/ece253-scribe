"""scribe_blur (vendored, restoration half only) -- Justin's blur module.

Copied from the development repo so `uv run blur/restore_blur_photos.py` works
inside the team environment (numpy / scipy / OpenCV / Pillow; scikit-image is
replaced by an OpenCV Otsu helper). Evaluation code (TrOCR, CER) lives in the
shared main.py, not here.

  psf        kernel utilities (motion / defocus PSFs, centring, NCC)
  synth      synthetic degradation helpers (to_float, blur, noise)
  nonblind   hyper-Laplacian non-blind deconvolution (FFT, edge taper)
  l0_deblur  Pan et al. CVPR'14 L0 intensity+gradient blind kernel estimation
  patch      text-patch selection for kernel estimation
  detect     variance-of-Laplacian blur detector / severity
"""
__version__ = "0.2.0"
from . import detect, l0_deblur, nonblind, patch, psf, synth  # noqa: F401
