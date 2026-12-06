"""Shadow removers built on the shared ArtifactRemover base class.

    clean = ClassicShadowRemover().filter(photo)
    clean = LearnedShadowRemover().filter(photo)

Both take any uint8 RGB photo (H, W, 3) and return the same shape. Our shadow photos are cropped
pages of 2294x3247 to 2815x3866 px, so neither remover requires exactly HEIGHT x WIDTH.
"""
import sys
from pathlib import Path

import numpy as np

SHADOW = Path(__file__).resolve().parent
sys.path[:0] = [str(SHADOW.parent), str(SHADOW / "classic"), str(SHADOW / "learned")]

from artifact_remover import ArtifactRemover  # noqa: E402


def check(image):
    assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8, (image.shape, image.dtype)


class ClassicShadowRemover(ArtifactRemover):
    """Bako et al. with our Mod 1 (block size from stroke width) and Mod 2 (region-aware matte)."""

    def __init__(self) -> None:
        import deshadow
        self.ds = deshadow

    def filter(self, image: np.ndarray, back: np.ndarray | None = None) -> np.ndarray:
        check(image)
        out, _ = self.ds.remove_shadow(image.astype(np.float32), self.ds.page_corners(image))
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class LearnedShadowRemover(ArtifactRemover):
    """BEDSR-Net fine-tuned on synthetic shadows over handwriting (run ft1), run at 2048 x 1536.

    mode="ratio" (default) applies the network's smoothed paper gain to the full-resolution photo;
    mode="direct" returns the network output resized back. Needs shadow/third_party/bedsr
    (learned/setup_bedsr.sh) and the fine-tuned weights in learned/weights/ (see learned/README.md).
    """

    def __init__(self, weights: str | Path | None = None, mode: str = "ratio", device: str | None = None) -> None:
        import torch
        import run_bedsr
        self.rb, self.mode = run_bedsr, mode
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = Path(weights) if weights else SHADOW / "learned" / "weights"
        run_bedsr.verify_files(run_bedsr.DEFAULT_BEDSR, pretrained=False)
        run_bedsr.verify_finetuned(weights)
        run_bedsr.fp32_strict()
        self.benet, self.gen = run_bedsr.build_models(run_bedsr.DEFAULT_BEDSR, self.device, weights)

    def filter(self, image: np.ndarray, back: np.ndarray | None = None) -> np.ndarray:
        check(image)
        return self.rb.run_one(self.benet, self.gen, np.array(image), (2048, 1536), self.device, False,
                               self.mode)["photo"]
