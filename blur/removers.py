"""Blur removers built on the shared ArtifactRemover base class.

    from blur.removers import ClassicBlurRemover, LearnedBlurRemover
    clean = ClassicBlurRemover().filter(photo)          # photo: uint8 RGB (4000, 3000, 3)
    clean = LearnedBlurRemover().filter(photo)          # needs the NAFNet clone + fine-tuned weights

BlurRemover (default for the pipeline) routes by ink: pen → NAFNet, faint pencil →
classical v2; falls back to classical when the weights are missing.

All return a uint8 RGB array of the same shape. Blur removal works on the
luminance only, so the output is a grayscale page replicated to 3 channels with
paper mapped to white and ink to black (the same contrast-normalised image that
the OCR evaluation scored as ``__l0v2`` / ``__nafnet``). Neither needs ``back``.

ClassicBlurRemover  — L0 blind kernel estimation (Pan et al. 2014) + hyper-
    Laplacian deconvolution, v2 pencil fix and guards. ~30-40 s per page on a
    laptop CPU. When a guard rejects the kernel the contrast-stretched page is
    returned (``last_info['guard']`` says which guard fired).
LearnedBlurRemover  — NAFNet-width32 fine-tuned on synthetic handwriting blur
    (blur/learned/). ~1.5 s per page on a GPU, ~1 min on CPU. Needs torch. On
    first use it clones NAFNet into blur/learned/NAFNet and downloads the
    fine-tuned weights (206 MB, GitHub release asset) into blur/learned/weights/;
    both paths are git-ignored. Offline: put nafnet_hw_best.pth there yourself.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BLUR = Path(__file__).resolve().parent
sys.path[:0] = [str(BLUR.parent), str(BLUR), str(BLUR / "learned")]

from artifact_remover import HEIGHT, WIDTH, ArtifactRemover  # noqa: E402


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    return gray.astype(np.float32) / 255.0


def _to_rgb_uint8(page: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Float page in [0, 1] -> uint8 RGB at the requested (H, W)."""
    h, w = shape
    if page.shape != (h, w):
        interp = cv2.INTER_CUBIC if page.shape[0] < h else cv2.INTER_AREA
        page = cv2.resize(page.astype(np.float32), (w, h), interpolation=interp)
    gray = (np.clip(page, 0, 1) * 255).round().astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


class ClassicBlurRemover(ArtifactRemover):
    """L0 blind deblurring v2 (classical branch). Front photo only."""

    def __init__(self, flatten: bool = False, out_long: int = 2800, **overrides) -> None:
        """``flatten``: divide by a paper-brightness estimate first (helps pen pages
        with shadows, hurt the double-image pencil photo in our tests; off = the
        ``__l0v2`` setting). ``out_long``: resolution the deconvolution runs at;
        the result is resized back to the input size. Other keyword arguments
        override restore_blur_photos.py options (lam, ksize, min_kernel_ncc, ...)."""
        import restore_blur_photos as rbp
        self.rbp = rbp
        self.args = rbp.default_args(flatten=flatten, out_long=out_long, **overrides)
        self.last_info: dict = {}

    def filter(self, image: np.ndarray, back: np.ndarray | None = None, boxes=None) -> np.ndarray:
        """``boxes`` (optional): fractional line boxes [l, t, r, b] of this photo; they
        sharpen the ink-contrast estimate but are not required."""
        assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8, "uint8 RGB (H, W, 3) expected"
        g = _to_gray_float(image)
        res = self.rbp.restore_gray(g, self.args, boxes)
        self.last_info = {k: v for k, v in res.items() if k not in ("x_hat", "g_out", "g_out_n", "k_out")}
        return _to_rgb_uint8(res["x_hat"], image.shape[:2])


class LearnedBlurRemover(ArtifactRemover):
    """NAFNet-width32 fine-tuned on synthetic handwriting blur (learned branch)."""

    DEFAULT_REPO = BLUR / "learned" / "NAFNet"
    DEFAULT_CKPT = BLUR / "learned" / "weights" / "nafnet_hw_best.pth"
    # fine-tuned weights (206 MB) are not in git: published as a GitHub release asset
    WEIGHTS_URL = "https://github.com/mmerioles/ece253-scribe/releases/download/nafnet-weights-v1/nafnet_hw_best.pth"
    WEIGHTS_SHA256 = "7e65caca68625fab05389b13bfa03dc4a1a888ab9302570e48a21ac7da7ad0a4"
    WEIGHTS_BYTES = 206010373
    NAFNET_GIT = "https://github.com/megvii-research/NAFNet.git"

    @classmethod
    def ensure_assets(cls, ckpt: Path, repo: Path, download: bool = True) -> None:
        """Fetch the NAFNet code (git clone) and the fine-tuned weights (release asset)
        if they are missing. Both locations are git-ignored."""
        import subprocess, urllib.request, hashlib, shutil
        if not (repo / "basicsr" / "models" / "archs" / "NAFNet_arch.py").exists():
            if not download or shutil.which("git") is None:
                raise FileNotFoundError(f"NAFNet repo not found at {repo}. Run: git clone --depth 1 {cls.NAFNET_GIT} {repo}")
            print(f"[LearnedBlurRemover] cloning NAFNet into {repo} ...", flush=True)
            repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--depth", "1", cls.NAFNET_GIT, str(repo)], check=True)
        if not ckpt.exists():
            if not download:
                raise FileNotFoundError(f"NAFNet weights not found at {ckpt}; download {cls.WEIGHTS_URL}")
            print(f"[LearnedBlurRemover] downloading weights ({cls.WEIGHTS_BYTES / 1e6:.0f} MB) from {cls.WEIGHTS_URL} ...", flush=True)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".part")
            urllib.request.urlretrieve(cls.WEIGHTS_URL, tmp)
            h = hashlib.sha256()
            with tmp.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != cls.WEIGHTS_SHA256:
                tmp.unlink(missing_ok=True)
                raise RuntimeError("downloaded weights failed the checksum; delete and retry, or download manually: " + cls.WEIGHTS_URL)
            tmp.rename(ckpt)
            print(f"[LearnedBlurRemover] weights saved to {ckpt}", flush=True)

    def __init__(self, ckpt: str | Path | None = None, nafnet_repo: str | Path | None = None,
                 arch: str = "width32", device: str | None = None, work: int = 1400, download: bool = True) -> None:
        import restore_with_nafnet as rwn
        ckpt = Path(ckpt or self.DEFAULT_CKPT)
        repo = Path(nafnet_repo or self.DEFAULT_REPO)
        self.ensure_assets(ckpt, repo, download=download)
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.rwn = rwn
        self.work = work
        self.fn = rwn.load_model(repo, arch, ckpt, device)
        self.device = device
        self.last_info: dict = {}

    def filter(self, image: np.ndarray, back: np.ndarray | None = None) -> np.ndarray:
        assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8, "uint8 RGB (H, W, 3) expected"
        g = _to_gray_float(image)
        out, paper, contrast = self.rwn.restore_gray(g, self.fn, work=self.work)
        self.last_info = dict(paper=round(paper, 3), contrast=round(contrast, 3), device=self.device)
        return _to_rgb_uint8(out, image.shape[:2])


def estimate_ink_contrast(image: np.ndarray, work: int = 1400, patch_px: int = 256) -> float:
    """Ink contrast (paper 80th pct − ink 2nd pct, 0–1) on the darkest of three
    high-ink text patches inside the page polygon. Pen pages measure ≥ 0.32 on
    our captures, pencil ≤ 0.15; the darkest patch (minimum) is used so that a
    shadow band on a pencil page cannot masquerade as pen."""
    import restore_blur_photos as rbp
    from scribe_blur import patch as _patch
    g_work = rbp.resize_long(_to_gray_float(image), work)
    g_masked, (iy0, ix0, iy1, ix1) = rbp.page_masked(g_work)
    inner = g_masked[iy0:iy1, ix0:ix1]
    cs = []
    for by, bx, bh, bw in _patch.select_high_ink_patch(inner, patch_px, n=3):
        pt = g_work[by + iy0: by + iy0 + bh, bx + ix0: bx + ix0 + bw]
        cs.append(float(np.percentile(pt, 80) - np.percentile(pt, 2)))
    return min(cs) if cs else 0.0


class BlurRemover(ArtifactRemover):
    """Default blur remover for the pipeline: route by ink.

    Measured on our 20 photos, the fine-tuned NAFNet is best on every pen group
    (heavy blur 61 → 29 % CER) but the guarded classical v2 is better on faint
    pencil (where the network's output is unstable). This class estimates the
    ink contrast and sends pen (contrast ≥ ``pen_threshold``) to
    LearnedBlurRemover and pencil to ClassicBlurRemover. If the NAFNet weights
    are not installed it falls back to the classical branch for everything and
    says so once."""

    def __init__(self, pen_threshold: float = 0.25, learned: LearnedBlurRemover | None = None,
                 classic: ClassicBlurRemover | None = None) -> None:
        self.pen_threshold = pen_threshold
        self.classic = classic or ClassicBlurRemover()
        self.learned = learned
        if self.learned is None:
            try:
                self.learned = LearnedBlurRemover()
            except Exception as e:  # missing torch, offline, checksum failure ...
                print(f"[BlurRemover] learned branch unavailable ({type(e).__name__}: {str(e).splitlines()[0][:90]}); using classical v2 for all pages")
                self.learned = None
        self.last_info: dict = {}

    def filter(self, image: np.ndarray, back: np.ndarray | None = None) -> np.ndarray:
        c = estimate_ink_contrast(image)
        use_learned = self.learned is not None and c >= self.pen_threshold
        remover = self.learned if use_learned else self.classic
        out = remover.filter(image)
        self.last_info = dict(ink_contrast=round(c, 3), route="nafnet" if use_learned else "classical_v2", **remover.last_info)
        return out


if __name__ == "__main__":  # quick manual check: python blur/removers.py photo.jpg
    import argparse
    from PIL import Image, ImageOps

    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--learned", action="store_true")
    ap.add_argument("--auto", action="store_true", help="route by ink (BlurRemover)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    img = np.array(ImageOps.exif_transpose(Image.open(a.photo)).convert("RGB"))
    remover = BlurRemover() if a.auto else (LearnedBlurRemover() if a.learned else ClassicBlurRemover())
    result = remover.filter(img)
    print(remover.last_info)
    out = a.out or a.photo.with_name(a.photo.stem + ("__auto" if a.auto else "__learned" if a.learned else "__classic") + ".png")
    Image.fromarray(result).save(out)
    print("wrote", out, result.shape, result.dtype)
