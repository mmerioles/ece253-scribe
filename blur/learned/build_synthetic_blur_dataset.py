#!/usr/bin/env python
"""Build a synthetic blurred/sharp paired dataset from clean handwriting images.

Intended input: a directory of clean text-line or page images (e.g. the IAM
line images once downloaded -- IAM requires registration so it is NOT
bundled; any folder of PNG/JPG images works).  For every image we draw a
random blur kernel, convolve, add Gaussian noise and optionally re-encode as
JPEG, and save::

    <out>/sharp/<stem>_<k>.png
    <out>/blur/<stem>_<k>.png
    <out>/manifest.csv   (sharp_path, blur_path, kernel_type, length, angle,
                          radius, noise_sigma, jpeg_quality, split)

Kernel parameters
-----------------
* motion : linear kernel, length U[5, 25] px, angle U[0, 180) deg.
* defocus: disk kernel, radius U[1, 5] px.
Chosen 50/50 unless ``--kernel`` fixes one type.  Noise sigma is drawn
uniformly from ``[--noise_min, --noise_max]`` (in [0,1] units).  JPEG
re-encoding at a random quality in ``[--jpeg_min, --jpeg_max]`` is applied
with probability ``--jpeg_prob``.  The train/val split is decided once per
*source* image from a hash of its relative path, so all degraded copies of
one image land in the same split; output stems include the relative parent
folders (``sub__dir__name_k``) so files from different folders never collide.

The kernels are implemented locally in this script (``motion_kernel``,
``disk_kernel``) so the script is standalone; the package's own PSF module
is the long-term home of these helpers.

Self-test
---------
``python scripts/build_synthetic_blur_dataset.py --selftest --out /tmp/x``
generates a handful of dummy "handwriting" images with PIL, runs the full
pipeline on them, and checks the manifest row count.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Kernels (local copies; see module docstring)
# ---------------------------------------------------------------------------
def motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    """Linear motion-blur PSF of the given length (px) and angle (degrees).

    The kernel is rasterised with anti-aliasing (``cv2.line`` with LINE_AA)
    on an odd-sized canvas and normalised to sum 1.
    """
    length = max(1.0, float(length))
    size = int(math.ceil(length)) | 1
    size = max(size, 3)
    k = np.zeros((size, size), dtype=np.float32)
    c = (size - 1) / 2.0
    dx = math.cos(math.radians(angle_deg)) * (length - 1) / 2.0
    dy = math.sin(math.radians(angle_deg)) * (length - 1) / 2.0
    # draw in a 16x supersampled space for sub-pixel accuracy
    shift = 4
    p0 = (int(round((c - dx) * (1 << shift))), int(round((c - dy) * (1 << shift))))
    p1 = (int(round((c + dx) * (1 << shift))), int(round((c + dy) * (1 << shift))))
    cv2.line(k, p0, p1, 1.0, thickness=1, lineType=cv2.LINE_AA, shift=shift)
    s = k.sum()
    if s <= 0:
        k[int(c), int(c)] = 1.0
        s = 1.0
    return k / s


def disk_kernel(radius: float) -> np.ndarray:
    """Defocus (uniform disk) PSF of the given radius in pixels, sum 1.

    Edge pixels are area-weighted by 4x4 supersampling so non-integer radii
    give smoothly varying kernels.
    """
    radius = max(0.5, float(radius))
    r_int = int(math.ceil(radius))
    size = 2 * r_int + 1
    ss = 4
    yy, xx = np.mgrid[0 : size * ss, 0 : size * ss]
    cx = cy = (size * ss - 1) / 2.0
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius * ss) ** 2
    k = inside.reshape(size, ss, size, ss).mean(axis=(1, 3)).astype(np.float32)
    return k / k.sum()


def apply_kernel(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Convolve a float image (grey or colour) with ``k`` using replicate borders."""
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)


def degrade(
    sharp: np.ndarray,
    rng: random.Random,
    kernel: str,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict]:
    """Blur + noise (+ JPEG) one float32 image in [0,1]; return image and params."""
    params: dict = {"kernel_type": kernel, "length": "", "angle": "", "radius": ""}
    if kernel == "motion":
        length = rng.uniform(args.motion_min, args.motion_max)
        angle = rng.uniform(0.0, 180.0)
        k = motion_kernel(length, angle)
        params.update(length=f"{length:.2f}", angle=f"{angle:.1f}")
    elif kernel == "defocus":
        radius = rng.uniform(args.defocus_min, args.defocus_max)
        k = disk_kernel(radius)
        params.update(radius=f"{radius:.2f}")
    else:
        raise ValueError(kernel)
    blurred = apply_kernel(sharp, k)
    sigma = rng.uniform(args.noise_min, args.noise_max)
    np_rng = np.random.default_rng(rng.getrandbits(32))
    blurred = blurred + np_rng.normal(0.0, sigma, blurred.shape).astype(np.float32)
    blurred = np.clip(blurred, 0.0, 1.0)
    params["noise_sigma"] = f"{sigma:.4f}"
    q = ""
    if args.jpeg_prob > 0 and rng.random() < args.jpeg_prob:
        q = rng.randint(args.jpeg_min, args.jpeg_max)
        u8 = (blurred * 255.0 + 0.5).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            blurred = dec.astype(np.float32) / 255.0
    params["jpeg_quality"] = str(q)
    return blurred, params


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file())


def load_float(p: Path, gray: bool) -> np.ndarray:
    flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    im = cv2.imread(str(p), flag)
    if im is None:
        raise RuntimeError(f"cannot read {p}")
    return im.astype(np.float32) / 255.0


def save_u8(p: Path, img: np.ndarray) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8))


def source_stem(rel: Path) -> str:
    """Collision-free output stem: relative parent folders joined with '__'.

    ``lines/a01/a01-000u.png`` -> ``lines__a01__a01-000u``; a file at the
    root keeps its own stem.
    """
    parts = [q for q in rel.parent.parts if q not in ("", ".")]
    return "__".join([*parts, rel.stem])


def split_for_source(rel: Path, val_frac: float, seed: int) -> str:
    """Deterministic train/val assignment from a hash of the relative path."""
    h = hashlib.sha1(f"{seed}:{rel.as_posix()}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(1 << 64)
    return "val" if u < val_frac else "train"


def make_dummy_images(d: Path, n: int = 4, seed: int = 0) -> list[Path]:
    """Write ``n`` synthetic 'handwriting-like' line images (PIL text + strokes)."""
    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed)
    d.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    out = []
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "scribe", "ece"]
    for i in range(n):
        w, h = 256, 64
        im = Image.new("L", (w, h), 245)
        dr = ImageDraw.Draw(im)
        txt = " ".join(rng.choice(words) for _ in range(4))
        dr.text((8, 20), txt, fill=20, font=font)
        for _ in range(3):  # a few random strokes
            x0, y0 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            x1, y1 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            dr.line((x0, y0, x1, y1), fill=40, width=2)
        p = d / f"dummy_{i:02d}.png"
        im.save(p)
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    src = Path(args.src)
    out = Path(args.out)
    images = list_images(src)
    if not images:
        print(f"no images found under {src}", file=sys.stderr)
        return 1
    if args.limit:
        images = images[: args.limit]
    rows = []
    for p in images:
        sharp = load_float(p, gray=not args.color)
        rel = p.relative_to(src)
        # split is decided ONCE per source image (stable hash of its relative
        # path) so degraded copies of one image never straddle train/val
        split = split_for_source(rel, args.val_frac, args.seed)
        for k_idx in range(args.per_image):
            kernel = args.kernel if args.kernel != "mixed" else rng.choice(["motion", "defocus"])
            blurred, params = degrade(sharp, rng, kernel, args)
            stem = f"{source_stem(rel)}_{k_idx}"
            sp = out / "sharp" / f"{stem}.png"
            bp = out / "blur" / f"{stem}.png"
            save_u8(sp, sharp)
            save_u8(bp, blurred)
            rows.append(
                {
                    "sharp_path": str(sp),
                    "blur_path": str(bp),
                    "source": str(p),
                    **params,
                    "split": split,
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    fields = [
        "sharp_path", "blur_path", "source", "kernel_type", "length", "angle",
        "radius", "noise_sigma", "jpeg_quality", "split",
    ]
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} pairs to {out} (manifest.csv)")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="directory of clean images (searched recursively)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--kernel", choices=["mixed", "motion", "defocus"], default="mixed")
    ap.add_argument("--per_image", type=int, default=1, help="degraded copies per clean image")
    ap.add_argument("--motion_min", type=float, default=5.0)
    ap.add_argument("--motion_max", type=float, default=25.0)
    ap.add_argument("--defocus_min", type=float, default=1.0)
    ap.add_argument("--defocus_max", type=float, default=5.0)
    ap.add_argument("--noise_min", type=float, default=0.0)
    ap.add_argument("--noise_max", type=float, default=0.02)
    ap.add_argument("--jpeg_prob", type=float, default=0.5)
    ap.add_argument("--jpeg_min", type=int, default=60)
    ap.add_argument("--jpeg_max", type=int, default=95)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--color", action="store_true", help="keep 3 channels (default grey)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N source images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true", help="generate dummy inputs and run on them")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        out = Path(args.out)
        dummy_dir = out / "_dummy_src"
        n = 4
        make_dummy_images(dummy_dir, n=n // 2, seed=args.seed)
        make_dummy_images(dummy_dir / "sub", n=n - n // 2, seed=args.seed + 1)
        args.src = str(dummy_dir)
        args.per_image = max(args.per_image, 2)
        rc = build(args)
        if rc != 0:
            return rc
        with (out / "manifest.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected = n * args.per_image
        if len(rows) != expected:
            print(f"selftest FAILED: {len(rows)} rows, expected {expected}", file=sys.stderr)
            return 2
        for r in rows:
            if not (Path(r["sharp_path"]).exists() and Path(r["blur_path"]).exists()):
                print(f"selftest FAILED: missing file in row {r}", file=sys.stderr)
                return 2
        if len({r["blur_path"] for r in rows}) != len(rows):
            print("selftest FAILED: output path collision", file=sys.stderr)
            return 2
        by_src: dict = {}
        for r in rows:
            by_src.setdefault(r["source"], set()).add(r["split"])
        if any(len(v) > 1 for v in by_src.values()):
            print("selftest FAILED: a source image appears in both splits", file=sys.stderr)
            return 2
        print("selftest OK")
        return 0
    if not args.src:
        print("--src is required unless --selftest", file=sys.stderr)
        return 1
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
