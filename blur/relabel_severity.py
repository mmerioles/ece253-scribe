"""Re-label blur severity from MEASURED blur instead of the shutter setting.

The capture protocol labelled photos "mild" (1/30 s) and "severe" (1/8 s), but
hand movement varies shot to shot and the two groups overlap badly. Two
measurements are computed for every blurred photo, both after rectifying the
photo and the clean photo of the same page into a common page frame (page
corners on the dark desk, as in make_boxes.py; text rows only):

* ``radius_px`` -- PRIMARY. The blur kernel that maps the clean page to the
  blurred page is estimated by Wiener deconvolution (clean as the reference),
  thresholded at 10 % of its peak, and its RMS radius about its centroid is
  reported in pixels of the 850-px-wide page frame (1 px ~ 0.25 mm on letter
  paper; strokes are 2-3 px). Registration residual alone gives ~1.0-1.4 px
  (clean vs clean). This correlates with the TrOCR character error rate of the
  un-restored photo (Spearman 0.59 over 20 photos; 0.66 on pen).
* ``lapv_ratio`` -- the variance-of-Laplacian ratio to the clean photo, kept
  for reference. On real captures it does NOT track CER (Spearman -0.18):
  noise dominates it on faint pencil, and a double image (shake with a pause)
  keeps its high frequencies. It is therefore not used for the label.

Default bins (radius_px): light < 4, moderate 4-8, heavy >= 8, chosen on the
Nov-22 distribution (20 photos -> 7 / 7 / 6) and roughly 1x / 2x / 3x+ the
stroke width. Mean un-restored CER per bin on that run: 13 % / 27 % / 52 %.

    uv run blur/relabel_severity.py                 # writes blur/severity.csv
    uv run blur/relabel_severity.py --bins 4 8
Needs numpy + Pillow only.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from make_boxes import PAGE_H, PAGE_W, homography, page_corners, warp_to_page

NAME = re.compile(r"^(?P<writer>[a-z]+)_(?P<page>p\d+)_(?P<cond>[a-z_]+?)(?:__(?P<method>[a-z0-9]+))?$")
BLUR_CONDS = ("blur_motion_mild", "blur_motion_severe", "blur_defocus_moderate")
LABELS = ("light", "moderate", "heavy")


def rectified_gray(path: Path, long_side: int = 1400) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    W, H = img.size
    s = long_side / max(W, H)
    g = np.asarray(img.resize((round(W * s), round(H * s)), Image.BILINEAR), dtype=np.float32)
    c = page_corners(g)
    Hm = homography(np.array([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]], float), c)
    return warp_to_page(g, Hm)


def text_band(page: np.ndarray) -> np.ndarray:
    return page[int(0.06 * PAGE_H): int(0.95 * PAGE_H), int(0.05 * PAGE_W): int(0.95 * PAGE_W)].astype(np.float64)


def lapv(page: np.ndarray) -> float:
    """Variance of the Laplacian on the text rows after a sigma=1 Gaussian."""
    im = Image.fromarray(text_band(page).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    a = np.asarray(im, dtype=np.float64)
    lap = -4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    return float(lap.var())


def kernel_radius(clean: np.ndarray, blur: np.ndarray, ks: int = 31, eps_frac: float = 0.3, thr: float = 0.1) -> float:
    """RMS radius (px) of the Wiener-estimated kernel that maps clean -> blur."""
    def prep(x):
        x = text_band(x)
        lo, hi = np.percentile(x, (2, 98))
        x = (x - lo) / max(hi - lo, 1e-6)
        x -= x.mean()
        return x * np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
    a, b = prep(clean), prep(blur)
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    P = np.abs(A) ** 2
    K = np.fft.fftshift(np.real(np.fft.ifft2(B * np.conj(A) / (P + eps_frac * P.mean()))))
    cy, cx = np.array(K.shape) // 2
    k = np.clip(K[cy - ks: cy + ks + 1, cx - ks: cx + ks + 1], 0, None)
    k[k < thr * k.max()] = 0
    k /= k.sum()
    ys, xs = np.mgrid[-ks: ks + 1, -ks: ks + 1]
    my, mx = (k * ys).sum(), (k * xs).sum()
    return float(np.sqrt((k * ((ys - my) ** 2 + (xs - mx) ** 2)).sum()))


def label(radius: float, bins) -> str:
    lo, hi = bins
    return "light" if radius < lo else ("moderate" if radius < hi else "heavy")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent / "inputs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "severity.csv")
    ap.add_argument("--bins", type=float, nargs=2, default=(4.0, 8.0), metavar=("LIGHT_MAX", "MODERATE_MAX"),
                    help="radius_px cut points")
    args = ap.parse_args()

    pages: dict[str, dict[str, Path]] = {}
    for p in sorted(args.inputs.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        m = NAME.match(p.stem)
        if m and not m.group("method"):
            pages.setdefault(m.group("page"), {})[m.group("cond")] = p

    rows = []
    for page, d in sorted(pages.items()):
        if "clean" not in d:
            continue
        clean = rectified_gray(d["clean"])
        ref_lapv = lapv(clean)
        self_r = kernel_radius(clean, clean)
        for cond in BLUR_CONDS:
            if cond not in d:
                continue
            b = rectified_gray(d[cond])
            r = kernel_radius(clean, b)
            rows.append(dict(page=page, condition=cond, intended=cond.split("_")[-1],
                             radius_px=round(r, 2), self_check_px=round(self_r, 2),
                             lapv_ratio=round(lapv(b) / ref_lapv, 3), measured=label(r, args.bins), file=d[cond].name))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'page':<5} {'condition':<24} {'intended':<9} {'radius':>7} {'lapv':>6}  measured")
    for r in rows:
        print(f"{r['page']:<5} {r['condition']:<24} {r['intended']:<9} {r['radius_px']:7.2f} {r['lapv_ratio']:6.2f}  {r['measured']}")
    c = Counter((r["intended"], r["measured"]) for r in rows)
    print("\nintended -> measured")
    for k in sorted(c):
        print(f"  {k[0]:<9} -> {k[1]:<9} {c[k]}")
    print("counts:", Counter(r["measured"] for r in rows))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
