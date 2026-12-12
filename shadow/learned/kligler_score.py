"""Score shadow removal on the Kligler test split against its shadow-free targets.

Per image and condition, at the photo's own resolution:
    psnr          PSNR on RGB
    psnr_shadow   PSNR on RGB inside the dataset's shadow mask; psnr_lit outside it
    psnr_mm       PSNR on luma after per-channel mean matching (our synthetic-set metric: ignores the overall
                  white level, which the classical method sets to a fixed 235); psnr_mm_shadow / psnr_mm_lit
                  the same inside / outside the shadow mask
    ssim          SSIM on luma; ssim_mm after mean matching (as for our synthetic set)
Conditions: the raw input, every outputs/bedsr/<run>/restored/<variant>/ with all 28 images, and with
--classic (laptop, needs shadow/classic) Bako-21, Mod 1 and Mod 1 + 2. Rows for conditions that aren't on
disk are kept from the existing CSV, so the laptop can add the classical rows to the cluster's file.

    python -I kligler_score.py [--run kligler] [--classic]
Writes outputs/bedsr/<run>/kligler_metrics.csv and prints the means.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
BASE = HERE.parent if HERE.name == "learned" and (HERE.parent / "inputs").is_dir() else HERE
DATA = BASE / "third_party" / "kligler" / "test"
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
KEYS = ("psnr", "psnr_shadow", "psnr_lit", "psnr_mm", "psnr_mm_shadow", "psnr_mm_lit", "ssim", "ssim_mm")
CLASSIC = ("bako21", "m1", "m12")


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float32)


def psnr(a, b, mask=None):
    d = (a - b) ** 2
    return float(10 * np.log10(255 ** 2 / (d[mask] if mask is not None else d).mean()))


def ssim(a, b, sigma=1.5, L=255.0):
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mu_a, mu_b = ndi.gaussian_filter(a, sigma), ndi.gaussian_filter(b, sigma)
    saa = ndi.gaussian_filter(a * a, sigma) - mu_a ** 2
    sbb = ndi.gaussian_filter(b * b, sigma) - mu_b ** 2
    sab = ndi.gaussian_filter(a * b, sigma) - mu_a * mu_b
    return ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))


def scores(out, gt, shadow):
    mm = np.clip(out, 0, 255) * (gt.reshape(-1, 3).mean(0) / np.maximum(out.reshape(-1, 3).mean(0), 1e-6))
    Ym, Yg = mm @ LUMA, gt @ LUMA
    return dict(psnr=psnr(out, gt), psnr_shadow=psnr(out, gt, shadow), psnr_lit=psnr(out, gt, ~shadow),
                psnr_mm=psnr(Ym, Yg), psnr_mm_shadow=psnr(Ym, Yg, shadow), psnr_mm_lit=psnr(Ym, Yg, ~shadow),
                ssim=float(ssim(out @ LUMA, Yg).mean()), ssim_mm=float(ssim(Ym, Yg).mean()))


def classical(rgb):
    """Bako-21, Mod 1 and Mod 1 + 2 with our CV-chosen k* and delta*. The page fills the photo, so its
    corners are the image corners (as for our synthetic pages)."""
    sys.path.insert(0, str(BASE / "classic"))
    import deshadow as ds
    H, W = rgb.shape[:2]
    corners = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
    bako21, _ = ds.restore(rgb, corners, "bako")
    m12, info = ds.remove_shadow(rgb, corners)
    return dict(bako21=bako21, m1=info["mod1_output"], m12=m12)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="kligler")
    ap.add_argument("--classic", action="store_true", help="also run and score the classical methods (laptop)")
    ap.add_argument("--limit", type=int, help="only the first N images (dry runs)")
    args = ap.parse_args()
    run = BASE / "outputs" / "bedsr" / args.run
    names = sorted(p.stem for p in (DATA / "input").glob("*.jpg"))
    if len(names) != 28:
        sys.exit(f"expected 28 Kligler test images in {DATA / 'input'}, found {len(names)} (run kligler_get_data.sh)")
    names = names[:args.limit] if args.limit else names
    conds = ["input"] + sorted(d.name for d in (run / "restored").glob("*")
                               if d.name not in CLASSIC and all((d / f"{n}.png").exists() for n in names))
    if args.classic:
        conds += list(CLASSIC)

    rows = []
    for i, n in enumerate(names, 1):
        rgb, gt = load(DATA / "input" / f"{n}.jpg"), load(DATA / "target" / f"{n}.jpg")
        shadow = np.asarray(Image.open(DATA / "mask" / f"{n}.jpg").convert("L")) > 127
        outs = {"input": rgb}
        if args.classic:
            done = all((run / "restored" / c / f"{n}.png").exists() for c in CLASSIC)
            for c, out in (classical(rgb) if not done else {}).items():
                (run / "restored" / c).mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8)).save(run / "restored" / c / f"{n}.png")
        for c in conds:
            out = outs[c] if c in outs else load(run / "restored" / c / f"{n}.png")
            rows.append(dict(image=n, doc=n.split("_")[0], cond=c, **scores(out, gt, shadow)))
        print(f"[{i:2d}/{len(names)}] {n}: " + "  ".join(f"{r['cond']} {r['psnr']:.2f}" for r in rows[-len(conds):]),
              flush=True)

    path = run / "kligler_metrics.csv"
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["cond"] not in conds] + rows
    run.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "doc", "cond", *KEYS])
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    order = list(dict.fromkeys(r["cond"] for r in rows))
    docs = sorted({r["doc"] for r in rows})
    mean = lambda c, k, doc=None: np.mean([float(r[k]) for r in rows if r["cond"] == c and doc in (None, r["doc"])])  # noqa: E731
    print(f"\nmeans over {len(names)} images (PSNR in dB):")
    keys = [k for k in KEYS if all(r.get(k, "") != "" for r in rows)]
    print(f"{'condition':30s}" + "".join(f"{k:>15s}" for k in keys) + "".join(f"{'psnr_mm ' + d[-2:]:>12s}" for d in docs))
    for c in order:
        print(f"{c:30s}" + "".join(f"{mean(c, k):15.4f}" if k.startswith("ssim") else f"{mean(c, k):15.2f}" for k in keys)
              + "".join(f"{mean(c, 'psnr_mm', d):12.2f}" for d in docs))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
