"""The four shadow figures of the final report -> shadow/report/figures/fig{1,2,3,4}_*.jpg.

    uv run --group shadow python shadow/report/make_figures.py [--out DIR]

fig1_classical  classical pipeline (block diagram)
fig2_tuning     block size / stroke width against stroke F and edge error H (from results/sweep.csv)
fig3_learned    learned pipeline (block diagram)
fig4_example    sheet 8, photo 2: input, published BEDSR-Net (full res, 2048x1536), fine-tuned (direct, ratio),
                classical Mod 1 + 2. Needs the restored images in outputs/ (classical pipeline + BEDSR runs);
                skipped when they are missing, so the committed fig4 stays.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
SHADOW = HERE.parent
sys.path.insert(0, str(SHADOW / "classic"))
import experiments as ex  # noqa: E402

YELLOW = "#FFF2A8"
COL = {"bako21": "#4C72B0", "m1": "#DD8452", "m12": "#55A868"}
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "figure.facecolor": "white"})


def save(fig, out, name, max_w=1600):
    """200-dpi PNG -> JPEG at most max_w wide (the size pasted into the report)."""
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{name}.png"
    fig.savefig(png)
    plt.close(fig)
    with Image.open(png) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        im.save(out / f"{name}.jpg", quality=92)
    png.unlink()
    print("wrote", os.path.relpath(out / f"{name}.jpg", SHADOW.parent))


def diagram():
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.set_xlim(-2, 102)
    ax.set_ylim(-5, 35)
    ax.axis("off")

    def box(x, y, w, h, text, mod=False, fs=9.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=YELLOW if mod else "white", ec="#333333" if mod else "#4C72B0", lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2))

    def legend(text):
        ax.add_patch(FancyBboxPatch((0, -3.6), 2.6, 2.2, boxstyle="round,pad=0.2", fc=YELLOW, ec="#333333"))
        ax.text(3.6, -2.5, text, va="center", fontsize=9.5)

    return fig, ax, box, arrow, legend


def fig1_classical(out):
    fig, ax, box, arrow, legend = diagram()
    y1, y2, h = 20, 3, 9
    box(0, y1, 10, h, "shadowed\nphoto c")
    box(14, y1, 15, h, "measure stroke\nwidth w (Crofton)", True)
    box(33, y1, 11, h, "block size\nb = k·w", True)
    box(48, y1, 23, h, "per block: 3-cluster GMM\n→ paper colour (brightest)", fs=9)
    box(75, y1, 25, h, "smooth grid (median, Gauss)\n→ Lanczos → paper map ℓ", fs=9)
    for a, b in ((10, 14), (29, 33), (44, 48), (71, 75)):
        arrow(a + 0.6, y1 + h / 2, b - 0.6, y1 + h / 2)
    box(58, y2, 42, h, "shadow boundary from ℓ → re-estimate ℓ on each\nside → blend with matte W (closing background)",
        True, fs=9)
    box(29, y2, 25, h, "output  c · T / ℓ\n(Bako: c · g / ℓ)", fs=9.5)
    box(0, y2, 25, h, "even lighting, grey tones kept\n→ TrOCR / binarisation", fs=9)
    arrow(87.5, y1 - 0.6, 87.5, y2 + h + 0.6)
    arrow(58 - 0.6, y2 + h / 2, 54 + 0.6, y2 + h / 2)
    arrow(29 - 0.6, y2 + h / 2, 25 + 0.6, y2 + h / 2)
    ax.text(50, 32.5, "Classical branch: Bako et al. 2016 (ACCV), modified for handwriting", ha="center",
            fontsize=11, style="italic")
    legend("our modification (ablation: fixed b → adaptive b = Mod 1 → + region-aware = Mod 2)")
    save(fig, out, "fig1_classical")


def fig2_tuning(out):
    sw = ex.read_csv(ex.RESULTS / "sweep.csv")
    sel = ex.selected()
    wbar = np.mean([r["w"] for r in sw if r["cond"] == "raw"])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(wspace=0.3))

    def mean_se(rows, key):
        v = np.array([r[key] for r in rows], float) * (100 if key == "H" else 1)
        v = v[np.isfinite(v)]
        return v.mean(), v.std(ddof=1) / np.sqrt(len(v))

    for key, a, ylab in (("otsu_F", axs[0], "stroke F (Otsu)"), ("H", axs[1], "boundary-zone deviation H (%)")):
        fixed = [[r for r in sw if r["cond"] == "bako" and r["k"] == "" and r["b"] == b] for b in ex.B_GRID]
        x = [np.mean([r["b"] / r["w"] for r in rows]) for rows in fixed]
        m, e = zip(*[mean_se(rows, key) for rows in fixed])
        a.errorbar(x, m, e, fmt="s--", color=COL["bako21"], ms=4, lw=1.2, capsize=2, label="Bako, fixed b = 11…61")
        for b, xi, mi in zip(ex.B_GRID, x, m):
            a.annotate(str(b), (xi, mi), textcoords="offset points", xytext=(0, 6), fontsize=7.5, ha="center",
                       color=COL["bako21"])
        for cond, col, lab in (("bako", COL["m1"], "Mod 1: b = k·w"), ("region", COL["m12"], "Mod 1 + Mod 2 (no gate)")):
            by_k = [[r for r in sw if r["cond"] == cond and r["k"] != "" and float(r["k"]) == k] for k in ex.K_GRID]
            m, e = zip(*[mean_se(rows, key) for rows in by_k])
            a.errorbar(ex.K_GRID, m, e, fmt="o-", color=col, ms=4, lw=1.8, capsize=2, label=lab)
        a.axvspan(21 / (2 * wbar), 21 / (0.5 * wbar), color="#4C72B0", alpha=0.07)
        for v in {v["k_star"] for v in sel.values()}:
            a.axvline(v, color=COL["m1"], ls=":", lw=1)
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"])
        a.set_xlim(0.6, 5)
        a.set_xlabel("block size / stroke width  (b / w)")
        a.set_ylabel(ylab)
    axs[1].legend(fontsize=8, loc="upper left")
    ks = sorted({v["k_star"] for v in sel.values()})
    fig.suptitle(f"Tuning the block size relative to stroke width (w̄ = {wbar:.1f} px, mean ± SE over 30 photos)\n"
                 f"shaded: b/w a fixed b = 21 would span at capture scales 0.5–2×;  dotted: CV-selected "
                 f"k* = {', '.join(f'{k:g}' for k in ks)} (all 5 folds)", fontsize=9.5, y=1.04)
    save(fig, out, "fig2_tuning")


def fig3_learned(out):
    fig, ax, box, arrow, legend = diagram()
    y1, y2, h = 20, 3, 9
    box(0, y1, 13, h, "shadowed\nphoto (full\nresolution)")
    box(17, y1, 14, h, "resize to\n2048 × 1536")
    box(35, y1, 26, h, "BE-Net (small CNN)\n→ paper colour\n+ attention map", True, fs=9)
    box(65, y1, 35, h, "SR-Net (U-Net), input: photo,\nattention map, flat paper colour\n→ shadow-free page", True, fs=9)
    for a, b in ((13, 17), (31, 35), (61, 65)):
        arrow(a + 0.6, y1 + h / 2, b - 0.6, y1 + h / 2)
    box(62, y2, 38, h, "gain = output / input on paper pixels,\nsmoothed, upsampled to full resolution",
        True, fs=9)
    box(29, y2, 29, h, "output = photo × gain\n(ink pixels are the photo's own)", True, fs=9)
    box(0, y2, 25, h, "even lighting\n→ TrOCR", fs=9.5)
    arrow(82.5, y1 - 0.6, 82.5, y2 + h + 0.6)
    arrow(62 - 0.6, y2 + h / 2, 58 + 0.6, y2 + h / 2)
    arrow(29 - 0.6, y2 + h / 2, 25 + 0.6, y2 + h / 2)
    ax.text(50, 32.5, "Learned branch: BEDSR-Net (Lin et al., CVPR 2020), fine-tuned, ratio mode", ha="center",
            fontsize=11, style="italic")
    legend("our change (both networks fine-tuned on handwriting; ratio mode instead of the network's pixels)")
    save(fig, out, "fig3_learned")


def fig4_example(out, name="sheet08_distorted2"):
    o = SHADOW / "outputs"
    panels = {"input": SHADOW / "inputs/sheet08/distorted-02" / f"{name}.png",
              "v1 full": o / "bedsr/v1/restored/bedsr_full" / f"{name}.png",
              "pre 2048": o / "bedsr/ft1/restored/bedsr_pre_2048x1536" / f"{name}.png",
              "ft1 2048": o / "bedsr/ft1/restored/bedsr_ft1_2048x1536" / f"{name}.png",
              "ft1 ratio": o / "bedsr/ft1/restored/bedsr_ft1_2048x1536_ratio" / f"{name}.png",
              "classical m12": o / "restored/m12" / f"{name}.png"}
    missing = [str(p.relative_to(SHADOW)) for p in panels.values() if not p.exists()]
    if missing:
        print("skip fig4_example: missing", ", ".join(missing))
        return
    fig, axs = plt.subplots(1, len(panels), figsize=(3 * len(panels), 4.4), gridspec_kw=dict(wspace=0.03))
    for a, (title, path) in zip(axs, panels.items()):
        with Image.open(path) as im:
            im = im.convert("RGB")
            a.imshow(im.resize((im.width // 4, im.height // 4), Image.LANCZOS))
        a.set_title(title, fontsize=8, loc="left")
        a.axis("off")
    save(fig, out, "fig4_example")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    args = ap.parse_args()
    for f in (fig1_classical, fig2_tuning, fig3_learned, fig4_example):
        f(args.out)


if __name__ == "__main__":
    main()
