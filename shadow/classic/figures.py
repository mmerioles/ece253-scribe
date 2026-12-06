"""Figures for the shadow slides (s6_*, s7_*) and the report (r_*) -> shadow/figures/.

    uv run --group shadow shadow/classic/figures.py              # all
    uv run --group shadow shadow/classic/figures.py s6_example   # one

Every photo shown is a held-out output, converted from its Display P3 profile to sRGB.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image, ImageCms  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deshadow as ds  # noqa: E402
import eval_shadow as ev  # noqa: E402
import experiments as ex  # noqa: E402

SHADOW = Path(__file__).resolve().parents[1]
FIG = SHADOW / "figures"
RES = SHADOW / "results"
OUT = SHADOW / "outputs"
COL = {"scan": "#222222", "raw": "#9E9E9E", "global": "#C7C7C7", "closediv": "#8172B3", "bako21": "#4C72B0",
       "bakob": "#8FB0D9", "m1": "#DD8452", "m12": "#55A868", "m2hard": "#A6D8A8"}
LAB = {"scan": "scan", "raw": "raw photo", "global": "global gain", "closediv": "closing-div.", "bako21": "Bako-21",
       "bakob": "Bako-b*", "m1": "+Mod 1", "m12": "+Mod 1+2", "m2hard": "Mod 2, hard mask"}
YELLOW = "#FFF2A8"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "figure.facecolor": "white"})
SRGB = ImageCms.createProfile("sRGB")


def to_srgb(img):
    icc = img.info.get("icc_profile")
    if not icc:
        return img.convert("RGB")
    return ImageCms.profileToProfile(img.convert("RGB"), ImageCms.ImageCmsProfile(io.BytesIO(icc)), SRGB,
                                     outputMode="RGB")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def sel():
    return {int(k): v for k, v in json.loads((RES / "selected_params.json").read_text()).items()}


def photo(name):
    return next(p for p in ev.photos() if p["name"] == name)


def summary():
    return {r["cond"]: r for r in ex.read_csv(RES / "condition_summary.csv")}


def drop_bakob(conds):
    # Bako-b* is the same as Bako-21 when every fold picked b* = 21
    if all(v["b_star"] == 21 for v in sel().values()):
        return [c for c in conds if c != "bakob"]
    return conds


def per_sheet_mean(rows, cond, key):
    return ex.per_sheet([r for r in rows if r["cond"] == cond], lambda rs: float(np.nanmean([r[key] for r in rs])))


def s6_pipeline():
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
    ax.add_patch(FancyBboxPatch((0, -3.6), 2.6, 2.2, boxstyle="round,pad=0.2", fc=YELLOW, ec="#333333"))
    ax.text(3.6, -2.5, "our modification (ablation: fixed b → adaptive b = Mod 1 → + region-aware = Mod 2)",
            va="center", fontsize=9.5)
    save(fig, "s6_pipeline")


def float_outputs(ph, s):
    """Held-out float outputs (raw, Bako-21, Mod 1, Mod 1+2, closing-div.) for one photo, recomputed."""
    rgb, _ = ds.load_rgb(ph["path"])
    masks = ev.photo_masks(ph, rgb)
    page = masks["omega"]
    w, _ = ds.stroke_width(rgb, page)
    b21 = ds.bako(rgb, page, 21)
    b1 = ds.bako(rgb, page, ds.block_from_width(w, s["k_star"]))
    rr = ds.region_refine(rgb, page, b1, w, matte=True)
    outs = dict(raw=rgb, bako21=ds.apply_gain(rgb, b21["paper"], b21["g"], page),
                m1=ds.apply_gain(rgb, b1["paper"], b1["g"], page))
    outs["m12"] = ds.apply_gain(rgb, rr["paper"], b1["g"], page) if rr["delta"] >= s["delta_star"] else outs["m1"]
    outs["closediv"], _ = ds.restore(rgb, ph["align"]["page_corners_photo_px"], "closediv", w=w)
    return rgb, masks, outs, dict(b21=b21, b1=b1, rr=rr, w=w)


def pick_example():
    """Held-out, non-dev photo with the hardest shadow edge among those Mod 2 was applied to."""
    labels = {r["photo"]: r for r in ex.read_csv(RES / "photo_labels.csv")}
    rows = [r for r in ex.read_csv(RES / "image_metrics.csv") if r["cond"] == "m12"]
    cands = [r for r in rows if int(r["sheet"]) not in ex.DEV_SHEETS and str(r["gated"]) == "True"
             and np.isfinite(r["H"])]
    cands.sort(key=lambda r: -labels[r["photo"]]["edge_sharpness"])
    return cands[0]["photo"] if cands else "sheet09_distorted3"


def s6_example(name=None):
    name = name or pick_example()
    ph = photo(name)
    rgb, masks, outs, st = float_outputs(ph, sel()[ex.fold_of(ph["sheet_id"])])
    sd4 = ev.signed_distance(masks["E4"])
    fig = plt.figure(figsize=(10, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.22, wspace=0.05)
    gs2 = gs[1, :].subgridspec(1, 5, width_ratios=[1, 1, 0.07, 0.42, 1.9], wspace=0.06)
    icc = Image.open(ph["path"]).info.get("icc_profile")

    def show(ax, arr, title):
        im = Image.fromarray(np.clip(np.rint(arr[::4, ::4]), 0, 255).astype(np.uint8))
        if icc:
            im.info["icc_profile"] = icc
        ax.imshow(to_srgb(im))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    show(fig.add_subplot(gs[0, 0]), rgb, f"input ({name.replace('_distorted', ' #')}, held out)")
    show(fig.add_subplot(gs[0, 1]), st["b21"]["paper"], "paper map ℓ (Bako-21)")
    show(fig.add_subplot(gs[0, 2]), outs["bako21"], "Bako-21 output")
    show(fig.add_subplot(gs[0, 3]), outs["m12"], f"+Mod 1+2 output (b = {st['b1']['b']})")
    p4 = masks["p4"]
    Hs = {}
    for j, c in enumerate(("bako21", "m12")):
        a = fig.add_subplot(gs2[0, j])
        Y4 = ds.down2(ds.down2(ds.luma(outs[c])))
        FL = ev.boundary_profile(Y4, p4, sd4)[3]
        Hs[c] = ev.halo_metric(Y4, p4, sd4)["H"]
        cm = plt.get_cmap("RdBu_r").copy()
        cm.set_bad("#dddddd")
        im = a.imshow(np.where(p4, Y4 / FL - 1, np.nan), cmap=cm, vmin=-0.1, vmax=0.1)
        a.contour(masks["E4"], levels=[0.65], colors="k", linewidths=0.6)
        a.set_title(f"residual: {LAB[c]}", fontsize=9.5)
        a.axis("off")
    cb = fig.colorbar(im, cax=fig.add_subplot(gs2[0, 2]))
    cb.set_ticks([-0.1, -0.05, 0, 0.05, 0.1], labels=["−10%", "−5%", "0", "+5%", "+10%"])
    cb.ax.tick_params(labelsize=8)
    a = fig.add_subplot(gs2[0, 4])
    for c in ("raw", "closediv", "bako21", "m1", "m12"):
        Y4 = ds.down2(ds.down2(ds.luma(outs[c])))
        bins, prof, _, FL, _, _, _ = ev.boundary_profile(Y4, p4, sd4, lo=-200, hi=200, step=10)
        a.plot(bins + 5, prof / FL, color=COL[c], lw=2 if c in ("bako21", "m12") else 1.3, label=LAB[c])
    a.axvline(0, color="k", lw=0.6, ls=":")
    a.set_ylim(0.6, 1.06)
    a.set_xlabel("distance from shadow edge (px; − = shadow)")
    a.set_ylabel("paper level / lit level")
    a.yaxis.tick_right()
    a.yaxis.set_label_position("right")
    a.spines[["left"]].set_visible(False)
    a.spines[["right"]].set_visible(True)
    a.legend(fontsize=7.5, ncol=2, loc="lower right")
    a.set_title(f"profile across the edge (H: Bako-21 {Hs['bako21']:.1%}, +Mod 1+2 {Hs['m12']:.1%})",
                fontsize=9.5)
    fig.text(0.5, 0.02, f"residual = output paper level / lit level − 1 (ink and desk grey); black line: shadow edge. "
             f"w = {st['w']:.1f} px", ha="center", fontsize=8.5)
    save(fig, "s6_example")


def sheet_ci(vals):
    """Mean and 95% BCa half-widths over sheets."""
    from scipy import stats
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) < 3 or np.allclose(v, v[0]):
        return np.nanmean(v), 0.0, 0.0
    bs = stats.bootstrap((v,), np.mean, method="BCa", n_resamples=5000, random_state=0)
    return v.mean(), v.mean() - bs.confidence_interval.low, bs.confidence_interval.high - v.mean()


def s7_results():
    img = ex.read_csv(RES / "image_metrics.csv")
    lines = ex.baseline_raw_lines() + ex.read_csv(RES / "ocr_lines.csv")
    pages = ex.read_csv(RES / "ocr_pages_e2e.csv")
    conds = drop_bakob(["raw", "global", "closediv", "bako21", "bakob", "m1", "m12"])
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1.25], wspace=0.35))

    a = axs[0]
    for i, c in enumerate(conds):
        for key, off, hatch in (("otsu_F", -0.2, None), ("sauvstar_F", 0.2, "///")):
            m, lo, hi = sheet_ci(per_sheet_mean(img, c, key))
            a.bar(i + off, m, 0.38, color=COL[c], hatch=hatch, edgecolor="white" if hatch is None else "#333333",
                  lw=0.5, yerr=[[lo], [hi]], capsize=2, error_kw=dict(lw=0.8))
    raw_sauv = np.nanmean(per_sheet_mean(img, "raw", "sauvstar_F"))
    a.axhline(raw_sauv, color="k", ls="--", lw=1)
    a.text(0.75, raw_sauv - 0.035, "raw + Sauvola*", ha="left", fontsize=8.5)
    a.set_xticks(np.arange(len(conds)), [LAB[c] for c in conds], rotation=40, ha="right", fontsize=9)
    a.set_ylim(0.2, 1.0)
    a.set_ylabel("stroke F (vs scan ink, r = 3 px)")
    a.set_title("(a) binarisation: solid Otsu, hatched Sauvola*", fontsize=10)

    a = axs[1]
    hc = drop_bakob(["bako21", "bakob", "m1", "m12", "closediv"])
    xs = [i + (0.6 if c == "closediv" else 0) for i, c in enumerate(hc)]
    for x, c in zip(xs, hc):
        m, lo, hi = sheet_ci(per_sheet_mean(img, c, "H"))
        a.bar(x, 100 * m, 0.7, color=COL[c], yerr=[[100 * lo], [100 * hi]], capsize=2,
              hatch="///" if c == "closediv" else None, edgecolor="#333333" if c == "closediv" else None)
    a.axvline(xs[-1] - 0.8, color="#999999", lw=0.6, ls=":")
    a.text(xs[-1], a.get_ylim()[1] * 0.97, "control\n(other\nestimator)", ha="center", va="top", fontsize=7.5)
    a.set_xticks(xs, [LAB[c] for c in hc], rotation=40, ha="right", fontsize=9)
    a.set_ylabel("boundary-zone deviation H (%)")
    a.set_title("(b) error near the shadow edge (↓)", fontsize=10)

    a = axs[2]
    oc = drop_bakob(["raw", "closediv", "bako21", "bakob", "m1", "m12"])
    for i, c in enumerate(oc):
        for src, off, hatch in ((lines, -0.2, None), (pages, 0.2, "///")):
            rows = [r for r in src if r["cond"] == c]
            if not rows:
                continue
            m, lo, hi = sheet_ci(ex.per_sheet(rows, ex.pooled))
            a.bar(i + off, 100 * m, 0.38, color=COL[c], hatch=hatch,
                  edgecolor="white" if hatch is None else "#333333", lw=0.5,
                  yerr=[[100 * lo], [100 * hi]], capsize=2, error_kw=dict(lw=0.8))
    scan = ex.pooled([r for r in lines if r["cond"] == "scan"])
    a.axhline(100 * scan, color="k", ls="--", lw=1)
    a.text(len(oc) - 0.5, 100 * scan + 0.1, "scan", ha="right", fontsize=8.5)
    a.set_xticks(range(len(oc)), [LAB[c] for c in oc], rotation=40, ha="right", fontsize=9)
    a.set_ylabel("TrOCR CER (%)")
    a.set_title("(c) OCR: solid oracle boxes, hatched end-to-end", fontsize=10)
    fig.text(0.5, -0.06, "10 sheets × 3 shadow photos, all outputs held-out (5-fold sheet CV); "
             "error bars: 95% BCa over sheets", ha="center", fontsize=9)
    save(fig, "s7_results")


def s7_table():
    sm = summary()
    rows = drop_bakob(["raw", "global", "closediv", "bako21", "bakob", "m1", "m12"])
    cols = [("otsu_F", "F Otsu", "{:.3f}"), ("sauvstar_F", "F Sauv.*", "{:.3f}"), ("H", "H %", "{:.1%}"),
            ("rho_Y", "ρ shad/lit", "{:.2f}"), ("NAF", "noise ×", "{:.1f}"), ("oracle_CER", "CER oracle", "{:.2%}"),
            ("e2e_CER", "CER E2E", "{:.2%}"), ("e2e_WER", "WER E2E", "{:.1%}")]
    cell = [[(f.format(sm[r][k]) if isinstance(sm[r].get(k), float) and np.isfinite(sm[r][k]) else "—")
             for k, _, f in cols] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.axis("off")
    t = ax.table(cellText=cell, rowLabels=[LAB[r] for r in rows], colLabels=[c[1] for c in cols], loc="center",
                 cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    t.scale(1, 1.35)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#bbbbbb")
        if i == 0:
            c.set_facecolor("#e8eef7")
        if j == -1 and i > 0 and rows[i - 1] in ("m1", "m12"):
            c.set_facecolor(YELLOW)
    save(fig, "s7_table")
    md = ["| condition | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    md += [f"| {LAB[r]} | " + " | ".join(row) + " |" for r, row in zip(rows, cell)]
    (RES / "s7_table.md").write_text("\n".join(md) + "\n")


def edge_in_box(photo_name, line):
    """True if the E = 0.65 shadow contour crosses the line's oracle box."""
    ph = photo(photo_name)
    E4 = ev.photo_masks(ph)["E4"]
    l, t, r, b = json.loads(ph["path"].with_suffix(".boxes.json").read_text())[line - 1]
    H4, W4 = E4.shape
    sub = E4[int(t * H4):int(b * H4) + 1, int(l * W4):int(r * W4) + 1]
    return bool((sub >= 0.65).any() and (sub < 0.65).any())


def s7_line_crops():
    """A line crossed by a shadow edge: raw / Bako-21 / Mod 1+2, continuous tone and Otsu."""
    lines = ex.baseline_raw_lines() + ex.read_csv(RES / "ocr_lines.csv")
    labels = {(r["photo"], int(r["line"])): r["category"] for r in ex.read_csv(RES / "line_labels.csv")}
    by = {}
    for r in lines:
        by.setdefault((r["photo"], int(r["line"])), {})[r["cond"]] = r
    # the held-out crossing line with the largest raw -> Mod 1+2 gain, then the fewest Mod 1+2 errors
    best = None
    for key, d in by.items():
        if labels.get(key) != "partial" or int(key[0][5:7]) in ex.DEV_SHEETS or not {"raw", "bako21", "m12"} <= d.keys():
            continue
        if not edge_in_box(*key):
            continue
        score = (float(d["raw"]["char_edits"]) - float(d["m12"]["char_edits"]), -float(d["m12"]["char_edits"]))
        if best is None or score > best[0]:
            best = (score, key)
    if best is None:
        print("s7_line_crops: no held-out line with a shadow edge inside its box")
        return
    key = best[1]
    ph = photo(key[0])
    l, t, r, b = json.loads(ph["path"].with_suffix(".boxes.json").read_text())[key[1] - 1]
    fig, axs = plt.subplots(3, 2, figsize=(12, 3.6), gridspec_kw=dict(hspace=0.55, wspace=0.03))
    for i, c in enumerate(("raw", "bako21", "m12")):
        path = ph["path"] if c == "raw" else OUT / "restored" / c / f"{ph['name']}.png"
        im = to_srgb(Image.open(path))
        W, H = im.size
        crop = im.crop((round(l * W), round(t * H), round(r * W), round(b * H)))
        Y8 = ev.to_uint8(ds.luma(np.asarray(Image.open(path).convert("RGB"), np.float32)))
        ink, thr = ev.otsu_ink(Y8, ds.page_mask(Y8.shape, ph["align"]["page_corners_photo_px"]))
        d = by[key][c]
        cer = float(d["char_edits"]) / max(float(d["ref_chars"]), 1)
        axs[i, 0].imshow(crop)
        axs[i, 0].set_title(f"{LAB[c]}:  “{d['pred']}”  (CER {cer:.0%})", fontsize=9.5, loc="left")
        axs[i, 1].imshow(~ink[round(t * H):round(b * H), round(l * W):round(r * W)], cmap="gray", vmin=0, vmax=1)
        axs[i, 1].set_title(f"global Otsu (t = {thr})", fontsize=9.5, loc="left")
        for a in axs[i]:
            a.axis("off")
    partial = [d for k, d in by.items() if labels.get(k) == "partial" and {"raw", "m12"} <= d.keys()]
    same = sum(d["raw"]["pred"] == d["m12"]["pred"] for d in partial)
    fig.suptitle(f"reference: “{by[key]['raw']['ref']}”  ({key[0].replace('_distorted', ' #')}, line {key[1]}; "
                 f"a shadow edge crosses the box)\nselected as the held-out line with the largest raw → Mod 1+2 "
                 f"improvement; on {same}/{len(partial)} partly shadowed lines the prediction does not change",
                 fontsize=9.5, y=1.06)
    save(fig, "s7_line_crops")


def s7_tuning():
    from matplotlib.ticker import NullFormatter
    sw = ex.read_csv(RES / "sweep.csv")
    s = sel()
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
        for v in {v["k_star"] for v in s.values()}:
            a.axvline(v, color=COL["m1"], ls=":", lw=1)
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"])
        a.set_xlim(0.6, 5)
        a.set_xlabel("block size / stroke width  (b / w)")
        a.set_ylabel(ylab)
    axs[1].legend(fontsize=8, loc="upper left")
    ks = sorted({v["k_star"] for v in s.values()})
    fig.suptitle(f"Tuning the block size relative to stroke width (w̄ = {wbar:.1f} px, mean ± SE over 30 photos)\n"
                 f"shaded: b/w a fixed b = 21 would span at capture scales 0.5–2×;  dotted: CV-selected "
                 f"k* = {', '.join(f'{k:g}' for k in ks)} (all 5 folds)", fontsize=9.5, y=1.04)
    save(fig, "s7_tuning")


def profiles(rows):
    return np.array([[np.nan if v is None else v for v in json.loads(r["profile"])] for r in rows], float)


def r_profiles():
    img = ex.read_csv(RES / "image_metrics.csv")
    tertile = {r["photo"]: r["edge_tertile"] for r in ex.read_csv(RES / "photo_labels.csv")}
    bins = np.arange(-100, 100, 10) + 5
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, sub, title in ((axs[0], None, "all photos"), (axs[1], "hard", "hard-edge tertile")):
        for c in ("closediv", "bako21", "m1", "m12"):
            P = profiles([r for r in img if r["cond"] == c and (sub is None or tertile[r["photo"]] == sub)])
            a.plot(bins, np.nanmean(P, 0), color=COL[c], lw=2 if c in ("bako21", "m12") else 1.3, label=LAB[c])
        a.axvline(0, color="k", lw=0.6, ls=":")
        a.axhline(1, color="k", lw=0.5)
        a.set_title(title, fontsize=10)
        a.set_xlabel("distance from shadow edge (px; − = shadow)")
    axs[0].set_ylabel("output paper level / lit far field (mean)")
    raw = profiles([r for r in img if r["cond"] == "raw"])
    fig.suptitle(f"Restored paper level across the shadow edge (raw photo, not shown: {np.nanmean(raw[:, 0]):.2f} "
                 f"at −100 px)", fontsize=10)
    axs[0].legend(fontsize=8)
    save(fig, "r_profiles")


def r_synth():
    syn = ex.read_csv(RES / "synth.csv")
    sps = sorted({int(r["sigma_p"]) for r in syn})
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(wspace=0.32))
    for c in ("raw", "closediv", "bako21", "m1", "m12"):
        for a, key in ((axs[0], "psnr"), (axs[1], "ssim")):
            a.plot(sps, [np.mean([r[key] for r in syn if r["cond"] == c and int(r["sigma_p"]) == sp]) for sp in sps],
                   "-o", color=COL[c], label=LAB[c], ms=4)
    for a, t in ((axs[0], "PSNR (dB) vs clean"), (axs[1], "SSIM vs clean")):
        a.set_xscale("log")
        a.set_xticks(sps, [str(s) for s in sps])
        a.set_xlabel("penumbra width σ_p (px)")
        a.set_title(t, fontsize=10)
    axs[0].legend(fontsize=8)
    a = axs[2]
    bins = np.arange(-100, 100, 10) + 5
    for c in ("bako21", "m1", "m12"):
        P = profiles([r for r in syn if r["cond"] == c and int(r["sigma_p"]) == 2])
        a.plot(bins, np.nanmedian(P, 0), color=COL[c], label=LAB[c], lw=2)
    a.axvline(0, color="k", ls=":", lw=0.6)
    a.set_title("hard synthetic edge (σ_p = 2)", fontsize=10)
    a.set_xlabel("distance from shadow edge (px; − = shadow)")
    a.set_ylabel("output paper level / lit far field")
    a.legend(fontsize=8, loc="lower left")
    save(fig, "r_synth")


def r_exposure():
    sm = summary()
    conds = ["scan", "raw", "closediv", "bako21", "m1", "m12"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(wspace=0.35))
    cats = ("lit", "partial", "shadowed")
    for i, c in enumerate(conds[1:]):
        axs[0].bar(np.arange(3) + (i - 2) * 0.16, [100 * sm[c].get(f"oracle_CER_{k}", np.nan) for k in cats], 0.16,
                   color=COL[c], label=LAB[c])
    n = {k: 0 for k in cats}
    for r in ex.read_csv(RES / "line_labels.csv"):
        n[r["category"]] = n.get(r["category"], 0) + 1
    axs[0].set_xticks(range(3), [f"{k}\n(n={n[k]})" for k in cats])
    axs[0].set_ylabel("oracle-box CER (%)")
    axs[0].legend(fontsize=7.5)
    axs[0].set_title("CER by line exposure", fontsize=10)
    tertiles = ("soft", "medium", "hard")
    for i, c in enumerate(conds[1:]):
        axs[1].bar(np.arange(3) + (i - 2) * 0.16, [100 * sm[c].get(f"e2e_CER_{k}", np.nan) for k in tertiles], 0.16,
                   color=COL[c])
    axs[1].set_xticks(range(3), tertiles)
    axs[1].set_ylabel("end-to-end CER (%)")
    axs[1].set_title("E2E CER by shadow-edge sharpness", fontsize=10)
    for i, c in enumerate(conds):
        if c in sm and isinstance(sm[c].get("e2e_line_recall"), float):
            axs[2].bar(i - 0.2, sm[c]["e2e_line_recall"], 0.38, color=COL[c])
            axs[2].bar(i + 0.2, sm[c]["otsu_seg_line_recall"], 0.38, color=COL[c], hatch="///", edgecolor="#333")
    axs[2].set_xticks(range(len(conds)), [LAB[c] for c in conds], rotation=40, ha="right", fontsize=9)
    axs[2].set_ylabel("line recall")
    axs[2].set_title("segmenter: Sauvola* (solid) vs Otsu (hatched)", fontsize=10)
    save(fig, "r_exposure")


def r_failures():
    img = ex.read_csv(RES / "image_metrics.csv")
    raw = {r["photo"]: r for r in img if r["cond"] == "raw"}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(wspace=0.35))
    for c in ("bako21", "m12", "closediv"):
        rows = [r for r in img if r["cond"] == c]
        x = [raw[r["photo"]]["rho_Y"] for r in rows]
        axs[0].scatter(x, [r["rho_Y"] for r in rows], color=COL[c], label=LAB[c], s=18)
        axs[1].scatter(x, [r["tint"] for r in rows], color=COL[c], s=18)
        axs[2].scatter([1 / v for v in x], [r["NAF"] for r in rows], color=COL[c], s=18)
    axs[0].axhline(1, color="k", lw=0.6, ls=":")
    axs[0].set_xlabel("shadow depth: raw ρ (shadow / lit paper)")
    axs[0].set_ylabel("output ρ (1 = fully corrected)")
    axs[0].set_title("deep-shadow under-correction", fontsize=10)
    axs[0].legend(fontsize=8)
    axs[1].axhline(1, color="k", lw=0.6, ls=":")
    axs[1].set_xlabel("raw ρ")
    axs[1].set_ylabel("tint ρ_B / ρ_R in output")
    axs[1].set_title("residual colour cast in shadow", fontsize=10)
    xx = np.linspace(1, max(1 / r["rho_Y"] for r in raw.values()) * 1.05, 20)
    axs[2].plot(xx, xx, color="k", lw=0.6, ls=":", label="NAF = gain")
    axs[2].set_xlabel("gain in shadow (1 / raw ρ)")
    axs[2].set_ylabel("noise amplification (shadow / lit)")
    axs[2].set_title("dividing amplifies noise", fontsize=10)
    axs[2].legend(fontsize=8)
    save(fig, "r_failures")


def r_width():
    labels = ex.read_csv(RES / "photo_labels.csv")
    fig, a = plt.subplots(figsize=(4.6, 3.8))
    g = np.array([r["w_gt"] for r in labels])
    w = np.array([r["w"] for r in labels])
    a.scatter(g, w, s=22, color=COL["m1"])
    k = np.median(w / g)
    xx = np.linspace(g.min() * 0.95, g.max() * 1.05, 10)
    a.plot(xx, k * xx, "k:", lw=1, label=f"w = {k:.2f} × GT")
    a.set_xlabel("GT width: scan stroke × H scale (px)")
    a.set_ylabel("measured w on photo (px)")
    a.set_title(f"stroke width: r = {np.corrcoef(g, w)[0, 1]:.2f}, ratio CV = {np.std(w / g) / np.mean(w / g):.1%}",
                fontsize=10)
    a.legend(fontsize=8)
    save(fig, "r_width")


FIGS = dict(s6_pipeline=s6_pipeline, s6_example=s6_example, s7_results=s7_results, s7_table=s7_table,
            s7_line_crops=s7_line_crops, s7_tuning=s7_tuning, r_profiles=r_profiles, r_synth=r_synth,
            r_exposure=r_exposure, r_failures=r_failures, r_width=r_width)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figs", nargs="*", choices=list(FIGS) + [[]], default=[])
    args = ap.parse_args()
    for name in args.figs or FIGS:
        try:
            FIGS[name]()
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")


if __name__ == "__main__":
    main()
