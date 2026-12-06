"""Single-panel images for Google Slides -> shadow/figures/slides/. Run after figures.py:

    uv run --group shadow shadow/classic/slide_crops.py

- s6_*: the slide-6 example rendered from the method at higher resolution (input, paper map and output
  for Bako-21 and Mod 1+2), plus *_zoom close-ups where Mod 2 changed the output most.
- mod2cmp_*: after `experiments.py kgrid`, the photo where Mod 2 changes the paper map most at its
  held-out k, without and with Mod 2, plus close-ups and a preview sheet.
- synthline_*: after `experiments.py synthocr`, the synthetic line where Mod 1+2 reads better than
  Bako-21 by the most characters, cropped as TrOCR saw it, plus a preview with the readings.
- s7_*: pixel crops of figures.py's PNGs. The boxes only fit those exact sizes, so the script stops
  if a source figure changes size.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SHADOW = Path(__file__).resolve().parents[1]
FIG = SHADOW / "figures"
OUT = FIG / "slides"
STEP = 3  # s6 panels: full-resolution photo reduced 3x

# source figure -> (expected size, {panel: (left, top, right, bottom)})
CROPS = {
    "s7_line_crops.png": ((1885, 724), {
        "s7_line_raw": (155, 148, 848, 290),
        "s7_line_raw_otsu": (1100, 148, 1792, 290),
        "s7_line_bako21": (155, 358, 848, 498),
        "s7_line_bako21_otsu": (1100, 358, 1792, 498),
        "s7_line_mod12": (155, 568, 848, 708),
        "s7_line_mod12_otsu": (1100, 568, 1792, 708),
    }),
    "s7_results.png": ((2078, 873), {
        "s7_results_a_binarisation": (0, 0, 725, 826),
        "s7_results_b_edge_error": (725, 0, 1330, 826),
        "s7_results_c_ocr": (1336, 0, 2078, 826),
    }),
    "s7_tuning.png": ((1741, 857), {
        "s7_tuning_F": (0, 120, 870, 857),
        "s7_tuning_H": (900, 120, 1741, 857),
    }),
}


def crop_figures():
    for src, (size, boxes) in CROPS.items():
        im = Image.open(FIG / src).convert("RGB")
        if im.size != size:
            raise SystemExit(f"{src} is {im.size}, crop boxes were set for {size}; update CROPS")
        for name, box in boxes.items():
            im.crop(box).save(OUT / f"{name}.png", optimize=True)
            print(f"figures/slides/{name}.png", (box[2] - box[0], box[3] - box[1]))


def save_panels(panels, icc, to_srgb):
    full, small = {}, {}
    for key, arr in panels.items():
        im = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8))
        if icc:
            im.info["icc_profile"] = icc
        full[key] = to_srgb(im)
        small[key] = full[key].reduce(STEP)
        small[key].save(OUT / f"{key}.png", optimize=True)
        print(f"figures/slides/{key}.png", small[key].size)
    return full, small


def zoom_box(a, b, bw=280, bh=220, margin=60):
    """Full-resolution box around the largest a/b difference in the page interior (a, b reduced)."""
    from scipy.ndimage import uniform_filter
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)).mean(2)
    d[:margin], d[-margin:], d[:, :margin], d[:, -margin:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(uniform_filter(d, 80)), d.shape)
    x0 = int(np.clip(x - bw // 2, 0, d.shape[1] - bw))
    y0 = int(np.clip(y - bh // 2, 0, d.shape[0] - bh))
    return tuple(STEP * v for v in (x0, y0, x0 + bw, y0 + bh))


def render_example():
    import figures as F

    name = F.pick_example()
    ph = F.photo(name)
    s = F.sel()[F.ex.fold_of(ph["sheet_id"])]
    rgb, _, outs, st = F.float_outputs(ph, s)
    mod2 = st["rr"]["delta"] >= s["delta_star"]
    panels = {
        "s6_input": rgb,
        "s6_paper_map": st["b21"]["paper"],
        "s6_bako21": outs["bako21"],
        "s6_paper_map_mod12": st["rr"]["paper"] if mod2 else st["b1"]["paper"],
        "s6_mod12": outs["m12"],
    }
    full, small = save_panels(panels, Image.open(ph["path"]).info.get("icc_profile"), F.to_srgb)
    box = zoom_box(small["s6_bako21"], small["s6_mod12"])
    for key in ("s6_input", "s6_bako21", "s6_mod12"):
        full[key].crop(box).save(OUT / f"{key}_zoom.png", optimize=True)
        print(f"figures/slides/{key}_zoom.png", (box[2] - box[0], box[3] - box[1]))
    print(f"example: {name}, w = {st['w']:.1f} px, Mod-1 block b = {st['b1']['b']}, "
          f"Mod 2 applied: {mod2} (delta {st['rr']['delta']:.2f}, threshold {s['delta_star']})")


def render_mod2_compare():
    import figures as F
    ds, ev, ex, plt = F.ds, F.ev, F.ex, F.plt
    if not (F.RES / "kgrid_selected.json").exists():
        print("no k-sweep results (experiments.py kgrid); skipping the Mod 2 comparison")
        return
    choice = json.loads((F.RES / "kgrid_selected.json").read_text())["choice"]
    cands = []
    for r in ex.read_csv(F.RES / "kgrid_images.csv"):
        k = choice[f"{int(r['fold'])}_m12"]["k"]
        if str(k) in str(r["ks"]).split() and str(r["gated"]) == "True":
            cands.append((float(r["map_diff_p99"]), r, k))
    _, r, k = max(cands, key=lambda c: c[0])
    ph, b = F.photo(r["photo"]), int(r["b"])
    rgb, _ = ds.load_rgb(ph["path"])
    page = ev.photo_masks(ph, rgb)["omega"]
    w, _ = ds.stroke_width(rgb, page)
    base = ds.bako(rgb, page, b)
    rr = ds.region_refine(rgb, page, base, w, matte=True)
    panels = {
        "mod2cmp_input": rgb,
        "mod2cmp_without_map": base["paper"],
        "mod2cmp_without_out": ds.apply_gain(rgb, base["paper"], base["g"], page),
        "mod2cmp_with_map": rr["paper"],
        "mod2cmp_with_out": ds.apply_gain(rgb, rr["paper"], base["g"], page),
    }
    full, small = save_panels(panels, Image.open(ph["path"]).info.get("icc_profile"), F.to_srgb)
    box = zoom_box(small["mod2cmp_without_out"], small["mod2cmp_with_out"])
    zooms = {}
    for key in panels:
        zooms[key] = full[key].crop(box)
        zooms[key].save(OUT / f"{key}_zoom.png", optimize=True)

    # preview: rows without / with Mod 2; columns photo, paper map, output, close-ups
    fig, axs = plt.subplots(2, 5, figsize=(15, 6.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25, 1.25]))
    for i, (tag, lab) in enumerate((("without", f"without Mod 2 (Mod 1, b = {b})"),
                                    ("with", f"with Mod 1+2 (b = {b})"))):
        for j, (img, title) in enumerate(((small["mod2cmp_input"], "photo"),
                                          (small[f"mod2cmp_{tag}_map"], "paper colour ℓ"),
                                          (small[f"mod2cmp_{tag}_out"], "photo ÷ ℓ"),
                                          (zooms[f"mod2cmp_{tag}_map"], "ℓ, close-up"),
                                          (zooms[f"mod2cmp_{tag}_out"], "output, close-up"))):
            axs[i, j].imshow(img)
            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
            axs[i, j].set_title(title if i == 0 else "", fontsize=11)
        axs[i, 0].set_ylabel(lab, fontsize=11)
    x0, y0, x1, y1 = (v / STEP for v in box)
    for a in (axs[0, 2], axs[1, 2]):
        a.add_patch(F.matplotlib.patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#d62728", lw=1.2))
    fig.suptitle(f"{ph['name'].replace('_distorted', ' #')} (held out), k = {k}, w = {w:.1f} px; Mod 2 changes ℓ by up to "
                 f"{float(r['map_diff_p99']):.1f} grey levels (99th pct, page interior)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "mod2cmp_preview.png", dpi=110)
    plt.close(fig)
    print(f"mod2 comparison: {ph['name']}, k = {k}, b = {b}, w = {w:.1f}, delta = {float(r['delta']):.2f}, "
          f"map diff mean {float(r['map_diff_mean']):.2f} / p99 {float(r['map_diff_p99']):.2f} grey levels")


def render_synth_line():
    import figures as F
    diff_csv = SHADOW / "results" / "synthocr_diff_lines.csv"
    if not diff_csv.exists():
        print("no synthetic OCR results (experiments.py synthocr); skipping the synthetic line")
        return
    best = [r for r in csv.DictReader(open(diff_csv)) if int(r["gain"]) > 0]
    if not best:
        print("no synthetic line where Mod 1+2 reads better than Bako-21; skipping")
        return
    r = best[0]
    sys.path.insert(0, str(SHADOW.parent))
    from main import normalize
    sheet, ln, name = int(r["photo"][5:7]), int(r["line"]), r["photo"]
    left, top, right, bottom = json.loads((SHADOW / "inputs" / f"sheet{sheet:02d}" / "perfect.boxes.json")
                                          .read_text())[ln - 1]
    rest = SHADOW / "outputs" / "synthocr" / "restored"
    m12 = rest / "m12" / f"{name}.png"
    srcs = {"input": (rest / "raw" / f"{name}.png", r["raw"], int(r["raw_edits"])),
            "bako21": (rest / "bako21" / f"{name}.png", r["bako21"], int(r["bako21_edits"])),
            "mod12": (m12 if m12.exists() else rest / "m1" / f"{name}.png", r["m12"], int(r["m12_edits"])),
            "clean": (rest / "clean" / f"sheet{sheet:02d}.png", None, None)}
    n = len(normalize(r["ref"]))
    crops = {}
    for key, (path, _, _) in srcs.items():
        im = Image.open(path).convert("RGB")
        W, H = im.size
        crops[key] = im.crop((round(left * W), round(top * H), round(right * W), round(bottom * H)))
        crops[key].save(OUT / f"synthline_{key}.png", optimize=True)
        print(f"figures/slides/synthline_{key}.png", crops[key].size)
    labels = {"input": f"synthetic shadow (σ_p = {int(float(r['sigma_p']))} px)", "bako21": "Bako-21",
              "mod12": "+ Mod 1 + Mod 2", "clean": "clean page (no shadow)"}
    plt = F.plt
    fig, axs = plt.subplots(4, 1, figsize=(10, 6.4))
    for a, key in zip(axs, ("input", "bako21", "mod12", "clean")):
        a.imshow(crops[key])
        a.set_xticks([])
        a.set_yticks([])
        _, pred, e = srcs[key]
        a.set_title(labels[key] if pred is None else f"{labels[key]}  ·  TrOCR: “{pred}”  (CER {e / n:.0%})",
                    fontsize=11, loc="left")
    fig.suptitle(f"reference: “{r['ref']}”  ({name.replace('_sp', ', σ_p ')} px, line {ln})", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "synthline_preview.png", dpi=110)
    plt.close(fig)
    print(f"synthetic line: {name} line {ln} ({r['category']}): {r['ref']!r} | raw {r['raw']!r} | "
          f"bako21 {r['bako21']!r} ({r['bako21_edits']}) | m12 {r['m12']!r} ({r['m12_edits']})")


def main():
    OUT.mkdir(exist_ok=True)
    crop_figures()
    render_example()
    render_mod2_compare()
    render_synth_line()


if __name__ == "__main__":
    main()
