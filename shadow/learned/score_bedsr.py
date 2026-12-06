"""Score BEDSR-Net outputs with the classical branch's metrics, side by side with the classical conditions.

    image   stroke F vs the warped scan ink (Otsu and the fold's Sauvola*), H / rho / NAF
    oracle  reference line boxes -> TrOCR -> CER / WER per line
    e2e     the fold's Sauvola* line segmenter -> TrOCR -> page CER

Reads the unpacked cluster results from shadow/outputs/bedsr/<run>/restored/<cond>/ and the classical
results from shadow/results/ (read only). Writes shadow/learned/results/<run>/ and OCR crops under
shadow/outputs/bedsr/<run>/ocr/.

    uv run --group shadow shadow/learned/score_bedsr.py --run ft1 --conds bedsr_ft1_2048x1536 ...
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
SHADOW = HERE.parent
sys.path.insert(0, str(SHADOW / "classic"))
import deshadow as ds  # noqa: E402
import eval_shadow as ev  # noqa: E402
import experiments as ex  # noqa: E402

BEDSR_CONDS = ["bedsr_1024x768", "bedsr_full"]
CLASSICAL = ["scan", "raw", "global", "closediv", "bako21", "bakob", "m1", "m12"]
IMG_KEYS = ("otsu_F", "otsu_P", "otsu_R", "sauvstar_F", "H", "H_lit", "H_shadow", "rho_Y", "rho_R",
            "rho_G", "rho_B", "tint", "NAF")


def _image_one(args):
    ph, sel, run_dir, conds = args
    rgb, _ = ds.load_rgb(ph["path"])
    masks = ev.photo_masks(ph, rgb)
    d_gt = ndi.distance_transform_edt(~masks["gt"])
    shadow = masks["E"] < 0.5
    sv = [tuple(sel["sauvola"])]
    pre = f"sauv{sv[0][0]}_{sv[0][1]}_"
    rows = []
    for c in conds:
        out, _ = ds.load_rgb(Path(run_dir) / "restored" / c / f"{ph['name']}.png")
        assert out.shape == rgb.shape, (c, ph["name"], out.shape, rgb.shape)
        r = dict(photo=ph["name"], sheet=ph["sheet_id"], fold=ex.fold_of(ph["sheet_id"]), cond=c)
        r.update(ex.image_eval(out, masks, d_gt, shadow, sv))
        r.update({f"sauvstar_{k[len(pre):]}": v for k, v in list(r.items()) if k.startswith(pre)})
        rows.append(r)
    return rows


def step_image(phs, sel, run_dir, conds, res_dir):
    t = time.time()
    items = [(ph, sel[ex.fold_of(ph["sheet_id"])], str(run_dir), conds) for ph in phs]
    rows = [r for rr in ex.pool(_image_one, items) for r in rr]
    ex.write_csv(res_dir / "image_metrics.csv", rows)
    print(f"image metrics: {len(rows)} rows in {time.time() - t:.0f} s", flush=True)


def step_ocr(phs, sel, run_dir, conds, res_dir):
    """Same jobs and scoring as experiments.py's ocr stage."""
    img = {(c, ph["name"]): str(run_dir / "restored" / c / f"{ph['name']}.png") for c in conds for ph in phs}
    jobs = [dict(kind="oracle", cond=c, photo=ph["name"], sheet=ph["sheet_id"], image=img[c, ph["name"]],
                 refs_from=str(ph["path"]), boxes=None, out=str(run_dir / "ocr" / "oracle" / c / ph["name"]))
            for c in conds for ph in phs]
    items = [(c, ph, tuple(sel[ex.fold_of(ph["sheet_id"])]["sauvola"]), img[c, ph["name"]])
             for c in conds for ph in phs]
    t = time.time()
    seg_rows = []
    for (c, ph, _, image), (row, boxes) in zip(items, ex.pool(ex.segment_job, items, threads=1)):
        seg_rows.append(row)
        jobs.append(dict(kind="e2e", cond=c, photo=ph["name"], sheet=ph["sheet_id"], image=image,
                         refs_from=str(ph["path"]), boxes=boxes, out=str(run_dir / "ocr" / "e2e" / c / ph["name"])))
    ex.write_csv(res_dir / "e2e_diag.csv", seg_rows)
    print(f"segmentation: {len(seg_rows)} pages in {time.time() - t:.0f} s; "
          f"all lines found on {sum(r['e2e_recall'] >= 1.0 for r in seg_rows)}/{len(seg_rows)}", flush=True)
    t = time.time()
    results = ex.run_ocr(jobs)
    print(f"OCR: {len(jobs)} jobs in {time.time() - t:.0f} s", flush=True)
    ex.write_csv(res_dir / "ocr_lines.csv", ex.oracle_rows([r for r in results if r["kind"] == "oracle"]))
    ex.write_csv(res_dir / "ocr_pages_e2e.csv",
                 [dict(track="e2e", cond=r["cond"], photo=r["photo"], sheet=r["sheet"], **ex.page_row(r["refs"], r["preds"]))
                  for r in results if r["kind"] == "e2e"])


def step_summary(res_dir, conds, compare_runs=(), vs=()):
    R, rd = ex.RESULTS, ex.read_csv
    lines = ex.baseline_raw_lines() + rd(R / "ocr_lines.csv") + rd(res_dir / "ocr_lines.csv")
    pages = rd(R / "ocr_pages_e2e.csv") + rd(res_dir / "ocr_pages_e2e.csv")
    diag = rd(R / "e2e_diag.csv") + rd(res_dir / "e2e_diag.csv")
    img = rd(R / "image_metrics.csv") + rd(res_dir / "image_metrics.csv")
    earlier = []
    for run in compare_runs:                     # earlier BEDSR runs, shown alongside
        d = HERE / "results" / run
        lines += rd(d / "ocr_lines.csv")
        pages += rd(d / "ocr_pages_e2e.csv")
        diag += rd(d / "e2e_diag.csv")
        img += rd(d / "image_metrics.csv")
        earlier += [c for c in dict.fromkeys(r["cond"] for r in rd(d / "ocr_pages_e2e.csv")) if c not in conds]
    labels = {(r["photo"], int(r["line"])): r["category"] for r in rd(R / "line_labels.csv")}
    tert = {r["photo"]: r["edge_tertile"] for r in rd(R / "photo_labels.csv")}

    summary = []
    for c in CLASSICAL + earlier + conds:
        row = dict(cond=c)
        rs = [r for r in img if r["cond"] == c]
        if rs:
            for k in IMG_KEYS:
                vals = [r[k] for r in rs if k in r and r[k] != ""]
                row[k] = float(np.nanmean(vals)) if vals else np.nan
        orc = [r for r in lines if r["cond"] == c]
        if orc:
            row.update(oracle_CER=ex.pooled(orc), oracle_WER=ex.pooled(orc, "word"), oracle_lines=len(orc))
            for cat in ("lit", "partial", "shadowed"):
                sub = [r for r in orc if labels.get((r["photo"], int(r["line"]))) == cat]
                row[f"oracle_CER_{cat}"] = ex.pooled(sub) if sub else np.nan
        pg = [r for r in pages if r["cond"] == c]
        if pg:
            row.update(e2e_CER=ex.pooled(pg), e2e_WER=ex.pooled(pg, "word"), e2e_pages=len(pg))
            for t in ("soft", "medium", "hard"):
                sub = [r for r in pg if tert.get(r["photo"]) == t]
                row[f"e2e_CER_{t}"] = ex.pooled(sub) if sub else np.nan
        dg = [r for r in diag if r["cond"] == c]
        if dg:
            row["e2e_line_recall"] = float(np.mean([r["e2e_recall"] for r in dg]))
        summary.append(row)
    ex.write_csv(res_dir / "condition_summary.csv", summary)

    def ocr_metric(c, track, unit="char"):
        src = lines if track == "oracle" else pages
        return ex.per_sheet([r for r in src if r["cond"] == c], lambda x: ex.pooled(x, unit))

    def img_metric(c, k):
        return ex.per_sheet([r for r in img if r["cond"] == c], lambda x: float(np.nanmean([r[k] for r in x])))

    def comp(a, z):
        return dict(ev.paired_stats(a - z), mean_a=float(np.nanmean(a)), mean_b=float(np.nanmean(z)))

    comps = {}
    for b in conds:
        for ref in ("raw", "bako21", "m12", *vs):
            for track in ("oracle", "e2e"):
                for unit in ("char", "word"):
                    name = f"{track} {'CER' if unit == 'char' else 'WER'}: {b} - {ref}"
                    comps[name] = comp(ocr_metric(b, track, unit), ocr_metric(ref, track, unit))
        for ref in ("bako21", "m12"):
            for k in ("otsu_F", "H", "rho_Y"):
                comps[f"image {k}: {b} - {ref}"] = comp(img_metric(b, k), img_metric(ref, k))
    (res_dir / "comparisons.json").write_text(json.dumps(comps, indent=2))

    print(f"\n{'cond':16s}{'oracle CER':>11s}{'WER':>7s}{'e2e CER':>9s}{'WER':>7s}{'recall':>8s}"
          f"{'otsu F':>8s}{'H %':>7s}{'rho_Y':>7s}")
    for r in summary:
        f = lambda k, s=100: (f"{r[k] * s:.2f}" if k in r and np.isfinite(r[k]) else "-")  # noqa: E731
        print(f"{r['cond']:16s}{f('oracle_CER'):>11s}{f('oracle_WER'):>7s}{f('e2e_CER'):>9s}{f('e2e_WER'):>7s}"
              f"{f('e2e_line_recall', 1):>8s}{f('otsu_F', 1):>8s}{f('H'):>7s}{f('rho_Y', 1):>7s}")
    print("\nper-sheet paired differences (n = 10 sheets; CER/WER in pp):")
    for k, v in comps.items():
        s = 100 if ("CER" in k or "WER" in k or " H:" in k) else 1
        print(f"  {k:42s} {v['mean'] * s:+7.3f}  95% CI [{v['lo'] * s:+.3f}, {v['hi'] * s:+.3f}]  p {v['p']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="v1")
    ap.add_argument("--conds", nargs="+", default=BEDSR_CONDS)
    ap.add_argument("--steps", nargs="+", default=["image", "ocr", "summary"], choices=["image", "ocr", "summary"])
    ap.add_argument("--redo", action="store_true", help="redo steps whose results already exist")
    ap.add_argument("--compare-runs", nargs="*", default=[], help="earlier runs to show alongside, e.g. v1")
    ap.add_argument("--vs", nargs="*", default=[], help="extra conditions to test against, e.g. bedsr_full")
    ap.add_argument("--results", type=Path, help="results folder (default: learned/results/<run>)")
    args = ap.parse_args()
    run_dir = SHADOW / "outputs" / "bedsr" / args.run
    res_dir = args.results or HERE / "results" / args.run
    res_dir.mkdir(parents=True, exist_ok=True)
    phs = ev.photos()
    sel = ex.selected()
    todo = [s for s, f in (("image", "image_metrics.csv"), ("ocr", "ocr_pages_e2e.csv"))
            if s in args.steps and (args.redo or not (res_dir / f).exists())]
    for c in args.conds if todo else []:
        n = len(list((run_dir / "restored" / c).glob("*.png")))
        if n != 30:
            sys.exit(f"{run_dir / 'restored' / c}: {n} images, expected 30")
    if "image" in todo:
        step_image(phs, sel, run_dir, args.conds, res_dir)
    if "ocr" in todo:
        step_ocr(phs, sel, run_dir, args.conds, res_dir)
    if "summary" in args.steps:
        step_summary(res_dir, args.conds, args.compare_runs, args.vs)


if __name__ == "__main__":
    main()
