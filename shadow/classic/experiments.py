"""Experiment driver for the classical shadow branch: every number in shadow/REPORT.md.

    uv run --group shadow shadow/classic/experiments.py STAGE
      labels    ground-truth warp cache, exposure maps, photo/line labels, stroke-width check
      sweep     every configuration on every photo -> results/sweep.csv
      seamgate  Mod-2 seam check on dev sheets 07/08
      select    5-fold sheet-level CV choices -> results/selected_params.json
      restore   held-out outputs per condition -> outputs/restored/, results/image_metrics.csv
      ocr       TrOCR with oracle boxes (no-harm check) and end to end
      synth     synthetic shadows with known truth: PSNR/SSIM
      stats     paired sheet-level tests -> results/stats.json, condition_summary.csv
      kgrid --step restore|ocr|select|e2e       follow-up: Mod-1 k chosen by OCR
      synthocr [--step restore|ocr|select]      follow-up: TrOCR on the synthetic shadows

Folds keep a sheet's three photos together: F1 {01,06} F2 {02,07} F3 {03,08} F4 {04,09} F5 {05,10}.
Each fold's parameters are chosen on the other 8 sheets, so every reported number is held out.
SHADOW_RESULTS / SHADOW_OUT redirect the results and outputs folders (e.g. to re-run and compare).
"""
import argparse
import csv
import functools
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deshadow as ds  # noqa: E402
import eval_shadow as ev  # noqa: E402

SHADOW = ds.SHADOW
REPO = SHADOW.parent
RESULTS = Path(os.environ.get("SHADOW_RESULTS", SHADOW / "results"))
OUT = Path(os.environ.get("SHADOW_OUT", SHADOW / "outputs"))
BASELINE = SHADOW / "outputs"      # `uv run main.py shadow` on the raw photos and scans (read only)
FOLDS = {1: (1, 6), 2: (2, 7), 3: (3, 8), 4: (4, 9), 5: (5, 10)}
DEV_SHEETS = (7, 8)
B_GRID = (11, 15, 21, 31, 41, 61)
K_GRID = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
DELTA_GRID = (0.3, 0.5, 0.7, float("inf"))      # inf = Mod 2 off
SAUVOLA_GRID = [(w, k) for w in (31, 51, 101, 151) for k in (0.1, 0.2, 0.3, 0.4, 0.5)]
CLOSE_GRID = (1.5, 3.0)                          # closing-division control: element = mult * w
CONDITIONS = ("raw", "global", "closediv", "bako21", "bakob", "m1", "m12", "m2hard")
WORKERS = int(os.environ.get("SHADOW_WORKERS", 5))


def fold_of(sheet_id):
    return next(f for f, s in FOLDS.items() if sheet_id in s)


def selected():
    return {int(k): v for k, v in json.loads((RESULTS / "selected_params.json").read_text()).items()}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def _init_worker(threads):
    import torch
    ds.TORCH_THREADS = threads
    torch.set_num_threads(threads)


def pool(fn, items, threads=2):
    with ProcessPoolExecutor(WORKERS, initializer=_init_worker, initargs=(threads,)) as ex:
        return list(ex.map(fn, items))


def all_conditions(rgb, corners, page, w, sel):
    """Float output of every condition for one image, plus the Bako bases, Mod-1 block and Mod-2 result."""
    outs = {"raw": rgb}
    outs["global"], _ = ds.restore(rgb, corners, "global", w=w)
    outs["closediv"], _ = ds.restore(rgb, corners, "closediv", w=w, close_mult=sel["close_mult"])
    b1 = ds.block_from_width(w, sel["k_star"])
    bases = {b: ds.bako(rgb, page, b) for b in {21, sel["b_star"], b1}}
    for c, b in (("bako21", 21), ("bakob", sel["b_star"]), ("m1", b1)):
        outs[c] = ds.apply_gain(rgb, bases[b]["paper"], bases[b]["g"], page)
    base = bases[b1]
    rr = ds.region_refine(rgb, page, base, w, matte=True)
    gated = ds.mod2_applies(rr["delta"], rr["shadow_frac"], sel["delta_star"])
    outs["m12"] = ds.apply_gain(rgb, rr["paper"], base["g"], page) if gated else outs["m1"]
    rh = ds.region_refine(rgb, page, base, w, matte=False, P=rr["P"])
    outs["m2hard"] = ds.apply_gain(rgb, rh["paper"], base["g"], page)
    return outs, bases, b1, rr, gated


def _labels_one(ph):
    rgb, _ = ds.load_rgb(ph["path"])
    masks = ev.photo_masks(ph, rgb)
    t = time.time()
    w, winfo = ds.stroke_width(rgb, masks["omega"])
    gw, gscan = ev.gt_width(ph)
    row = dict(photo=ph["name"], sheet=ph["sheet_id"], fold=fold_of(ph["sheet_id"]), H=rgb.shape[0], W=rgb.shape[1],
               w=w, w_time=time.time() - t, w_gt=gw, w_scan=gscan, w_A=winfo["A"], w_rel=winfo["rel"],
               **ev.photo_labels(masks))
    boxes = json.loads(ph["path"].with_suffix(".boxes.json").read_text())
    lines = [dict(photo=ph["name"], sheet=ph["sheet_id"], line=i + 1,
                  category=ev.line_category(masks["E"], masks["paper"], b, rgb.shape[:2]))
             for i, b in enumerate(boxes)]
    return row, lines


def cmd_labels(_):
    res = pool(_labels_one, ev.photos())
    rows = [r for r, _ in res]
    q = np.percentile([r["edge_sharpness"] for r in rows], [100 / 3, 200 / 3])
    for r in rows:
        r["edge_tertile"] = "soft" if r["edge_sharpness"] < q[0] else ("medium" if r["edge_sharpness"] < q[1] else "hard")
    write_csv(RESULTS / "photo_labels.csv", rows)
    write_csv(RESULTS / "line_labels.csv", [line for _, lines in res for line in lines])
    w = np.array([r["w"] for r in rows])
    g = np.array([r["w_gt"] for r in rows])
    ratio = w / g
    print(f"width: measured {w.mean():.1f}+-{w.std():.1f} px, GT {g.mean():.1f}+-{g.std():.1f}, "
          f"ratio {ratio.mean():.2f} (CV {ratio.std() / ratio.mean():.1%}), pearson r {np.corrcoef(w, g)[0, 1]:.2f}")


def image_eval(out, masks, d_gt, shadow, sauvola=None):
    """Stroke F (Otsu, and optional Sauvola configs) on the 8-bit output, shading metrics on the float output."""
    Y8 = ev.to_uint8(ds.luma(ev.to_uint8(out).astype(np.float32)))
    ink, t = ev.otsu_ink(Y8, masks["omega"])
    r = {f"otsu_{k}": v for k, v in ev.stroke_prf(ink, masks["gt"], masks["region"], 3.0, d_gt, shadow).items()}
    r["otsu_t"] = t
    for win, k in sauvola or []:
        s = ev.stroke_prf(ev.sauvola_ink(Y8, masks["omega"], win, k), masks["gt"], masks["region"], 3.0, d_gt, shadow)
        r.update({f"sauv{win}_{k}_{kk}": v for kk, v in s.items()})
    r.update(ev.shading_metrics(out, masks))
    return r


def _sweep_one(ph):
    rgb, _ = ds.load_rgb(ph["path"])
    masks = ev.photo_masks(ph, rgb)
    d_gt = ndi.distance_transform_edt(~masks["gt"])
    shadow = masks["E"] < 0.5
    page = masks["omega"]
    corners = ph["align"]["page_corners_photo_px"]
    w, _ = ds.stroke_width(rgb, page)
    rows = []

    def add(cond, out, t0, **extra):
        r = dict(photo=ph["name"], sheet=ph["sheet_id"], cond=cond, time=time.time() - t0, w=w, **extra)
        r.update(image_eval(out, masks, d_gt, shadow, SAUVOLA_GRID if cond == "raw" else None))
        rows.append(r)

    t0 = time.time()
    add("raw", rgb, t0)
    t0 = time.time()
    out, _ = ds.restore(rgb, corners, "global", w=w)
    add("global", out, t0)
    for mult in CLOSE_GRID:
        t0 = time.time()
        out, _ = ds.restore(rgb, corners, "closediv", w=w, close_mult=mult)
        add("closediv", out, t0, close_mult=mult)
    P = ds.closing_bg(ds.luma(rgb), w)
    kb = {k: ds.block_from_width(w, k) for k in K_GRID}
    for b in sorted(set(B_GRID) | set(kb.values())):
        t0 = time.time()
        base = ds.bako(rgb, page, b)
        out = ds.apply_gain(rgb, base["paper"], base["g"], page)
        ks = [k for k, bb in kb.items() if bb == b]
        extra = dict(em_max=int(base["em_iters"].max()),
                     cap_frac=float((base["paper"] < base["g"] / ds.G_MAX).any(-1)[page].mean()))
        if b in B_GRID:                      # fixed-b row (k empty)
            add("bako", out, t0, b=b, k="", **extra)
        for k in ks:                         # one Mod-1 row per k that maps to this b
            add("bako", out, t0, b=b, k=k, **extra)
        for k in ks:
            for matte, cond in ((True, "region"), (False, "region_hard")):
                t1 = time.time()
                rr = ds.region_refine(rgb, page, base, w, matte=matte, P=P)
                out2 = ds.apply_gain(rgb, rr["paper"], base["g"], page)
                add(cond, out2, t1, b=b, k=k, delta=rr["delta"], shadow_frac=rr["shadow_frac"], h=rr["h"],
                    penumbra_w=rr["penumbra_w"])
        del base
    return rows


def cmd_sweep(_):
    t = time.time()
    rows = [r for rr in pool(_sweep_one, ev.photos()) for r in rr]
    write_csv(RESULTS / "sweep.csv", rows)
    print(f"sweep: {len(rows)} rows in {time.time() - t:.0f} s")


def _mean(rows, key):
    return float(np.nanmean(np.array([r[key] for r in rows], float)))


def _paired_se(rows_a, rows_b, key):
    a = {r["photo"]: r[key] for r in rows_a}
    d = np.array([a[r["photo"]] - r[key] for r in rows_b if r["photo"] in a], float)
    d = d[np.isfinite(d)]
    return float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0


def select_best(groups, key, maximize=True, tie_key=None, prefer=None):
    """Best mean `key` over {config: rows}. Configs within one paired SE of the best tie; ties go to the
    lower mean tie_key, then to `prefer` (a closeness function)."""
    means = {c: _mean(r, key) for c, r in groups.items()}
    best = max(means, key=means.get) if maximize else min(means, key=means.get)
    tied = [c for c in groups if abs(means[c] - means[best]) <= _paired_se(groups[best], groups[c], key)]
    tied.sort(key=lambda c: -means[c] if maximize else means[c])
    if tie_key and len(tied) > 1:
        tm = {c: _mean(groups[c], tie_key) for c in tied}
        lo = min(tm.values())
        tied = [c for c in tied if tm[c] - lo <= _paired_se(groups[min(tm, key=tm.get)], groups[c], tie_key)]
        tied.sort(key=lambda c: tm[c])
    if prefer and len(tied) > 1:
        tied.sort(key=prefer)
    return tied[0] if tied else best, means


def cmd_select(_):
    rows = read_csv(RESULTS / "sweep.csv")
    sel = {}
    for f, test in FOLDS.items():
        train = [r for r in rows if int(r["sheet"]) not in test]
        raw = [r for r in train if r["cond"] == "raw"]
        sv = {(win, k): [dict(photo=r["photo"], F=r[f"sauv{win}_{k}_F"]) for r in raw] for win, k in SAUVOLA_GRID}
        sbest, _ = select_best(sv, "F")
        # Bako b*: max Otsu F; ties -> lower H -> closer to 21
        bg = {int(b): [r for r in train if r["cond"] == "bako" and r["k"] == "" and int(r["b"]) == b] for b in B_GRID}
        bbest, bmeans = select_best(bg, "otsu_F", tie_key="H", prefer=lambda b: abs(b - 21))
        cg = {m: [r for r in train if r["cond"] == "closediv" and float(r["close_mult"]) == m] for m in CLOSE_GRID}
        cbest, _ = select_best(cg, "otsu_F", tie_key="H", prefer=lambda m: abs(m - 3.0))
        # Mod 1 k*: same rule; ties -> closer to k = 3
        kg = {k: [r for r in train if r["cond"] == "bako" and r["k"] != "" and float(r["k"]) == k] for k in K_GRID}
        kbest, kmeans = select_best(kg, "otsu_F", tie_key="H", prefer=lambda k: abs(k - 3))
        # delta*: min mean H with mean Otsu F >= F(Mod 1) - 0.005; ties -> larger delta
        m1 = {r["photo"]: r for r in kg[kbest]}
        m2 = {r["photo"]: r for r in train if r["cond"] == "region" and float(r["k"]) == kbest}
        common = [p for p in m1 if np.isfinite(m1[p]["H"]) and np.isfinite(m2[p]["H"])]
        assert all(np.isfinite(m1[p]["H"]) == np.isfinite(m2[p]["H"]) for p in m1), "NaN pattern differs"
        dg = {}
        for d in DELTA_GRID:
            on = {p: ds.mod2_applies(m2[p]["delta"], m2[p]["shadow_frac"], d) for p in common}
            dg[d] = [dict(photo=p, H=(m2[p]["H"] if on[p] else m1[p]["H"]),
                          F=(m2[p]["otsu_F"] if on[p] else m1[p]["otsu_F"])) for p in common]
        fm1 = _mean([m1[p] for p in common], "otsu_F")
        ok = {d: g for d, g in dg.items() if _mean(g, "F") >= fm1 - 0.005}
        dbest, dmeans = select_best(ok, "H", maximize=False, prefer=lambda d: -d)
        sel[f] = dict(test_sheets=list(test), sauvola=list(sbest), b_star=int(bbest), k_star=float(kbest),
                      close_mult=float(cbest), delta_star=float(dbest), b_means=bmeans,
                      k_means={str(k): v for k, v in kmeans.items()}, delta_H={str(k): v for k, v in dmeans.items()})
        print(f"fold {f} test {test}: sauvola {sbest} b* {bbest} k* {kbest} delta* {dbest} close {cbest}")
    (RESULTS / "selected_params.json").write_text(json.dumps(sel, indent=2))


def _restore_one(args):
    ph, sel, save = args
    rgb, icc = ds.load_rgb(ph["path"])
    masks = ev.photo_masks(ph, rgb)
    d_gt = ndi.distance_transform_edt(~masks["gt"])
    shadow = masks["E"] < 0.5
    page = masks["omega"]
    w, _ = ds.stroke_width(rgb, page)
    outs, bases, b1, rr, gated = all_conditions(rgb, ph["align"]["page_corners_photo_px"], page, w, sel)
    info = dict(w=w, b_m1=b1, b_star=sel["b_star"], delta=rr["delta"], gated=bool(gated), h=rr["h"],
                penumbra_w=rr["penumbra_w"], shadow_frac_grid=rr["shadow_frac"])
    sv = [tuple(sel["sauvola"])]
    pre = f"sauv{sv[0][0]}_{sv[0][1]}_"
    sd4 = ev.signed_distance(masks["E4"])
    rows = []
    for c, out in outs.items():
        r = dict(photo=ph["name"], sheet=ph["sheet_id"], fold=fold_of(ph["sheet_id"]), cond=c, **info)
        r.update(image_eval(out, masks, d_gt, shadow, sv))
        _, prof, cnt, FL, FS, _, _ = ev.boundary_profile(ds.down2(ds.down2(ds.luma(out))), masks["p4"], sd4)
        r["profile"] = json.dumps([None if not (np.isfinite(v) and n >= 12) else round(float(v / FL), 4)
                                   for v, n in zip(prof, cnt)])
        r["profile_FS_over_FL"] = FS / FL if np.isfinite(FL) else np.nan
        r.update({f"sauvstar_{k[len(pre):]}": v for k, v in list(r.items()) if k.startswith(pre)})
        rows.append(r)
        if save and c != "raw":
            ds.save_rgb(OUT / "restored" / c / f"{ph['name']}.png", out, icc)
    if save:
        np.savez_compressed(OUT / "restored" / "maps" / f"{ph['name']}.npz",
                            paper21=bases[21]["paper"][::4, ::4].astype(np.float16),
                            paper_m1=bases[b1]["paper"][::4, ::4].astype(np.float16),
                            paper_m12=rr["paper"][::4, ::4].astype(np.float16),
                            W=rr["W"][::4, ::4].astype(np.float16), M=rr["M"][::4, ::4])
    return rows


def cmd_restore(_):
    sel = selected()
    (OUT / "restored" / "maps").mkdir(parents=True, exist_ok=True)
    t = time.time()
    res = pool(_restore_one, [(ph, sel[fold_of(ph["sheet_id"])], True) for ph in ev.photos()])
    rows = [r for rr in res for r in rr]
    write_csv(RESULTS / "image_metrics.csv", rows)
    print(f"restore: {len(rows)} rows in {time.time() - t:.0f} s")


_OCR = {}


@functools.cache
def scribe():
    """The repo's main.py: pinned TrOCR, read_inputs, evaluate, normalize."""
    sys.path.insert(0, str(REPO))
    import main
    return main


def init_ocr(threads):
    """Load the pinned TrOCR once per worker, so every condition is read the same way."""
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    torch.set_num_threads(threads)
    m = scribe()
    _OCR["processor"] = TrOCRProcessor.from_pretrained(m.MODEL, revision=m.REVISION, use_fast=False)
    _OCR["model"] = VisionEncoderDecoderModel.from_pretrained(m.MODEL, revision=m.REVISION,
                                                              use_safetensors=True).eval()


def ocr_job(job):
    """job: dict(kind, cond, photo, image, refs_from, boxes, out). boxes None = oracle, False = no lines found."""
    import contextlib
    import io
    refs, oracle_boxes = scribe().read_inputs(Path(job["refs_from"]))
    boxes = job["boxes"] if job["boxes"] is not None else oracle_boxes
    if boxes is False:
        preds = [""] * len(refs)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            preds = scribe().evaluate(Path(job["image"]), refs, boxes, _OCR["processor"], _OCR["model"],
                                    Path(job["out"]))[1]
    return dict(job, refs=refs, preds=preds)


def run_ocr(jobs):
    with ProcessPoolExecutor(2, initializer=init_ocr, initargs=(4,)) as ex:
        return list(ex.map(ocr_job, jobs))


def segment_job(args):
    """End-to-end boxes for one (condition, photo) with the fold's Sauvola*, plus a global-Otsu diagnostic."""
    from PIL import Image
    cond, ph, sv, img_path = args
    Y8 = ev.to_uint8(ds.luma(np.asarray(Image.open(img_path).convert("RGB"), np.float32)))
    if ph.get("is_scan"):
        H, W = Y8.shape
        corners = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
        omega = np.ones_like(Y8, bool)
        ref_boxes = json.loads(Path(img_path).with_suffix(".boxes.json").read_text())
    else:
        corners = ph["align"]["page_corners_photo_px"]
        omega = ds.page_mask(Y8.shape, corners)
        ref_boxes = json.loads(ph["path"].with_suffix(".boxes.json").read_text())
    row = dict(cond=cond, photo=ph["name"], sheet=ph["sheet_id"])
    try:
        boxes = ev.segment_lines(Y8, omega, corners, *sv)
        row["e2e_recall"] = ev.line_recall(boxes, ref_boxes)
    except ValueError:
        boxes = False
        row["e2e_recall"] = 0.0
    try:
        ink, _ = ev.otsu_ink(Y8, omega)
        row["otsu_seg_recall"] = ev.line_recall(ev.segment_lines(Y8, omega, corners, 0, 0, ink=ink), ref_boxes)
    except ValueError:
        row["otsu_seg_recall"] = 0.0
    return row, boxes


def normalize(text):
    return scribe().normalize(text)


def edits(ref, hyp):
    import jiwer
    o, ow = jiwer.process_characters(ref, hyp), jiwer.process_words(ref, hyp)
    return dict(char_edits=o.substitutions + o.deletions + o.insertions, ref_chars=len(ref),
                word_edits=ow.substitutions + ow.deletions + ow.insertions, ref_words=len(ref.split()))


def line_scores(ref, pred):
    """One OCR line: the raw strings and edit counts on normalised text."""
    e = edits(normalize(ref), normalize(pred))
    return dict(ref=ref, pred=pred, **e)


def page_scores(refs, preds):
    """Page-level normalised strings: refs joined in order, preds top to bottom with list numbers stripped,
    so merged, split and missed lines all become edits."""
    ref = " ".join(normalize(r) for r in refs)
    hyp = " ".join(re.sub(r"^\d{1,2}\s+", "", normalize(p)) for p in preds if normalize(p))
    return ref, hyp


def page_row(refs, preds):
    ref, hyp = page_scores(refs, preds)
    return dict(**edits(ref, hyp), hyp=hyp)


def cmd_ocr(args):
    from PIL import Image, ImageChops
    sel = selected()
    phs = ev.photos()
    conds = args.conditions or ["global", "closediv", "bako21", "bakob", "m1", "m12"]

    # raw crops through main.evaluate(model=None) must match the baseline run's crops
    ph0 = phs[0]
    refs, boxes = scribe().read_inputs(ph0["path"])
    tmp = OUT / "ocr" / "_identity"
    scribe().evaluate(ph0["path"], refs, boxes, None, None, tmp)
    base_dir = BASELINE / ph0["sheet"] / ph0["path"].parent.name / ph0["name"]
    for i in range(1, len(boxes) + 1):
        a, b = Image.open(tmp / f"line-{i:02}.png"), Image.open(base_dir / f"line-{i:02}.png")
        assert ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None, "crop mismatch"
    print("identity check: raw crops pixel-identical to the baseline run")

    jobs = []
    if args.track in ("oracle", "all"):
        for c in conds:
            for ph in phs:
                jobs.append(dict(kind="oracle", cond=c, photo=ph["name"], sheet=ph["sheet_id"],
                                 image=str(OUT / "restored" / c / f"{ph['name']}.png"), refs_from=str(ph["path"]),
                                 boxes=None, out=str(OUT / "ocr" / "oracle" / c / ph["name"])))
    seg_rows = []
    if args.track in ("e2e", "all"):
        items = []
        for c in ([] if args.merge else ["raw"]) + conds:
            for ph in phs:
                img = ph["path"] if c == "raw" else OUT / "restored" / c / f"{ph['name']}.png"
                items.append((c, ph, tuple(sel[fold_of(ph["sheet_id"])]["sauvola"]), str(img)))
        for sh in ([] if args.merge else range(1, 11)):  # scans: the whole image is the page
            scan = SHADOW / "inputs" / f"sheet{sh:02d}" / "perfect.png"
            items.append(("scan", dict(name=f"sheet{sh:02d}_scan", sheet_id=sh, is_scan=True),
                          tuple(sel[fold_of(sh)]["sauvola"]), str(scan)))
        for (c, ph, _, img), (row, boxes) in zip(items, pool(segment_job, items, threads=1)):
            seg_rows.append(row)
            jobs.append(dict(kind="e2e", cond=c, photo=ph["name"], sheet=ph["sheet_id"], image=img,
                             refs_from=img if c == "scan" else str(ph["path"]), boxes=boxes,
                             out=str(OUT / "ocr" / "e2e" / c / ph["name"])))
        if args.merge and (RESULTS / "e2e_diag.csv").exists():
            seg_rows = [r for r in read_csv(RESULTS / "e2e_diag.csv") if r["cond"] not in conds] + seg_rows
        write_csv(RESULTS / "e2e_diag.csv", seg_rows)
        bad = [r for r in seg_rows if r["e2e_recall"] < 1.0]
        print(f"E2E segmenter: {len(seg_rows) - len(bad)}/{len(seg_rows)} pages with all lines hit; "
              f"misses: {[(r['cond'], r['photo'], r['e2e_recall']) for r in bad][:20]}")

    t = time.time()
    results = run_ocr(jobs)
    print(f"OCR: {len(jobs)} jobs in {time.time() - t:.0f} s")
    line_rows, page_rows = [], []
    for r in results:
        meta = dict(cond=r["cond"], photo=r["photo"], sheet=r["sheet"])
        if r["kind"] == "oracle":
            line_rows += [dict(track="oracle", **meta, line=i, **line_scores(ref, pred))
                          for i, (ref, pred) in enumerate(zip(r["refs"], r["preds"]), 1)]
        else:
            page_rows.append(dict(track="e2e", **meta, **page_row(r["refs"], r["preds"])))
    if args.merge:  # replace only the re-run conditions
        if (RESULTS / "ocr_lines.csv").exists():
            line_rows = [r for r in read_csv(RESULTS / "ocr_lines.csv") if r["cond"] not in conds] + line_rows
        if (RESULTS / "ocr_pages_e2e.csv").exists():
            page_rows = [r for r in read_csv(RESULTS / "ocr_pages_e2e.csv") if r["cond"] not in conds] + page_rows
    if line_rows:
        write_csv(RESULTS / f"ocr_lines{'_' + args.track if args.track != 'all' else ''}.csv", line_rows)
    if page_rows:
        write_csv(RESULTS / "ocr_pages_e2e.csv", page_rows)


SIGMA_P = (2, 8, 32, 96)
PAPER_RGB = np.array([225, 220, 210], np.float32)
INK_RGB = np.array([25, 25, 35], np.float32)
SHADOW_A = np.array([0.30, 0.26, 0.20], np.float32)      # light let through in full shadow (warm)


def synth_pair(sheet, sigma_p):
    """Clean image C and shadowed photo O made from a scan, plus the ink mask and the true shading."""
    from PIL import Image
    scan = Image.open(SHADOW / "inputs" / f"sheet{sheet:02d}" / "perfect.png").convert("L")
    W, H = round(scan.width * 1.6), round(scan.height * 1.6)
    m = 1.0 - np.asarray(scan.resize((W, H), Image.LANCZOS), np.float32) / 255.0
    m = np.clip(ndi.gaussian_filter(m, 0.8), 0, 1)
    C = PAPER_RGB * (1 - m[..., None]) + INK_RGB * m[..., None]
    rng = np.random.default_rng(100 + sheet)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for _ in range(50):                    # occluder: half-plane or ellipse covering 30-60 % of the page
        th = rng.uniform(0, 2 * np.pi)
        off = rng.uniform(-0.25, 0.25)
        half = (np.cos(th) * (xx / W - 0.5) + np.sin(th) * (yy / H - 0.5)) > off
        cy, cx = rng.uniform(0.2, 0.8) * H, rng.uniform(0.2, 0.8) * W
        ay, ax = rng.uniform(0.1, 0.25) * H, rng.uniform(0.1, 0.25) * W
        ell = ((yy - cy) / ay) ** 2 + ((xx - cx) / ax) ** 2 <= 1
        S = (half | ell).astype(np.float32)
        if 0.3 <= S.mean() <= 0.6:
            break
    S = ndi.gaussian_filter(S, sigma_p)
    L_amb = (0.85 + 0.15 * xx / (W - 1))[..., None]
    shade = 0.6 * L_amb * (1 - (1 - SHADOW_A) * S[..., None])
    noise = np.random.default_rng(200 + sheet + sigma_p).normal(0, 2, C.shape).astype(np.float32)
    O = np.clip(np.rint(C * shade + noise), 0, 255).astype(np.float32)
    return C, O, m, shade


def ssim(a, b, sigma=1.5, L=255.0):
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mu_a, mu_b = ndi.gaussian_filter(a, sigma), ndi.gaussian_filter(b, sigma)
    saa = ndi.gaussian_filter(a * a, sigma) - mu_a ** 2
    sbb = ndi.gaussian_filter(b * b, sigma) - mu_b ** 2
    sab = ndi.gaussian_filter(a * b, sigma) - mu_a * mu_b
    return ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))


def synth_masks(sheet, m, shade):
    """Masks for the shading metrics on a synthetic page, from the known ink and shading."""
    H, W = m.shape
    page = ds.page_mask((H, W), [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    gt = m > 0.5
    d_gt = ndi.distance_transform_edt(~gt)
    paper = page & (d_gt > 6)
    sY = ds.luma(shade)
    E = sY / np.percentile(sY[paper], 95)
    E4 = ds.down2(ds.down2(E))
    masks = dict(gt=gt, region=page, paper=paper, omega=page, E=E, E4=E4,
                 p4=ds.down2(ds.down2(paper.astype(np.float32))) > 0.999)
    inbox = np.zeros((H, W), bool)
    for l, t, r, b in json.loads((SHADOW / "inputs" / f"sheet{sheet:02d}" / "perfect.boxes.json").read_text()):
        inbox[int(t * H):int(b * H), int(l * W):int(r * W)] = True
    return dict(page=page, gt=gt, d_gt=d_gt, masks=masks, inbox=inbox)


def synth_scores(out, C, mk):
    """PSNR/SSIM on luma after per-channel mean matching (Bako Sec. 4), Otsu stroke F at r = 1, H and rho."""
    Cy = ds.luma(C)
    o = np.clip(out, 0, 255)
    o = o * (C.reshape(-1, 3).mean(0) / np.maximum(o.reshape(-1, 3).mean(0), 1e-6))
    Yo = ds.luma(o)
    mse = (Yo - Cy) ** 2
    s = ssim(Yo, Cy)
    Y8 = ev.to_uint8(ds.luma(ev.to_uint8(out).astype(np.float32)))
    ink, _ = ev.otsu_ink(Y8, mk["page"])
    prf = ev.stroke_prf(ink, mk["gt"], mk["page"], 1.0, mk["d_gt"])
    sm = ev.shading_metrics(out, mk["masks"])
    page, inbox = mk["page"], mk["inbox"]
    return dict(psnr=float(10 * np.log10(255 ** 2 / mse[page].mean())),
                psnr_lines=float(10 * np.log10(255 ** 2 / mse[inbox].mean())),
                ssim=float(s[page].mean()), ssim_lines=float(s[inbox].mean()), F_otsu_r1=prf["F"],
                H=sm["H"], H_lit=sm["H_lit"], H_shadow=sm["H_shadow"], rho_Y=sm["rho_Y"])


def _synth_one(args):
    sheet, sp, sel = args
    C, O, m, shade = synth_pair(sheet, sp)
    H, W = m.shape
    corners = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
    mk = synth_masks(sheet, m, shade)
    w, _ = ds.stroke_width(O, mk["page"])
    outs, _, b1, rr, gated = all_conditions(O, corners, mk["page"], w, sel)
    sd4 = ev.signed_distance(mk["masks"]["E4"])
    rows = []
    for c, out in outs.items():
        _, prof, _, FL, _, _, _ = ev.boundary_profile(ds.down2(ds.down2(ds.luma(out))), mk["masks"]["p4"], sd4)
        rows.append(dict(sheet=sheet, sigma_p=sp, cond=c, w=w, b_m1=b1, delta=rr["delta"], gated=gated,
                         **synth_scores(out, C, mk),
                         profile=json.dumps([None if not np.isfinite(v) else round(float(v / FL), 4) for v in prof])))
    return rows


def cmd_synth(_):
    sel = selected()
    items = [(sh, sp, sel[fold_of(sh)]) for sh in range(1, 11) for sp in SIGMA_P]
    t = time.time()
    write_csv(RESULTS / "synth.csv", [r for rr in pool(_synth_one, items) for r in rr])
    print(f"synth: {len(items)} images in {time.time() - t:.0f} s")


def baseline_raw_lines():
    """Oracle-box OCR of the raw photos and the scans, reused from the baseline `main.py shadow` run."""
    rows = []
    files = [(ph["name"], ph["sheet_id"], "raw", BASELINE / ph["sheet"] / ph["path"].parent.name / ph["name"])
             for ph in ev.photos()]
    files += [(f"sheet{sh:02d}_scan", sh, "scan", BASELINE / f"sheet{sh:02d}" / "perfect") for sh in range(1, 11)]
    for photo, sheet, cond, folder in files:
        with open(folder / "comparison.csv") as f:
            for r in csv.DictReader(f):
                rows.append(dict(track="oracle", cond=cond, photo=photo, sheet=sheet, line=int(r["line"]),
                                 **line_scores(r["reference"], r["prediction"])))
    return rows


def pooled(rows, unit="char"):
    e = sum(float(r[f"{unit}_edits"]) for r in rows)
    n = sum(float(r[f"ref_{unit}s"]) for r in rows)
    return e / n if n else np.nan


def per_sheet(rows, fn, sheets=range(1, 11)):
    return np.array([fn([r for r in rows if int(r["sheet"]) == s]) if any(int(r["sheet"]) == s for r in rows)
                     else np.nan for s in sheets])


def cmd_stats(_):
    def maybe(name):
        return read_csv(RESULTS / name) if (RESULTS / name).exists() else []

    img = read_csv(RESULTS / "image_metrics.csv")
    lines = baseline_raw_lines() + maybe("ocr_lines.csv")
    pages = maybe("ocr_pages_e2e.csv")
    diag = maybe("e2e_diag.csv")
    labels = {(r["photo"], int(r["line"])): r["category"] for r in read_csv(RESULTS / "line_labels.csv")}
    tert = {r["photo"]: r["edge_tertile"] for r in read_csv(RESULTS / "photo_labels.csv")}
    conds = ["scan", "raw", "global", "closediv", "bako21", "bakob", "m1", "m12", "m2hard"]

    def img_metric(cond, key):
        return per_sheet([r for r in img if r["cond"] == cond], lambda x: float(np.nanmean([r[key] for r in x])))

    def ocr_metric(cond, track, unit="char"):
        src = lines if track == "oracle" else pages
        return per_sheet([r for r in src if r["cond"] == cond and r.get("track", track) == track],
                         lambda x: pooled(x, unit))

    summary = []
    for c in conds:
        rs = [r for r in img if r["cond"] == c]
        orc = [r for r in lines if r["cond"] == c]
        pg = [r for r in pages if r["cond"] == c]
        dg = [r for r in diag if r["cond"] == c]
        row = dict(cond=c)
        if rs:
            for k in ("otsu_F", "otsu_P", "otsu_R", "otsu_R_S", "sauvstar_F", "sauvstar_R_S", "H", "H_lit", "H_shadow",
                      "rho_Y", "rho_R", "rho_G", "rho_B", "tint", "NAF"):
                row[k] = float(np.nanmean([r[k] for r in rs]))
        if orc:
            row.update(oracle_CER=pooled(orc), oracle_WER=pooled(orc, "word"), oracle_lines=len(orc))
            for cat in ("lit", "partial", "shadowed"):
                sub = [r for r in orc if labels.get((r["photo"], int(r["line"]))) == cat]
                row[f"oracle_lines_{cat}"] = len(sub)
                row[f"oracle_CER_{cat}"] = pooled(sub) if sub else np.nan
        if pg:
            row.update(e2e_CER=pooled(pg), e2e_WER=pooled(pg, "word"), e2e_pages=len(pg))
            for t in ("soft", "medium", "hard"):
                sub = [r for r in pg if tert.get(r["photo"]) == t]
                row[f"e2e_CER_{t}"] = pooled(sub) if sub else np.nan
        if dg:
            row.update(e2e_line_recall=float(np.mean([r["e2e_recall"] for r in dg])),
                       otsu_seg_line_recall=float(np.mean([r["otsu_seg_recall"] for r in dg])))
        summary.append(row)
    write_csv(RESULTS / "condition_summary.csv", summary)

    # pre-declared paired comparisons, per sheet: n = 10, and n = 8 without the dev sheets
    keep8 = np.array([s not in DEV_SHEETS for s in range(1, 11)])
    comps = {}

    def comp(name, a, b, note=""):
        d = a - b
        comps[name] = dict(note=note, n10=ev.paired_stats(d), n8=ev.paired_stats(d[keep8]),
                           mean_a=float(np.nanmean(a)), mean_b=float(np.nanmean(b)))

    sv_raw = img_metric("raw", "sauvstar_F")
    for c in ("bako21", "m12", "closediv"):
        comp(f"C1 F: {c}+Otsu - raw+Sauvola*", img_metric(c, "otsu_F"), sv_raw)
        comp(f"C1 F: {c}+Sauvola* - raw+Sauvola*", img_metric(c, "sauvstar_F"), sv_raw)
    comp("illustration F: bako21+Otsu - raw+Otsu", img_metric("bako21", "otsu_F"), img_metric("raw", "otsu_F"))
    if pages:
        for c in ("bako21", "m12", "closediv", "m1"):
            comp(f"C1-rec E2E CER: {c} - raw", ocr_metric(c, "e2e"), ocr_metric("raw", "e2e"),
                 "non-inferiority margin +0.5 pp")
    comp("C2 F: m1 - bakob", img_metric("m1", "otsu_F"), img_metric("bakob", "otsu_F"), "NI margin -0.005")
    comp("C2 H: m1 - bakob", img_metric("m1", "H"), img_metric("bakob", "H"))
    comp("C2 F: m1 - bako21", img_metric("m1", "otsu_F"), img_metric("bako21", "otsu_F"))
    comp("C2 H: m1 - bako21", img_metric("m1", "H"), img_metric("bako21", "H"))
    comp("C3 H: m12 - m1", img_metric("m12", "H"), img_metric("m1", "H"))
    comp("C3 F: m12 - m1", img_metric("m12", "otsu_F"), img_metric("m1", "otsu_F"), "NI margin -0.005")
    comp("C3 H: m2hard - m1", img_metric("m2hard", "H"), img_metric("m1", "H"), "sub-ablation (no matte)")
    comp("C3 H: m12 - m2hard", img_metric("m12", "H"), img_metric("m2hard", "H"), "matte vs hard mask")
    comp("control H: closediv - bako21", img_metric("closediv", "H"), img_metric("bako21", "H"))
    comp("control rho_Y: closediv - bako21", img_metric("closediv", "rho_Y"), img_metric("bako21", "rho_Y"))
    comp("control F: global - raw (Otsu)", img_metric("global", "otsu_F"), img_metric("raw", "otsu_F"))
    if lines:
        for c in ("global", "closediv", "bako21", "bakob", "m1", "m12"):
            if any(r["cond"] == c for r in lines):
                comp(f"C4 oracle CER: {c} - raw", ocr_metric(c, "oracle"), ocr_metric("raw", "oracle"),
                     "no harm if upper CI < +0.005")
    if (RESULTS / "synth.csv").exists():
        syn = read_csv(RESULTS / "synth.csv")
        for sp in SIGMA_P:
            def sm(c, k):
                return per_sheet([r for r in syn if r["cond"] == c and int(r["sigma_p"]) == sp],
                                 lambda x: float(np.nanmean([r[k] for r in x])))
            comp(f"C3 synth PSNR (sigma_p={sp}): m12 - m1", sm("m12", "psnr"), sm("m1", "psnr"))
            comp(f"C3 synth SSIM (sigma_p={sp}): m12 - m1", sm("m12", "ssim"), sm("m1", "ssim"))
            comp(f"synth PSNR (sigma_p={sp}): bako21 - raw", sm("bako21", "psnr"), sm("raw", "psnr"))
    (RESULTS / "stats.json").write_text(json.dumps(comps, indent=2))
    for k, v in comps.items():
        s = v["n10"]
        print(f"{k:48s} mean {s['mean']:+.4f}  95% CI [{s['lo']:+.4f}, {s['hi']:+.4f}]  p {s['p']:.3f}")


def _seam_one(args):
    ph, k = args
    rgb, _ = ds.load_rgb(ph["path"])
    masks = ev.photo_masks(ph, rgb)
    page = masks["omega"]
    w, _ = ds.stroke_width(rgb, page)
    base = ds.bako(rgb, page, ds.block_from_width(w, k))
    rr = ds.region_refine(rgb, page, base, w, matte=True)
    o1 = ds.apply_gain(rgb, base["paper"], base["g"], page)
    o2 = ds.apply_gain(rgb, rr["paper"], base["g"], page)
    s1, s2 = ev.shading_metrics(o1, masks), ev.shading_metrics(o2, masks)
    # output paper level against the signed distance to Mod 2's own mask
    M = rr["M"]
    dM = np.where(M, -ndi.distance_transform_edt(M), ndi.distance_transform_edt(~M))[::2, ::2]
    paper = masks["paper"][::2, ::2]
    h = rr["h"]
    edges = np.arange(-2 * h, 2 * h + 10, 10)
    centre = 0.5 * (edges[:-1] + edges[1:])
    prof = {}
    for name, o in (("m1", o1), ("m12", o2)):
        Y = ds.luma(o)[::2, ::2]
        p = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = paper & (dM >= a) & (dM < b)
            p.append(np.median(Y[m]) if m.sum() > 50 else np.nan)
        prof[name] = np.array(p)
    sel = (np.abs(centre[1:]) >= h / 2) & (np.abs(centre[1:]) <= 2 * h)

    def max_step(v):
        st = np.abs(np.diff(v))
        return float(np.nanmax(st[sel])) if np.isfinite(st[sel]).any() else np.nan

    return dict(photo=ph["name"], k=k, b=base["b"], delta=rr["delta"], h=h, H_m1=s1["H"], H_m12=s2["H"],
                Hlit_m1=s1["H_lit"], Hlit_m12=s2["H_lit"], Hsh_m1=s1["H_shadow"], Hsh_m12=s2["H_shadow"],
                step_m1=max_step(prof["m1"] / np.nanmedian(prof["m1"])),
                step_m12=max_step(prof["m12"] / np.nanmedian(prof["m12"])),
                new_step=max_step(prof["m12"] / prof["m1"]))   # a step that Mod 2 adds shows up in the ratio


def cmd_seamgate(args):
    k = float(args.k or ds.K_STAR)
    phs = [p for p in ev.photos() if p["sheet_id"] in DEV_SHEETS]
    rows = pool(_seam_one, [(p, k) for p in phs])
    write_csv(RESULTS / "seam_gate.csv", rows)
    ok_i = sum(r["H_m12"] <= r["H_m1"] + 1e-9 for r in rows if np.isfinite(r["H_m1"]))
    for r in rows:
        print(f"{r['photo']}: delta {r['delta']:.2f} h {r['h']:.0f}  H m1 {r['H_m1']:.4f} -> m12 {r['H_m12']:.4f}  "
              f"max band step m1 {r['step_m1']:.3%} m12 {r['step_m12']:.3%}, new step (m12/m1) {r['new_step']:.3%}")
    print(f"gate (i) H(M1+M2) <= H(M1) on {ok_i}/{len(rows)} (need >= 5); "
          f"(ii) max new step introduced by Mod 2 {max(r['new_step'] for r in rows):.2%} (need <= 1%)")


# Follow-up: Mod-1 k on a fine grid (1.0-2.0), chosen by OCR CER, with and without Mod 2. Different k often
# give the same block b for a photo, so each (photo, b) is restored and read once. Mod 2 keeps its gate.
KG_GRID = tuple(round(1.0 + 0.1 * i, 1) for i in range(11))
KG = OUT / "kgrid"


def kg_cond(kind, b):
    return f"{kind}_b{int(b)}"


def _kgrid_restore_one(args):
    ph, delta_thr = args
    rgb, icc = ds.load_rgb(ph["path"])
    page = ev.photo_masks(ph, rgb)["omega"]
    w, _ = ds.stroke_width(rgb, page)
    inner = ndi.distance_transform_edt(page[::4, ::4]) > 15     # 60 px inside the page border
    rows = []
    for b in sorted({ds.block_from_width(w, k) for k in KG_GRID}):
        t0 = time.time()
        base = ds.bako(rgb, page, b)
        ds.save_rgb(KG / "restored" / kg_cond("m1", b) / f"{ph['name']}.png",
                    ds.apply_gain(rgb, base["paper"], base["g"], page), icc)
        rr = ds.region_refine(rgb, page, base, w, matte=True)
        gated = ds.mod2_applies(rr["delta"], rr["shadow_frac"], delta_thr)
        if gated:
            ds.save_rgb(KG / "restored" / kg_cond("m12", b) / f"{ph['name']}.png",
                        ds.apply_gain(rgb, rr["paper"], base["g"], page), icc)
        d = np.abs(ds.luma(rr["paper"][::4, ::4]) - ds.luma(base["paper"][::4, ::4]))[inner]
        rows.append(dict(photo=ph["name"], sheet=ph["sheet_id"], fold=fold_of(ph["sheet_id"]), w=w, b=b,
                         ks=" ".join(str(k) for k in KG_GRID if ds.block_from_width(w, k) == b),
                         delta=rr["delta"], shadow_frac=rr["shadow_frac"], gated=gated,
                         map_diff_mean=float(d.mean()), map_diff_p99=float(np.percentile(d, 99)),
                         seconds=time.time() - t0))
    return rows


def oracle_rows(results, **extra):
    return [dict(track="oracle", cond=r["cond"], photo=r["photo"], sheet=r["sheet"], line=i, **extra,
                 **line_scores(ref, pred)) for r in results for i, (ref, pred) in enumerate(zip(r["refs"], r["preds"]), 1)]


def cmd_kgrid(args):
    sel = selected()
    phs = {p["name"]: p for p in ev.photos()}

    if args.step == "restore":
        t = time.time()
        items = [(ph, sel[fold_of(ph["sheet_id"])]["delta_star"]) for ph in phs.values()]
        rows = [r for rr in pool(_kgrid_restore_one, items) for r in rr]
        write_csv(RESULTS / "kgrid_images.csv", rows)
        print(f"kgrid restore: {len(rows)} (photo, b) pairs, {sum(r['gated'] for r in rows)} with Mod 2, "
              f"in {time.time() - t:.0f} s")
        return

    imgs = read_csv(RESULTS / "kgrid_images.csv")
    kb = {(r["photo"], float(k)): int(r["b"]) for r in imgs for k in str(r["ks"]).split()}
    gated = {(r["photo"], int(r["b"])): str(r["gated"]) == "True" for r in imgs}
    sheet = {r["photo"]: int(r["sheet"]) for r in imgs}
    photos = sorted(sheet)

    def cond_for(variant, photo, k):
        b = kb[(photo, float(k))]
        return kg_cond("m12" if variant == "m12" and gated[(photo, b)] else "m1", b)

    if args.step == "ocr":
        jobs = []
        for r in imgs:
            for kind in (("m1", "m12") if str(r["gated"]) == "True" else ("m1",)):
                c = kg_cond(kind, r["b"])
                jobs.append(dict(kind="oracle", cond=c, photo=r["photo"], sheet=int(r["sheet"]),
                                 image=str(KG / "restored" / c / f"{r['photo']}.png"),
                                 refs_from=str(phs[r["photo"]]["path"]), boxes=None,
                                 out=str(KG / "ocr" / c / r["photo"])))
        t = time.time()
        write_csv(RESULTS / "kgrid_ocr_lines.csv", oracle_rows(run_ocr(jobs)))
        print(f"kgrid OCR: {len(jobs)} images in {time.time() - t:.0f} s")
        return

    by = defaultdict(list)
    for r in read_csv(RESULTS / "kgrid_ocr_lines.csv"):
        by[(r["cond"], r["photo"])].append(r)

    def rows_for(variant, k, ps):
        return [r for p in ps for r in by[(cond_for(variant, p, k), p)]]

    if args.step == "select":
        base = baseline_raw_lines() + read_csv(RESULTS / "ocr_lines.csv")
        curve = []
        for k in KG_GRID:
            row = dict(k=k, mean_b=float(np.mean([kb[(p, k)] for p in photos])),
                       n_mod2=sum(gated[(p, kb[(p, k)])] for p in photos))
            for v in ("m1", "m12"):
                rs = rows_for(v, k, photos)
                row[f"{v}_CER"], row[f"{v}_WER"], row[f"{v}_lines"] = pooled(rs), pooled(rs, "word"), len(rs)
            curve.append(row)
        write_csv(RESULTS / "kgrid_curve.csv", curve)
        choice, held = {}, {"m1": [], "m12": []}
        for f, test_sheets in FOLDS.items():
            train = [p for p in photos if sheet[p] not in test_sheets]
            test = [p for p in photos if sheet[p] in test_sheets]
            for v in ("m1", "m12"):
                cer = {k: pooled(rows_for(v, k, train)) for k in KG_GRID}
                best = min(KG_GRID, key=lambda k: (round(cer[k], 9), abs(k - ds.K_STAR)))   # ties -> nearest 1.5
                choice[f"{f}_{v}"] = dict(k=best, train_CER=cer[best])
                held[v] += rows_for(v, best, test)

        ref = {c: [r for r in base if r["cond"] == c] for c in ("raw", "bako21", "m1", "m12", "scan")}
        out = dict(choice=choice, held_out={}, comparisons={})
        for name, rows in (("kgrid_m1", held["m1"]), ("kgrid_m12", held["m12"]), ("bako21", ref["bako21"]),
                           ("m1_k1.5", ref["m1"]), ("m12_k1.5", ref["m12"]), ("raw", ref["raw"]),
                           ("scan", ref["scan"])):
            out["held_out"][name] = dict(CER=pooled(rows), WER=pooled(rows, "word"), lines=len(rows),
                                         char_edits=sum(float(r["char_edits"]) for r in rows))
        for a, b in (("kgrid_m1", "bako21"), ("kgrid_m12", "bako21"), ("kgrid_m12", "kgrid_m1"),
                     ("kgrid_m1", "raw"), ("kgrid_m12", "raw")):
            ra = held[a[6:]] if a.startswith("kgrid") else ref[a]
            rb = held[b[6:]] if b.startswith("kgrid") else ref[b]
            out["comparisons"][f"{a} - {b}"] = ev.paired_stats(per_sheet(ra, pooled) - per_sheet(rb, pooled))
        (RESULTS / "kgrid_selected.json").write_text(json.dumps(out, indent=2))
        for r in curve:
            print(f"k {r['k']:.1f}  mean b {r['mean_b']:4.1f}  Mod1 CER {r['m1_CER']:.3%}  "
                  f"Mod1+2 CER {r['m12_CER']:.3%}  (Mod 2 on {r['n_mod2']} photos)")
        print(json.dumps({k: v["k"] for k, v in choice.items()}))
        for k, v in out["held_out"].items():
            print(f"held-out {k:10s} CER {v['CER']:.3%}  WER {v['WER']:.3%}  edits {v['char_edits']:.0f}")
        for k, v in out["comparisons"].items():
            print(f"{k:24s} mean {v['mean']:+.4%}  CI [{v['lo']:+.4%}, {v['hi']:+.4%}]  p {v['p']:.3f}")
        return

    if args.step == "e2e":
        res = json.loads((RESULTS / "kgrid_selected.json").read_text())
        items = []
        for v in ("m1", "m12"):
            for p in photos:
                c = cond_for(v, p, res["choice"][f"{fold_of(sheet[p])}_{v}"]["k"])
                items.append((f"kgrid_{v}", phs[p], tuple(sel[fold_of(sheet[p])]["sauvola"]),
                              str(KG / "restored" / c / f"{p}.png")))
        segs = pool(segment_job, items, threads=1)
        jobs = [dict(kind="e2e", cond=c, photo=ph["name"], sheet=ph["sheet_id"], image=img,
                     refs_from=str(ph["path"]), boxes=boxes, out=str(KG / "ocr_e2e" / c / ph["name"]))
                for (c, ph, _, img), (_, boxes) in zip(items, segs)]
        t = time.time()
        pages = [dict(track="e2e", cond=r["cond"], photo=r["photo"], sheet=r["sheet"], **page_row(r["refs"], r["preds"]))
                 for r in run_ocr(jobs)]
        write_csv(RESULTS / "kgrid_e2e_pages.csv", pages)
        allp = pages + [r for r in read_csv(RESULTS / "ocr_pages_e2e.csv") if r["cond"] in ("raw", "bako21", "m1", "m12")]
        for c in ("raw", "bako21", "m1", "m12", "kgrid_m1", "kgrid_m12"):
            rs = [r for r in allp if r["cond"] == c]
            print(f"E2E {c:10s} CER {pooled(rs):.3%}  WER {pooled(rs, 'word'):.3%}  pages {len(rs)}")
        for a, b in (("kgrid_m1", "bako21"), ("kgrid_m12", "bako21"), ("kgrid_m12", "raw")):
            s = ev.paired_stats(per_sheet([r for r in allp if r["cond"] == a], pooled)
                                - per_sheet([r for r in allp if r["cond"] == b], pooled))
            print(f"E2E {a} - {b}: mean {s['mean']:+.4%}  CI [{s['lo']:+.4%}, {s['hi']:+.4%}]  p {s['p']:.3f}")
        print(f"kgrid e2e: {len(jobs)} pages in {time.time() - t:.0f} s")


# Follow-up: the synthetic shadows through TrOCR. On real photos Bako already reads close to the scan, so OCR
# can't show Mod 2; on hard synthetic edges Mod 2 changes the image a lot (+4 dB). Same images and parameters as synth.
SO = OUT / "synthocr"
SO_CONDS = ("raw", "closediv", "bako21", "m1", "m12")


def _synthocr_restore_one(args):
    from PIL import Image
    sheet, sp, sel = args
    C, O, m, shade = synth_pair(sheet, sp)
    H, W = m.shape
    corners = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
    page = ds.page_mask((H, W), corners)
    w, _ = ds.stroke_width(O, page)
    b1 = ds.block_from_width(w, sel["k_star"])
    bases = {b: ds.bako(O, page, b) for b in {21, b1}}
    base = bases[b1]
    rr = ds.region_refine(O, page, base, w, matte=True)
    gated = ds.mod2_applies(rr["delta"], rr["shadow_frac"], sel["delta_star"])
    outs = dict(raw=O,
                closediv=ds.restore(O, corners, "closediv", w=w, close_mult=sel["close_mult"])[0],
                bako21=ds.apply_gain(O, bases[21]["paper"], bases[21]["g"], page),
                m1=ds.apply_gain(O, base["paper"], base["g"], page))
    if gated:
        outs["m12"] = ds.apply_gain(O, rr["paper"], base["g"], page)
    if sp == SIGMA_P[0]:
        outs["clean"] = C                    # the same clean page for every sigma_p
    name = f"sheet{sheet:02d}_sp{sp}"
    for c, out in outs.items():
        d = SO / "restored" / c
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ev.to_uint8(out)).save(d / f"{f'sheet{sheet:02d}' if c == 'clean' else name}.png")
    # true shadow occupancy (inverting the shading model) inside each reference line box
    xx = np.arange(W, dtype=np.float32)[None, :]
    S = (1 - shade[..., 0] / (0.6 * (0.85 + 0.15 * xx / (W - 1)))) / (1 - SHADOW_A[0])
    cats = []
    for l, t, r, b in json.loads((SHADOW / "inputs" / f"sheet{sheet:02d}" / "perfect.boxes.json").read_text()):
        f = float((S[int(t * H):int(b * H), int(l * W):int(r * W)] > 0.5).mean())
        cats.append("lit" if f < 0.02 else "shadow" if f > 0.98 else "partial")
    return dict(sheet=sheet, sigma_p=sp, name=name, w=round(w, 2), b_m1=b1, delta=round(rr["delta"], 3),
                gated=gated, line_cats=" ".join(cats))


def cmd_synthocr(args):
    sel = selected()
    steps = [args.step] if args.step else ["restore", "ocr", "select"]

    if "restore" in steps:
        t = time.time()
        rows = pool(_synthocr_restore_one, [(sh, sp, sel[fold_of(sh)]) for sh in range(1, 11) for sp in SIGMA_P])
        write_csv(RESULTS / "synthocr_images.csv", rows)
        print(f"synthocr restore: {len(rows)} images ({sum(r['gated'] for r in rows)} with Mod 2) "
              f"in {time.time() - t:.0f} s")

    imgs = read_csv(RESULTS / "synthocr_images.csv")
    if "ocr" in steps:
        scan = {sh: str(SHADOW / "inputs" / f"sheet{sh:02d}" / "perfect.png") for sh in range(1, 11)}
        jobs = [dict(kind="oracle", cond="clean", photo=f"sheet{sh:02d}", sheet=sh, sigma_p=0,
                     image=str(SO / "restored" / "clean" / f"sheet{sh:02d}.png"), refs_from=scan[sh], boxes=None,
                     out=str(SO / "ocr" / "clean" / f"sheet{sh:02d}")) for sh in range(1, 11)]
        for r in imgs:
            for c in SO_CONDS:
                if c == "m12" and r["gated"] != "True":
                    continue                 # not gated: the Mod 1+2 output is the Mod-1 output
                jobs.append(dict(kind="oracle", cond=c, photo=r["name"], sheet=int(r["sheet"]),
                                 sigma_p=int(r["sigma_p"]), image=str(SO / "restored" / c / f"{r['name']}.png"),
                                 refs_from=scan[int(r["sheet"])], boxes=None, out=str(SO / "ocr" / c / r["name"])))
        t = time.time()
        gated = {r["name"]: r["gated"] == "True" for r in imgs}
        rows = []
        for r in run_ocr(jobs):
            conds = [r["cond"]] + (["m12"] if r["cond"] == "m1" and not gated[r["photo"]] else [])
            for i, (ref, pred) in enumerate(zip(r["refs"], r["preds"]), 1):
                scores = line_scores(ref, pred)
                rows += [dict(cond=c, photo=r["photo"], sheet=r["sheet"], sigma_p=r["sigma_p"], line=i, **scores)
                         for c in conds]
        write_csv(RESULTS / "synthocr_lines.csv", rows)
        print(f"synthocr OCR: {len(jobs)} images in {time.time() - t:.0f} s")

    if "select" in steps:
        rows = read_csv(RESULTS / "synthocr_lines.csv")
        cat = {(r["name"], i): c for r in imgs for i, c in enumerate(r["line_cats"].split(), 1)}
        for r in rows:
            r["category"] = "clean" if r["cond"] == "clean" else cat[(r["photo"], int(r["line"]))]
        clean = [r for r in rows if r["cond"] == "clean"]
        print(f"clean synthetic page   CER {pooled(clean):.3%}  WER {pooled(clean, 'word'):.3%}")
        summary = dict(clean=dict(cer=pooled(clean), wer=pooled(clean, "word"),
                                  edits=sum(int(r["char_edits"]) for r in clean)), by_sigma={}, tests={})
        for sp in [str(s) for s in SIGMA_P] + ["all"]:
            sub = [r for r in rows if r["cond"] != "clean" and (sp == "all" or int(r["sigma_p"]) == int(sp))]
            part = [r for r in sub if r["category"] == "partial"]
            summary["by_sigma"][sp] = {}
            line = []
            for c in SO_CONDS:
                rc = [r for r in sub if r["cond"] == c]
                pc = [r for r in part if r["cond"] == c]
                summary["by_sigma"][sp][c] = dict(cer=pooled(rc), wer=pooled(rc, "word"),
                                                  edits=sum(int(r["char_edits"]) for r in rc),
                                                  cer_partial=pooled(pc), n_partial=len(pc))
                line.append(f"{c} {pooled(rc):.2%} ({sum(int(r['char_edits']) for r in rc)})")
            print(f"sigma_p {sp:>3s}: " + "  ".join(line) + f"   [partial lines: {len(part) // len(SO_CONDS)}]")
            for a, b in (("m12", "bako21"), ("m12", "m1"), ("m1", "bako21"), ("bako21", "raw"), ("m12", "closediv")):
                s = ev.paired_stats(per_sheet([r for r in sub if r["cond"] == a], pooled)
                                    - per_sheet([r for r in sub if r["cond"] == b], pooled))
                summary["tests"][f"{sp}:{a}-{b}"] = s
                if a == "m12" or sp == "all":
                    print(f"    {a} - {b}: mean {s['mean']:+.3%}  CI [{s['lo']:+.3%}, {s['hi']:+.3%}]  p {s['p']:.3f}")
        # lines that Mod 1+2 and Bako-21 read differently, biggest Mod 1+2 gain first
        by = defaultdict(dict)
        for r in rows:
            if r["cond"] != "clean":
                by[(r["photo"], int(r["line"]))][r["cond"]] = r
        diff = []
        for (ph, ln), d in by.items():
            if d["m12"]["pred"] != d["bako21"]["pred"]:
                diff.append(dict(photo=ph, line=ln, sigma_p=d["m12"]["sigma_p"], category=d["m12"]["category"],
                                 ref=d["m12"]["ref"], raw=d["raw"]["pred"], bako21=d["bako21"]["pred"],
                                 m1=d["m1"]["pred"], m12=d["m12"]["pred"],
                                 raw_edits=int(d["raw"]["char_edits"]), bako21_edits=int(d["bako21"]["char_edits"]),
                                 m1_edits=int(d["m1"]["char_edits"]), m12_edits=int(d["m12"]["char_edits"]),
                                 gain=int(d["bako21"]["char_edits"]) - int(d["m12"]["char_edits"])))
        diff.sort(key=lambda r: (-r["gain"], int(r["sigma_p"])))
        write_csv(RESULTS / "synthocr_diff_lines.csv", diff)
        summary["n_lines_differ"] = len(diff)
        summary["n_better"] = sum(r["gain"] > 0 for r in diff)
        summary["n_worse"] = sum(r["gain"] < 0 for r in diff)
        (RESULTS / "synthocr_summary.json").write_text(json.dumps(summary, indent=1, default=float))
        print(f"Mod 1+2 vs Bako-21: {len(diff)} lines read differently; Mod 1+2 better on {summary['n_better']}, "
              f"worse on {summary['n_worse']}")
        for r in diff[:8]:
            print(f"  {r['photo']} line {r['line']} ({r['category']}): ref {r['ref']!r} | bako21 {r['bako21']!r} "
                  f"({r['bako21_edits']}) | m12 {r['m12']!r} ({r['m12_edits']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["labels", "sweep", "seamgate", "select", "restore", "ocr", "synth", "stats",
                                      "kgrid", "synthocr"])
    ap.add_argument("--step", choices=["restore", "ocr", "select", "e2e"], help="kgrid / synthocr sub-step")
    ap.add_argument("--k", type=float, help="Mod-1 k for the seam gate")
    ap.add_argument("--merge", action="store_true", help="ocr: re-run only --conditions and merge into the results")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--track", choices=["oracle", "e2e", "all"], default="all")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{args.stage}"](args)


if __name__ == "__main__":
    main()
