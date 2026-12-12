"""TrOCR character error (CER) on Kligler et al.'s test split: the shadow photos, the shadow-free targets,
and each method's output, read line by line with the same pinned TrOCR and the same boxes.

    uv run --group shadow python shadow/learned/kligler_cer/make_refs.py      # refs/ (text + boxes)
    uv run --group shadow python shadow/learned/kligler_cer/kligler_cer.py    # ~30 min on a laptop CPU
    ... kligler_cer.py --targets     # quick check: only the 3 shadow-free pages, printing every misread line
    ... kligler_cer.py --stats       # paired comparisons from the saved ocr_lines.csv (no OCR)
    ... --run NAME (outputs/bedsr/NAME/restored/, default kligler)  --results DIR (default learned/results/kligler_cer)

Same reader and scoring as our own photos (shadow/classic/experiments.py "oracle" track): main.py crops each
box, TrOCR reads it, and CER = character edits / reference characters after main.normalize() (case and
punctuation ignored), pooled over lines. Kligler ships no text, so the reference text is ours: typed from the
shadow-free targets (refs/, see make_refs.py). A line counts as "in shadow" when at least half of its box is
inside the dataset's shadow mask.

Reads the outputs in shadow/outputs/bedsr/<run>/restored/ (kligler_run_all.sh, then kligler_score.py --classic for
m12). Writes line crops under shadow/outputs/bedsr/kligler_cer/ and the tables in shadow/learned/results/kligler_cer/.
The saved tables were made from a laptop-CPU re-run of the network (--run kligler_cpu); the A40 run's images
score the same to 0.0001 dB PSNR.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SHADOW = HERE.parents[1]
sys.path.insert(0, str(SHADOW / "classic"))
import experiments as ex  # noqa: E402

DATA = SHADOW / "third_party/kligler/test"
RESTORED = SHADOW / "outputs/bedsr/kligler/restored"
OUT = SHADOW / "outputs/bedsr/kligler_cer"
RES = SHADOW / "learned/results/kligler_cer"
REFS = HERE / "refs"
CONDS = ["input", "m12", "bedsr_pre_long2048", "bedsr_ft1_long2048", "bedsr_ft1_long2048_ratio"]
LABELS = {"target": "shadow-free photo", "input": "shadow photo", "m12": "classical (Mod 1 + 2)",
          "bedsr_pre_long2048": "BEDSR published", "bedsr_ft1_long2048": "BEDSR fine-tuned (direct)",
          "bedsr_ft1_long2048_ratio": "BEDSR fine-tuned (ratio)"}


def image_path(cond, name):
    if cond == "input":
        return DATA / "input" / f"{name}.jpg"
    if cond == "target":
        return DATA / "target" / f"{name}.jpg"
    return RESTORED / cond / f"{name}.png"


def shadow_fractions(name, boxes):
    m = np.asarray(Image.open(DATA / "mask" / f"{name}.jpg").convert("L")) > 127
    H, W = m.shape
    return [float(m[round(t * H):round(b * H), round(l * W):round(r * W)].mean()) for l, t, r, b in boxes]


def check_targets():
    jobs = [dict(kind="oracle", cond="target", photo=f"{p}_01", sheet=p, image=str(image_path("target", f"{p}_01")),
                 refs_from=str(REFS / f"{p}.png"), boxes=None, out=str(OUT / "target" / p))
            for p in ("natiCHW01", "natiCHW02", "natiCHW03")]
    t = time.time()
    for r in ex.run_ocr(jobs):
        rows = [ex.line_scores(a, b) for a, b in zip(r["refs"], r["preds"])]
        print(f"{r['sheet']}: CER {100 * ex.pooled(rows):.1f} % ({len(rows)} lines)")
        for a, b, row in zip(r["refs"], r["preds"], rows):
            if row["char_edits"]:
                print(f"   {a!r:45s} -> {b!r}")
    print(f"{time.time() - t:.0f} s")


PAIRS = [("bedsr_ft1_long2048_ratio", "bedsr_pre_long2048", "fine-tuning + ratio vs published"),
         ("bedsr_ft1_long2048", "bedsr_pre_long2048", "fine-tuning alone vs published"),
         ("bedsr_ft1_long2048_ratio", "m12", "learned (ratio) vs classical"),
         ("m12", "input", "classical vs shadow photo"),
         ("bedsr_ft1_long2048_ratio", "input", "learned (ratio) vs shadow photo")]


def stats(rows=None):
    """Per-photo CER, then paired a - b over the 28 photos: mean, photos where a is better / worse, and the
    pooled difference on each page (the 28 photos are 3 pages, so "same sign on every page" is the robust check)."""
    rows = rows or ex.read_csv(RES / "ocr_lines.csv")
    by = defaultdict(list)
    for r in rows:
        by[(r["cond"], r["photo"])].append(r)
    photos = sorted({r["photo"] for r in rows})
    per_photo = {c: {n: ex.pooled(by[(c, n)]) for n in photos} for c in ["target"] + CONDS}
    out = {"per_photo_CER": per_photo, "paired": {}}
    for a, b, note in PAIRS:
        d = np.array([per_photo[a][n] - per_photo[b][n] for n in photos])
        pages = {p: ex.pooled([r for r in rows if r["cond"] == a and r["page"] == p])
                 - ex.pooled([r for r in rows if r["cond"] == b and r["page"] == p])
                 for p in sorted({r["page"] for r in rows})}
        out["paired"][f"{a} - {b}"] = dict(note=note, mean_diff=float(d.mean()), better=int((d < 0).sum()),
                                           worse=int((d > 0).sum()), ties=int((d == 0).sum()), by_page=pages)
        print(f"{note:36s} mean {100 * d.mean():+6.2f} pp, better on {(d < 0).sum()}/28, worse on "
              f"{(d > 0).sum()}/28; by page " + " / ".join(f"{100 * v:+.1f}" for v in pages.values()))
    (RES / "paired.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    global RESTORED, RES
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", action="store_true", help="only the 3 shadow-free pages, printing misread lines")
    ap.add_argument("--stats", action="store_true", help="paired comparisons from the saved ocr_lines.csv (no OCR)")
    ap.add_argument("--run", default="kligler", help="read outputs/bedsr/<run>/restored/")
    ap.add_argument("--results", type=Path, help="results folder (default learned/results/kligler_cer)")
    args = ap.parse_args()
    RESTORED = SHADOW / "outputs/bedsr" / args.run / "restored"
    if args.results:
        RES = args.results
        RES.mkdir(parents=True, exist_ok=True)
    if args.targets:
        return check_targets()
    if args.stats:
        return stats()
    photos = sorted(p.stem for p in (DATA / "input").glob("*.jpg"))
    jobs = []
    for page in sorted({n.split("_")[0] for n in photos}):    # one target per page: all its photos share it
        jobs.append(dict(kind="oracle", cond="target", photo=f"{page}_01", sheet=page,
                         image=str(image_path("target", f"{page}_01")), refs_from=str(REFS / f"{page}.png"),
                         boxes=None, out=str(OUT / "target" / page)))
    for cond in CONDS:
        for n in photos:
            jobs.append(dict(kind="oracle", cond=cond, photo=n, sheet=n.split("_")[0],
                             image=str(image_path(cond, n)), refs_from=str(REFS / f"{n.split('_')[0]}.png"),
                             boxes=None, out=str(OUT / cond / n)))
    missing = [j["image"] for j in jobs if not Path(j["image"]).exists()]
    assert not missing, f"missing outputs: {missing[:5]}"
    print(f"{len(jobs)} pages, {len(photos)} photos x {len(CONDS)} conditions + 3 targets", flush=True)
    t = time.time()
    results = ex.run_ocr(jobs)
    print(f"OCR done in {time.time() - t:.0f} s", flush=True)

    rows = []
    for r in results:
        boxes = json.loads((REFS / f"{r['sheet']}.boxes.json").read_text())
        frac = shadow_fractions(r["photo"], boxes) if r["cond"] != "target" else [0.0] * len(boxes)
        for i, (ref, pred) in enumerate(zip(r["refs"], r["preds"]), 1):
            rows.append(dict(cond=r["cond"], photo=r["photo"], page=r["sheet"], line=i,
                             shadow_frac=round(frac[i - 1], 3), **ex.line_scores(ref, pred)))
    # the target is one image per page: count it once per photo of that page, like every other condition
    per_page = defaultdict(int)
    for n in photos:
        per_page[n.split("_")[0]] += 1
    tgt = [r for r in rows if r["cond"] == "target"]
    rows = [r for r in rows if r["cond"] != "target"]
    for n in photos:
        rows += [dict(r, photo=n) for r in tgt if r["page"] == n.split("_")[0]]
    shade = {(r["photo"], r["line"]): r["shadow_frac"] for r in rows if r["cond"] == "input"}
    for r in rows:      # the target's lines take the photo's shadow split, so "in shadow" compares like with like
        r["shadow_frac"] = shade[(r["photo"], r["line"])]
    RES.mkdir(parents=True, exist_ok=True)
    ex.write_csv(RES / "ocr_lines.csv", rows)

    summary = {}
    for cond in ["target"] + CONDS:
        rs = [r for r in rows if r["cond"] == cond]
        sh = [r for r in rs if float(r["shadow_frac"]) >= 0.5]
        lit = [r for r in rs if float(r["shadow_frac"]) < 0.5]
        summary[cond] = dict(label=LABELS[cond], CER=ex.pooled(rs), WER=ex.pooled(rs, "word"),
                             CER_in_shadow=ex.pooled(sh), CER_lit=ex.pooled(lit),
                             lines=len(rs), lines_in_shadow=len(sh),
                             CER_by_page={p: ex.pooled([r for r in rs if r["page"] == p])
                                          for p in sorted({r["page"] for r in rs})})
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{'condition':30s} {'CER':>7s} {'in shadow':>10s} {'lit':>7s} {'WER':>7s}")
    for cond, s in summary.items():
        print(f"{s['label']:30s} {100 * s['CER']:6.2f}% {100 * s['CER_in_shadow']:9.2f}% "
              f"{100 * s['CER_lit']:6.2f}% {100 * s['WER']:6.2f}%   by page "
              + " / ".join(f"{100 * v:.1f}" for v in s["CER_by_page"].values()))
    stats(rows)


if __name__ == "__main__":
    main()
