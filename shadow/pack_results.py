"""Every saved shadow result in one file, shadow/results.json, and the CSV/JSON files the code reads.

The code (experiments.py, score_bedsr.py, kligler_cer.py, make_figures.py, reproduce.ipynb) reads and writes plain
CSV/JSON files under results/ and learned/results/. Only results.json is in git; unpack it once after cloning
(reproduce.ipynb does this itself), and pack again after re-running a stage into those folders.

    python shadow/pack_results.py unpack   # results.json -> results/, learned/results/ (only missing files)
    python shadow/pack_results.py check    # do the files on disk equal results.json?
    python shadow/pack_results.py pack     # results/, learned/results/ -> results.json

In results.json a CSV is {"columns": [...], "rows": [[...], ...]} with every value kept as the CSV's own text, so
unpacking gives back the same bytes; a JSON file is stored as its content.
"""
import csv
import io
import json
import sys
from pathlib import Path

SHADOW = Path(__file__).resolve().parent
BUNDLE = SHADOW / "results.json"
FILES = [
    # classical, our 30 photos (classic/experiments.py)
    "results/baseline_lines.csv",       # raw-photo and scan TrOCR lines (main.py shadow; baseline stage)
    "results/line_labels.csv",          # line exposure labels (labels stage)
    "results/photo_labels.csv",         # photo labels (labels stage)
    "results/sweep.csv",                # every block size / k / Mod-2 setting on every photo (sweep): Fig. 2
    "results/selected_params.json",     # 5-fold CV choices, k = 1.5 (select)
    "results/image_metrics.csv",        # H, rho, stroke F per photo and condition (restore)
    "results/ocr_lines.csv",            # TrOCR per line, oracle boxes (ocr)
    "results/ocr_pages_e2e.csv",        # TrOCR per page, end to end (ocr)
    "results/e2e_diag.csv",             # line finder per page (ocr)
    "results/synth.csv",                # synthetic pages: PSNR/SSIM (synth)
    "results/condition_summary.csv",    # means per condition (stats)
    "results/stats.json",               # paired per-sheet tests (stats)
    # learned, our 30 photos (learned/score_bedsr.py, synth_bedsr.py)
    "learned/results/ft1/image_metrics.csv",
    "learned/results/ft1/ocr_lines.csv",
    "learned/results/ft1/ocr_pages_e2e.csv",
    "learned/results/ft1/e2e_diag.csv",
    "learned/results/ft1/condition_summary.csv",
    "learned/results/ft1/comparisons.json",
    "learned/results/ft1/synth.csv",
    "learned/results/ft1/synth_summary.json",
    "learned/results/v1/image_metrics.csv",       # published weights at full resolution (Fig. 4 panel)
    "learned/results/v1/ocr_lines.csv",
    "learned/results/v1/ocr_pages_e2e.csv",
    "learned/results/v1/e2e_diag.csv",
    # Kligler et al. test split
    "learned/results/kligler/kligler_metrics.csv",   # PSNR/SSIM per photo (kligler_score.py)
    "learned/results/kligler_cer/ocr_lines.csv",     # TrOCR per line (kligler_cer.py)
    "learned/results/kligler_cer/summary.json",
    "learned/results/kligler_cer/paired.json",
]


def read_file(path):
    if path.suffix == ".csv":
        with open(path, newline="") as f:
            columns, *rows = list(csv.reader(f))
        return {"columns": columns, "rows": rows}
    return json.loads(path.read_text())


def file_text(name, entry):
    if name.endswith(".csv"):
        buf = io.StringIO(newline="")
        w = csv.writer(buf)
        w.writerow(entry["columns"])
        w.writerows(entry["rows"])
        return buf.getvalue()
    return json.dumps(entry, indent=2) + "\n"


def pack():
    parts = []
    for name in FILES:
        e = read_file(SHADOW / name)
        if name.endswith(".csv"):
            rows = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in e["rows"])
            body = '{"columns": ' + json.dumps(e["columns"]) + ', "rows": [\n' + rows + "\n]}"
        else:
            body = json.dumps(e, indent=1, ensure_ascii=False)
        parts.append(json.dumps(name) + ": " + body)
    BUNDLE.write_text("{\n" + ",\n".join(parts) + "\n}\n", encoding="utf-8")
    assert list(json.loads(BUNDLE.read_text(encoding="utf-8"))) == FILES
    print(f"packed {len(FILES)} files -> {BUNDLE.relative_to(SHADOW.parent)}")


def bundle():
    return json.loads(BUNDLE.read_text(encoding="utf-8"))


def unpack(force=False):
    """Write every file of results.json that is missing; an existing file is kept (and reported if it differs)."""
    wrote, differ = 0, []
    for name, entry in bundle().items():
        path = SHADOW / name
        if path.exists() and not force:
            if read_file(path) != entry:
                differ.append(name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write(file_text(name, entry))
        wrote += 1
    print(f"unpacked {wrote} of {len(FILES)} files from results.json"
          + (f"; kept {len(differ)} that differ from it: {differ}" if differ else ""))
    return differ


def check():
    differ = [n for n, e in bundle().items() if not (SHADOW / n).exists() or read_file(SHADOW / n) != e]
    print("all files equal results.json" if not differ else f"differ or missing: {differ}")
    return not differ


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "pack":
        pack()
    elif cmd == "unpack":
        unpack(force="--force" in sys.argv)
    elif cmd == "check":
        sys.exit(0 if check() else 1)
    else:
        sys.exit(__doc__)
