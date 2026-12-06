"""Group the per-image OCR results of `main.py blur` by blur condition and method.

Reads every `blur/outputs/<photo>/comparison.csv` written by `main.py` (one
row per line: reference, prediction), pools the lines of all photos that share
a condition (clean / blur_motion_mild / blur_motion_severe / blur_defocus_moderate)
and a method suffix (none / `__ctrl` resized control / `__l0` restored), and
prints corpus-level CER / WER (total edits over total reference characters,
same convention as main.py's summary) as a Markdown table ready for the slides.

    uv run blur/summarize_by_condition.py            # table on stdout
    uv run blur/summarize_by_condition.py --csv blur/outputs/by_condition.csv
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

try:
    from jiwer import cer, wer
except ImportError:  # same corpus-level definition as jiwer: total edits / total reference length
    def _lev(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    def cer(refs, preds):
        return sum(_lev(r, p) for r, p in zip(refs, preds)) / max(sum(len(r) for r in refs), 1)

    def wer(refs, preds):
        return sum(_lev(r.split(), p.split()) for r, p in zip(refs, preds)) / max(sum(len(r.split()) for r in refs), 1)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from main import normalize  # noqa: E402  (same normalization as the shared evaluator)
except ImportError:  # main.py pulls in torch/jiwer; keep this script usable without them
    import unicodedata

    def normalize(text):
        text = unicodedata.normalize("NFKC", text).casefold()
        text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
        return " ".join(text.split())

NAME = re.compile(r"^(?P<writer>[a-z]+)_(?P<page>p\d+)_(?P<cond>[a-z_]+?)(?:__(?P<method>[a-z0-9]+))?$")
COND_ORDER = ["clean", "blur_motion_mild", "blur_motion_severe", "blur_defocus_moderate"]
METHOD_ORDER = ["none", "ctrl", "cn", "cnf", "l0", "l0v2", "l0v2f", "nafnet0", "nafnet", "routed"]
METHOD_LABEL = {"none": "original photo", "ctrl": "resized control", "cn": "contrast-stretch only",
                "cnf": "flatten + contrast-stretch only",
                "l0": "L0 blind deblur (v1)", "l0v2": "L0 blind deblur v2 (pencil fix)",
                "l0v2f": "L0 blind deblur v2 + illumination flattening",
                "nafnet0": "NAFNet (GoPro weights, zero-shot)", "nafnet": "NAFNet (fine-tuned)",
                "routed": "routed by ink (pen: NAFNet, pencil: L0 v2) = BlurRemover"}
SEVERITY_ORDER = ["clean", "light", "moderate", "heavy", "unlabelled"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parent / "outputs")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--strict", action="store_true", help="use raw text instead of normalized")
    ap.add_argument("--severity", type=Path, default=None,
                    help="blur/severity.csv from relabel_severity.py: group rows by MEASURED severity "
                         "(light / moderate / heavy) instead of the shutter-setting condition")
    ap.add_argument("--split-instrument", action="store_true",
                    help="also split pen (p01-p07) vs pencil (p08-p10) pages")
    ap.add_argument("--routed", action="store_true",
                    help="add the 'routed' method: NAFNet rows for pen pages + L0 v2 rows for pencil pages "
                         "(what blur/removers.py BlurRemover does, by measured ink contrast)")
    args = ap.parse_args()
    measured = {}
    if args.severity:
        with args.severity.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                measured[(row["page"], row["condition"])] = row["measured"]
    PENCIL = {"p08", "p09", "p10"}

    groups: dict[tuple[str, str], tuple[list[str], list[str], set[str]]] = defaultdict(lambda: ([], [], set()))
    for comp in sorted(args.outputs.glob("*/comparison.csv")):
        m = NAME.match(comp.parent.name)
        if not m:
            continue
        cond, method = m.group("cond"), m.group("method") or "none"
        page = m.group("page")
        if args.severity and cond != "clean":
            cond = measured.get((page, cond), "unlabelled")
        if args.split_instrument:
            cond = f"{cond} / {'pencil' if page in PENCIL else 'pen'}"
        targets = [(cond, method)]
        if args.routed and method == ("l0v2" if page in PENCIL else "nafnet"):
            targets.append((cond, "routed"))
        rows_ = []
        with comp.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                r, p = row["reference"], row["prediction"]
                if not args.strict:
                    r, p = normalize(r), normalize(p)
                rows_.append((r, p))
        for key in targets:
            refs, preds, pages = groups[key]
            refs.extend(r for r, _ in rows_)
            preds.extend(p for _, p in rows_)
            pages.add(page)

    rows = []
    base_order = SEVERITY_ORDER if args.severity else COND_ORDER
    conds = sorted({c for c, _ in groups}, key=lambda c: (next((i for i, b in enumerate(base_order) if c.startswith(b)), 99), c))
    for cond in conds:
        for method in METHOD_ORDER:
            if (cond, method) not in groups:
                continue
            refs, preds, pages = groups[(cond, method)]
            rows.append(dict(condition=cond, method=METHOD_LABEL.get(method, method), pages=len(pages),
                             lines=len(refs), cer=cer(refs, preds), wer=wer(refs, preds),
                             exact_lines=sum(a == b for a, b in zip(refs, preds))))
    if not rows:
        print(f"no comparison.csv under {args.outputs}; run `uv run main.py blur` first")
        return 1

    print("| condition | method | pages | lines | CER | WER | exact lines |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['condition']} | {r['method']} | {r['pages']} | {r['lines']} | "
              f"{r['cer']:.1%} | {r['wer']:.1%} | {r['exact_lines']}/{r['lines']} |")
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
