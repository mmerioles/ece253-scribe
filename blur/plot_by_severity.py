"""Bar chart of corpus CER by MEASURED blur severity x method (pen / pencil
panels) from the CSVs written by `summarize_by_condition.py`.

    uv run blur/summarize_by_condition.py --severity blur/severity.csv --split-instrument --csv blur/outputs/by_severity_instrument.csv
    uv run blur/plot_by_severity.py --csv blur/outputs/by_severity_instrument.csv --out blur/outputs/fig_cer_by_severity.png

Needs matplotlib (`uv run --with matplotlib blur/plot_by_severity.py ...` if it
is not in the environment). Methods shown: original photo, contrast-stretch
only, L0 v1, L0 v2, NAFNet -- whichever exist in the CSV.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

METHODS = ["original photo", "contrast-stretch only", "flatten + contrast-stretch only", "L0 blind deblur (v1)",
           "L0 blind deblur v2 (pencil fix)", "L0 blind deblur v2 + illumination flattening",
           "NAFNet (GoPro weights, zero-shot)", "NAFNet (fine-tuned)"]
SHORT = {"original photo": "photo", "contrast-stretch only": "contrast only", "flatten + contrast-stretch only": "flat+contrast",
         "L0 blind deblur (v1)": "L0 v1", "L0 blind deblur v2 (pencil fix)": "L0 v2",
         "L0 blind deblur v2 + illumination flattening": "L0 v2 flat",
         "NAFNet (GoPro weights, zero-shot)": "NAFNet 0-shot", "NAFNet (fine-tuned)": "NAFNet ft"}
SEV = ["light", "moderate", "heavy"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metric", default="cer", choices=["cer", "wer"])
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = defaultdict(dict)  # (instrument) -> {(sev, method): value}
    pages = {}
    with args.csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cond = r["condition"]
            if " / " in cond:
                sev, inst = cond.split(" / ")
            else:
                sev, inst = cond, "all"
            if sev not in SEV:
                continue
            data[inst][(sev, r["method"])] = float(r[args.metric]) * 100
            pages[(inst, sev)] = (int(r["pages"]), int(r["lines"]))
    insts = [i for i in ("pen", "pencil", "all") if i in data]
    methods = [m for m in METHODS if any((s, m) in data[i] for i in insts for s in SEV)]
    palette = {"original photo": "#9e9e9e", "contrast-stretch only": "#cfd8dc", "flatten + contrast-stretch only": "#b0bec5",
               "L0 blind deblur (v1)": "#90caf9", "L0 blind deblur v2 (pencil fix)": "#1565c0",
               "L0 blind deblur v2 + illumination flattening": "#0d47a1",
               "NAFNet (GoPro weights, zero-shot)": "#ffb74d", "NAFNet (fine-tuned)": "#ef6c00"}
    colors = [palette.get(m, "#616161") for m in methods]

    fig, axes = plt.subplots(1, len(insts), figsize=(5.2 * len(insts), 3.6), sharey=True)
    axes = [axes] if len(insts) == 1 else list(axes)
    w = 0.8 / len(methods)
    for ax, inst in zip(axes, insts):
        for j, m in enumerate(methods):
            xs, ys = [], []
            for i, s in enumerate(SEV):
                v = data[inst].get((s, m))
                if v is not None:
                    xs.append(i + (j - (len(methods) - 1) / 2) * w)
                    ys.append(v)
            bars = ax.bar(xs, ys, width=w, color=colors[j], label=SHORT.get(m, m))
            for b, v in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(SEV)))
        ax.set_xticklabels([f"{s}\n({pages.get((inst, s), (0, 0))[1]} lines)" for s in SEV])
        ax.set_title(f"{inst} pages" if inst != "all" else "all pages")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"{args.metric.upper()} (%)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("TrOCR error by measured blur severity (kernel radius: light <4 px, moderate 4-8, heavy >=8)", fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
