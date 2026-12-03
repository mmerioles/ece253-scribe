"""Cut sharp text-line crops out of our own CLEAN photos (using the line boxes)
so they can join the synthetic-blur training set next to IAM lines.

Each crop is contrast-normalised the same way the restoration pipeline
normalises its input (paper -> 1, ink -> 0 by robust percentiles of the crop),
converted to RGB and saved as PNG. With 7 clean pages this gives ~70 lines --
far too few to train on alone, but they carry our paper/pen/pencil statistics.

IMPORTANT (no leakage): pages used for evaluation must not be used for
training. By default the pages listed in ``--holdout`` are skipped; keep that
list equal to whatever the OCR evaluation reports on.

    python blur/learned/export_lines_from_photos.py --inputs blur/inputs --out data/own_lines --holdout p01 p02 p03 p06 p07 p09 p10
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

NAME = re.compile(r"^(?P<writer>[a-z]+)_(?P<page>p\d+)_clean$")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout", nargs="*", default=[], help="page ids to skip (evaluation pages)")
    ap.add_argument("--height", type=int, default=96,
                    help="resize crops to this height (keeps aspect). 96 px matches the line-box height of our "
                         "photos at the 1400-px working resolution used by restore_with_nafnet.py (55-110 px)")
    ap.add_argument("--pad", type=float, default=0.15, help="extra margin around the box, fraction of box height")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(args.inputs.glob("*_clean.*")):
        m = NAME.match(p.stem)
        if not m or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if m.group("page") in args.holdout:
            continue
        boxes = json.loads(p.with_suffix(".boxes.json").read_text())
        img = ImageOps.exif_transpose(Image.open(p)).convert("L")
        W, H = img.size
        for i, (l, t, r, b) in enumerate(boxes, 1):
            mh = args.pad * (b - t) * H
            crop = img.crop((int(l * W - mh), int(t * H - mh), int(r * W + mh), int(b * H + mh)))
            a = np.asarray(crop, dtype=np.float32)
            paper, ink = np.percentile(a, 70), np.percentile(a, 3)
            a = np.clip((a - ink) / max(paper - ink, 1.0), 0, 1)
            out = Image.fromarray((a * 255).astype(np.uint8)).convert("RGB")
            out = out.resize((max(16, round(out.width * args.height / out.height)), args.height), Image.LANCZOS)
            out.save(args.out / f"{p.stem}_line{i:02d}.png")
            n += 1
    print(f"wrote {n} line crops to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
