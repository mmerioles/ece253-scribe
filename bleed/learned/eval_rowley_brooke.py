"""Foreground F-measure on the Rowley-Brooke bleed-through database (proposal ref. [17]).

    uv run bleed/learned/eval_rowley_brooke.py

Each of the 50 grayscale manuscript crops (25 registered recto/verso pairs) is
binarised from that side alone at native resolution and compared with its manual
foreground mask. The database is evaluation-only: nothing is trained or tuned on it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_learned import OUTPUT, VARIANTS, Restorer
from degan import WEIGHTS
from synth import RAW
from train import f_measure


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', type=Path, default=WEIGHTS / 'degan_bleed.pt')
    parser.add_argument('--save-examples', type=int, default=2, help='write this many side-by-side images')
    args = parser.parse_args()
    truths = sorted(RAW.glob('x_BleedThroughDatabase/*/*.gt.tif'))
    if not truths:
        raise SystemExit(f'No database under {RAW}; run bleed/learned/get_data.py')
    restore = Restorer(args.weights)
    variants = [v for v in VARIANTS[1:] if v != 'degan_bleed_despeckled']  # speck size is tuned to our photos
    per_image = {v: {} for v in variants}
    out = OUTPUT / 'rowley-brooke'
    out.mkdir(parents=True, exist_ok=True)
    for index, truth in enumerate(truths):
        name = truth.name[:-len('.gt.tif')]
        gray = np.asarray(Image.open(truth.with_name(name + '.tif')).convert('L'), np.float32) / 255
        ink = np.asarray(Image.open(truth).convert('L')) < 128
        panels = [(gray * 255).astype(np.uint8), np.where(ink, 0, 255).astype(np.uint8)]
        for variant in variants:
            result = restore(variant, gray)
            f, precision, recall = f_measure(result < 128, ink)
            per_image[variant][name] = {'f': f, 'precision': precision, 'recall': recall}
            panels.append(result)
        if index < args.save_examples:
            Image.fromarray(np.vstack([p[:400, :1400] for p in panels])).save(out / f'{name}.png')
        print(name, '  '.join(f"{v} {per_image[v][name]['f']:.3f}" for v in variants), flush=True)
    summary = {v: {k: float(np.mean([m[k] for m in per_image[v].values()])) for k in ('f', 'precision', 'recall')} for v in variants}
    report = {'images': len(truths), 'resolution': 'native', 'mean': summary, 'per_image': per_image,
              'example_rows': ['input', 'ground truth'] + variants}
    (out / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nMean over {len(truths)} images')
    for variant, m in summary.items():
        print(f"  {variant:16} F {m['f']:.2%}  precision {m['precision']:.2%}  recall {m['recall']:.2%}")


if __name__ == '__main__':
    main()
