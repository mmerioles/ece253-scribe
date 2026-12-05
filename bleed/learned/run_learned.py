"""Front-only learned branch: binarise every bleed front and score it with the shared TrOCR.

    uv run bleed/learned/run_learned.py --ocr
    uv run bleed/learned/run_learned.py --variants degan_bleed --sheets sheet04 sheet08 --ocr

Variants (none reads back.jpg, truth.txt or the line boxes during restoration):
  input           the photo as taken (same crops as `main.py bleed`)
  otsu, sauvola   threshold-only controls: what binarising alone buys
  degan_official  DE-GAN with the authors' binarisation weights and 0.95 threshold
  degan_bleed     DE-GAN fine-tuned on synthetic bleed (train.py); threshold from synthetic validation
  degan_bleed_despeckled  the same output with ink specks under 20 px removed

Images go to bleed/outputs/learned/<variant>/sheetNN/front-NN.png at a 2000 px long
side, keeping the aspect ratio so the fractional line boxes still apply.
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from degan import OFFICIAL_THRESHOLD, WEIGHTS, binarize, enhance, load_generator
from main import MODEL, REVISION, evaluate, normalize, read_inputs

LONG_SIDE = 2000
OUTPUT = ROOT / 'bleed/outputs/learned'
VARIANTS = ['input', 'otsu', 'sauvola', 'degan_official', 'degan_bleed', 'degan_bleed_despeckled']
SPECK_AREA = 20  # px at the working resolution; chosen on the development sheets
CLASSICAL = ROOT / 'bleed/results/classic/summary.json'
# Sheets whose outputs were looked at while the synthetic generator was designed.
DEVELOPMENT_SHEETS = ['sheet04', 'sheet08']


def load_gray(path, long_side=LONG_SIDE):
    """EXIF-oriented grayscale float image in [0, 1], resized to the working resolution."""
    image = ImageOps.exif_transpose(Image.open(path)).convert('L')
    scale = long_side / max(image.size)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return np.asarray(image, np.float32) / 255


def otsu(gray):
    return cv2.threshold((gray * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def sauvola(gray, window=51, k=0.2, r=0.5):
    """Sauvola & Pietikainen (2000): T = m * (1 + k * (s / R - 1)); standard k and R."""
    mean = cv2.boxFilter(gray, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    square = cv2.boxFilter(gray * gray, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(square - mean * mean, 0))
    return (gray > mean * (1 + k * (std / r - 1))).astype(np.uint8) * 255


def despeckle(binary, area=SPECK_AREA):
    """Remove 8-connected ink components smaller than `area` pixels."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((binary == 0).astype(np.uint8), connectivity=8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= area)
    return np.where(np.isin(labels, keep[keep > 0]), 0, 255).astype(np.uint8)


class Restorer:
    def __init__(self, bleed_weights):
        self.bleed_weights = bleed_weights
        self.models = {}

    def model(self, name):
        if name not in self.models:
            path = WEIGHTS / 'degan_official_binarization.pt' if name == 'degan_official' else self.bleed_weights
            if not path.exists():
                raise FileNotFoundError(f'{path} is missing; see bleed/learned/README.md')
            threshold = OFFICIAL_THRESHOLD
            if name == 'degan_bleed':
                import torch
                threshold = torch.load(path, map_location='cpu', weights_only=True)['threshold']
            self.models[name] = load_generator(path), threshold
        return self.models[name]

    def __call__(self, name, gray):
        if name == 'otsu':
            return otsu(gray)
        if name == 'sauvola':
            return sauvola(gray)
        if name == 'degan_bleed_despeckled':
            return despeckle(self('degan_bleed', gray))
        generator, threshold = self.model(name)
        return binarize(enhance(generator, gray), threshold)


def pooled(rows):
    """Corpus CER/WER over line lists, as main.py does for a set."""
    from jiwer import cer, wer

    refs = [normalize(r) for row in rows for r in row['references']]
    preds = [normalize(p) for row in rows for p in row['predictions']]
    return {'captures': len(rows), 'line_count': len(refs), 'normalized_cer': cer(refs, preds),
            'normalized_wer': wer(refs, preds), 'exact_lines': sum(a == b for a, b in zip(refs, preds))}


def classical_reference(captures):
    """Pooled CER of the saved paired-method run on the given captures (CER x reference length)."""
    if not CLASSICAL.exists():
        return {}
    saved = {item['capture']: item['metrics'] for item in json.loads(CLASSICAL.read_text(encoding='utf-8'))['per_capture']}
    keep = [c for c in captures if c in saved]
    lengths = {c: sum(len(normalize(r)) for r in read_inputs(ROOT / 'bleed/inputs' / f'{c}.jpg')[0]) for c in keep}
    total = sum(lengths.values())
    return {name: {'captures': len(keep), 'normalized_cer': sum(saved[c][name]['normalized_cer'] * lengths[c] for c in keep) / total}
            for name in ['input', 'rowley_brooke', 'minimal']} if total else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    parser.add_argument('--sheets', nargs='+', help='e.g. sheet04 sheet08 (default: all)')
    parser.add_argument('--ocr', action='store_true', help='score with TrOCR (loads the model once)')
    parser.add_argument('--weights', type=Path, default=WEIGHTS / 'degan_bleed.pt', help='fine-tuned generator')
    parser.add_argument('--tag', help='store degan_bleed* results under this name (to compare checkpoints)')
    parser.add_argument('--redo', action='store_true', help='recompute images and OCR that already exist')
    args = parser.parse_args()

    fronts = sorted((ROOT / 'bleed/inputs').glob('sheet*/front-*.jpg'))
    if args.sheets:
        fronts = [f for f in fronts if f.parent.name in args.sheets]
    restore = Restorer(args.weights)
    label = {v: (v.replace('degan_bleed', args.tag) if args.tag and v.startswith('degan_bleed') else v) for v in args.variants}

    seconds = {v: [] for v in args.variants}
    for front in fronts:
        key = f'{front.parent.name}/{front.stem}'
        gray = None
        for variant in args.variants:
            target = OUTPUT / label[variant] / f'{key}.png'
            if variant == 'input' or (target.exists() and not args.redo):
                continue
            gray = load_gray(front) if gray is None else gray
            start = time.time()
            image = restore(variant, gray)
            seconds[variant].append(time.time() - start)
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(target)
        print(f'restored {key}', flush=True)

    report = {'long_side': LONG_SIDE, 'model': MODEL, 'revision': REVISION, 'weights': str(args.weights.name),
              'development_sheets': DEVELOPMENT_SHEETS,
              'mean_restore_seconds': {label[v]: float(np.mean(s)) for v, s in seconds.items() if s}}
    if args.ocr:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        torch.set_num_threads(4)
        processor = TrOCRProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval()
        rows = {label[v]: [] for v in args.variants}
        for front in fronts:
            key = f'{front.parent.name}/{front.stem}'
            refs, boxes = read_inputs(front)
            for variant in args.variants:
                name = label[variant]
                image = front if variant == 'input' else OUTPUT / name / f'{key}.png'
                directory = OUTPUT / 'ocr' / name / key
                if (directory / 'predictions.txt').exists() and not args.redo:
                    preds = (directory / 'predictions.txt').read_text(encoding='utf-8').splitlines()
                    preds += [''] * (len(refs) - len(preds))
                else:
                    with contextlib.redirect_stdout(io.StringIO()):
                        _, preds = evaluate(image, refs, boxes, processor, model, directory)
                rows[name].append({'capture': key, 'references': refs, 'predictions': preds})
            print(f'scored {key}: ' + '  '.join(f"{n} {pooled([r[-1]])['normalized_cer']:.0%}" for n, r in rows.items()), flush=True)

        groups = {
            'all': lambda c: True,
            'classical_processed_28': lambda c: not c.startswith('sheet05/'),
            'sheet05': lambda c: c.startswith('sheet05/'),
            'excluding_development_sheets': lambda c: c.split('/')[0] not in DEVELOPMENT_SHEETS + ['sheet05'],
        }
        report['scores'] = {g: {n: pooled([r for r in items if keep(r['capture'])]) for n, items in rows.items()
                                if any(keep(r['capture']) for r in items)} for g, keep in groups.items()}
        report['per_capture'] = {n: {r['capture']: pooled([r])['normalized_cer'] for r in items} for n, items in rows.items()}
        report['per_sheet'] = {n: {s: pooled([r for r in items if r['capture'].startswith(s)])['normalized_cer']
                                   for s in sorted({r['capture'].split('/')[0] for r in items})} for n, items in rows.items()}
        captures = [f'{f.parent.name}/{f.stem}' for f in fronts]
        report['classical_reference'] = {
            'source': str(CLASSICAL.relative_to(ROOT)),
            'classical_processed_28': classical_reference(captures),
            'excluding_development_sheets': classical_reference([c for c in captures if c.split('/')[0] not in DEVELOPMENT_SHEETS]),
        }
        for group, scores in report['scores'].items():
            print(f'\n{group}')
            for name, score in scores.items():
                print(f"  {name:16} CER {score['normalized_cer']:7.2%}  WER {score['normalized_wer']:7.2%}  "
                      f"exact {score['exact_lines']}/{score['line_count']}")
    suffix = '' if not (args.sheets or args.tag or set(args.variants) != set(VARIANTS)) else '-partial'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f'summary{suffix}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"\nWrote {OUTPUT / f'summary{suffix}.json'}")


if __name__ == '__main__':
    main()
