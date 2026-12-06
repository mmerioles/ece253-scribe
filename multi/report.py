"""Score the multi-artifact pipelines and draw the step-by-step figures for the README.

    uv run pipeline.py          # first: makes multi/outputs/
    uv run multi/report.py

Needs <photo>.txt (one line of text per row) and <photo>.boxes.json next to each photo.
Writes multi/results/summary.json and multi/results/steps-<set>-<photo>.jpg.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from jiwer import cer
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import MODEL, REVISION, evaluate, normalize, read_inputs  # noqa: E402

RESULTS = ROOT / 'multi/results'
# Photos and orders drawn step by step.
FIGURES = {
    'shadow-blur': (['IMG_5486', 'IMG_5514'],
                    [['de-shadow', 'de-blur'], ['de-blur', 'de-shadow'], ['de-shadow', 'de-blur', 'de-bleed-learned']]),
    'bleed-blur': (['20261205_195925', '20261205_200016'],
                   [['de-bleed', 'de-blur'], ['de-bleed-learned', 'de-blur'], ['de-blur', 'de-bleed-learned']]),
}


def read(image, refs, boxes, ocr) -> list[str]:
    """TrOCR text for each line box of an image (array or path)."""
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        if not isinstance(image, Path):
            Image.fromarray(image).save(Path(folder) / 'image.png')
            image = Path(folder) / 'image.png'
        return evaluate(image, refs, boxes, *ocr, Path(folder) / 'crops')[1]


def error(refs, preds) -> float:
    """Character error rate, ignoring case and punctuation."""
    return cer([normalize(r) for r in refs], [normalize(p) for p in preds])


def score_outputs(ocr) -> dict:
    """Error rate of the input photos and of every finished pipeline, per set."""
    summary = {}
    for folder in sorted((ROOT / 'multi/inputs').iterdir()):
        photos = [p for p in sorted(folder.glob('*.jpg')) if p.with_suffix('.txt').exists()]
        if not photos:
            continue
        rows = {'input': [(p, p) for p in photos]}
        for pipeline in sorted((ROOT / 'multi/outputs' / folder.name).glob('*/')):
            rows[pipeline.name] = [(p, pipeline / f'{p.stem}.png') for p in photos if (pipeline / f'{p.stem}.png').exists()]
        summary[folder.name] = {}
        for name, pairs in rows.items():
            refs, preds = [], []
            for photo, image in pairs:
                r, boxes = read_inputs(photo)
                refs += r
                preds += read(image, r, boxes, ocr)
            summary[folder.name][name] = {'photos': len(pairs), 'cer': error(refs, preds)}
            print(f"{folder.name:12} {name:36} {len(pairs):2} photos  CER {summary[folder.name][name]['cer']:.1%}", flush=True)
    return summary


def step_label(step: str, remover) -> str:
    """Name of a step and whether its classical or learned version ran."""
    if step == 'de-blur':  # routes by ink: NAFNet for pen, classical for pencil
        return 'de-blur (learned)' if remover.last_info['route'] == 'nafnet' else 'de-blur (classical)'
    return {'de-shadow': 'de-shadow (classical)', 'de-bleed': 'de-bleed (classical, back photo)',
            'de-bleed-learned': 'de-bleed (learned)'}[step]


def tile(image: np.ndarray, title: str, rate: float | None, size=(420, 400)) -> np.ndarray:
    """Top of the page with the step name and error rate above it."""
    font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 24)
    h, w = image.shape[:2]
    top = int(0.03 * h)
    crop = Image.fromarray(image[top:top + int(w * size[1] / size[0])]).resize(size, Image.LANCZOS)
    out = Image.new('RGB', (size[0], size[1] + 68), 'white')
    draw = ImageDraw.Draw(out)
    draw.text((6, 4), title, fill='black', font=font)
    if rate is not None:
        draw.text((6, 34), f'error {rate:.0%}', fill=(180, 0, 0), font=font)
    out.paste(crop, (0, 68))
    return np.asarray(out)


def draw_steps(ocr) -> None:
    """One figure per example photo: each row is an order, each tile a step with its error rate."""
    from pipeline import load, removers  # makes every remover once

    for folder, (photos, orders) in FIGURES.items():
        for stem in photos:
            photo = ROOT / 'multi/inputs' / folder / f'{stem}.jpg'
            if not photo.with_suffix('.txt').exists():
                continue
            refs, boxes = read_inputs(photo)
            front = load(photo)
            back_path = photo.with_name(stem + '-back.jpg')
            back = load(back_path) if back_path.exists() else None
            first = tile(front, 'input', error(refs, read(front, refs, boxes, ocr)))
            rows = []
            for order in orders:
                if any(removers[s] is None for s in order) or ('de-bleed' in order and back is None):
                    continue
                image, tiles = front, [first]
                try:
                    for step in order:
                        image = removers[step].filter(image, back)
                        tiles.append(tile(image, step_label(step, removers[step]), error(refs, read(image, refs, boxes, ocr))))
                except Exception as problem:
                    print(f'{stem} {order}: failed at {step} ({problem})')
                    continue
                tiles += [np.full_like(first, 255)] * (4 - len(tiles))
                gap = np.full((first.shape[0], 10, 3), 255, np.uint8)
                rows += [np.hstack([x for t in tiles for x in (t, gap)][:-1]), np.full((14, 4 * 420 + 30, 3), 255, np.uint8)]
            if rows:
                RESULTS.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.vstack(rows[:-1])).save(RESULTS / f'steps-{folder}-{stem}.jpg', quality=85)
                print(f'wrote steps-{folder}-{stem}.jpg', flush=True)


if __name__ == '__main__':
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    torch.set_num_threads(4)
    ocr = (TrOCRProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False),
           VisionEncoderDecoderModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval())
    summary = score_outputs(ocr)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / 'summary.json').write_text(json.dumps(summary, indent=2))
    draw_steps(ocr)
