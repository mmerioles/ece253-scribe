"""Score the multi-artifact pipelines and draw the step-by-step figures for the README.

    uv run pipeline.py                       # first: makes multi/outputs/
    uv run multi/report.py                   # every set
    uv run multi/report.py bleed-shadow      # one set

Needs <photo>.txt (one line of text per row) and <photo>.boxes.json next to each photo.
Writes multi/results/summary.json, tables.md and steps-<set>-<photo>.jpg.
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
ROWS = 4  # orders per figure: the best three and the worst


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


def cached_read(image: Path, refs, boxes, ocr, cache: dict) -> list[str]:
    """read(), remembered per file so a rerun only reads new images."""
    key = f'{image.relative_to(ROOT)}:{image.stat().st_mtime_ns}'
    if key not in cache:
        cache[key] = read(image, refs, boxes, ocr)
    return cache[key]


def score_outputs(ocr, sets) -> dict:
    """Error rate of the input photos and of every order, per set, counted in lines of text.

    'cer' uses every line an order processed. 'cer_common' uses only the lines that every
    order of the set processed, so orders can be compared like with like."""
    from pipeline import orders

    summary = {}
    for name in sets:
        names = orders[name]
        cache_file = ROOT / f'multi/outputs/ocr-cache-{name}.json'
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        folder = ROOT / 'multi/inputs' / name
        photos = [p for p in sorted(folder.glob('*.jpg')) if not p.stem.endswith('-back')]
        scored = [p for p in photos if p.with_suffix('.boxes.json').exists()]
        rows = {'input': {p: p for p in scored}}
        for order in names:
            found = {p: ROOT / 'multi/outputs' / name / order / f'{p.stem}.png' for p in scored}
            found = {p: image for p, image in found.items() if image.exists()}
            if found:
                rows[order] = found
        common = [p for p in scored if all(p in found for found in rows.values())]
        result = {'lines_captured': 10 * len(photos), 'lines_with_reference': 10 * len(scored),
                  'lines_common': 10 * len(common), 'orders': {}}
        for order, found in rows.items():
            texts = {p: (read_inputs(p)[0], cached_read(image, *read_inputs(p), ocr, cache)) for p, image in found.items()}
            cache_file.write_text(json.dumps(cache))

            def pooled(group):
                return error([r for p in group for r in texts[p][0]], [t for p in group for t in texts[p][1]])

            result['orders'][order] = {'lines': 10 * len(found), 'cer': pooled(found),
                                       'cer_common': pooled(common) if common else None,
                                       'per_photo': {p.stem: pooled([p]) for p in found}}
            print(f"{name:18} {order:38} {10 * len(found):4} lines  CER {pooled(found):6.1%}"
                  + (f"   on the {10 * len(common)} common lines {pooled(common):6.1%}" if common else ''), flush=True)
        summary[name] = result
    return summary


def step_label(step: str) -> str:
    """'de-blur-learned' -> 'de-blur (learned)'."""
    name, method = step.rsplit('-', 1)
    return f'{name} ({method})'


def order_label(order: str) -> str:
    """'de-shadow-classical_de-blur-learned' -> 'de-shadow (classical), de-blur (learned)'."""
    return ', '.join(step_label(step) for step in order.split('_'))


def write_tables(summary: dict) -> None:
    """Markdown table per set: every order, lowest error first."""
    text = []
    for name, result in summary.items():
        text += [f'### {name}', '', '| Pipeline order | Lines | CER |', '| --- | ---: | ---: |']
        rows = sorted(result['orders'].items(), key=lambda item: (item[0] != 'input', item[1]['cer']))
        for order, score in rows:
            label = 'No processing' if order == 'input' else order_label(order)
            text.append(f"| {label} | {score['lines']} | {score['cer']:.1%} |")
        text.append('')
    (RESULTS / 'tables.md').write_text('\n'.join(text))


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


def draw_steps(ocr, summary: dict) -> None:
    """One figure per set, on the photo that improved most: each row is an order, each tile a step with its error rate."""
    from pipeline import load, removers, steps_of

    for folder, result in summary.items():
        ranked = sorted((o for o in result['orders'] if o != 'input'), key=lambda o: result['orders'][o]['cer'])
        chosen = ranked[:ROWS - 1] + ranked[-1:]
        # Show the clearest success: among the photos the artifacts hurt most (the worse half
        # before processing), the one the best order reads best afterwards.
        before, after = result['orders']['input']['per_photo'], result['orders'][ranked[0]]['per_photo']
        hard = sorted(after, key=lambda name: -before[name])[:max(1, len(after) // 2)]
        stem = min(hard, key=lambda name: after[name])
        photo = ROOT / 'multi/inputs' / folder / f'{stem}.jpg'
        refs, boxes = read_inputs(photo)
        front = load(photo)
        back_path = photo.with_name(photo.stem + '-back.jpg')
        back = load(back_path) if back_path.exists() else None
        first = tile(front, 'input', error(refs, read(front, refs, boxes, ocr)))
        rows, done = [], {}
        for order in map(steps_of, chosen):
            image, tiles = front, [first]
            try:
                for i, step in enumerate(order):
                    key = tuple(order[:i + 1])
                    if key not in done:  # a step sequence shared with an earlier row is reused
                        image = removers[step].filter(image, back)
                        done[key] = (image, tile(image, step_label(step), error(refs, read(image, refs, boxes, ocr))))
                    image = done[key][0]
                    tiles.append(done[key][1])
            except Exception as problem:
                print(f'{photo.stem} {order}: failed at {step} ({problem})')
                continue
            tiles += [np.full_like(first, 255)] * (4 - len(tiles))
            gap = np.full((first.shape[0], 10, 3), 255, np.uint8)
            rows += [np.hstack([x for t in tiles for x in (t, gap)][:-1]), np.full((14, 4 * 420 + 30, 3), 255, np.uint8)]
        if rows:
            Image.fromarray(np.vstack(rows[:-1])).save(RESULTS / f'steps-{folder}.jpg', quality=85)
            print(f'wrote steps-{folder}.jpg ({photo.stem})', flush=True)


if __name__ == '__main__':
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    torch.set_num_threads(4)
    ocr = (TrOCRProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False),
           VisionEncoderDecoderModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval())
    from pipeline import orders

    RESULTS.mkdir(parents=True, exist_ok=True)
    scored = score_outputs(ocr, sys.argv[1:] or list(orders))
    file = RESULTS / 'summary.json'
    summary = {**(json.loads(file.read_text()) if file.exists() else {}), **scored}
    summary = {name: summary[name] for name in orders if name in summary}
    file.write_text(json.dumps(summary, indent=2))
    write_tables(summary)
    draw_steps(ocr, scored)
