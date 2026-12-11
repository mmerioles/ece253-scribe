"""Multi-artifact pipeline: chain the artifact removers in every order and method combination.

    uv run pipeline.py                          # every photo in multi/inputs/<set>/
    uv run pipeline.py multi/inputs/shadow-blur/IMG_5486.jpg

Results are saved in multi/outputs/<set>/<order>/<photo name>.png.
The reverse side for the classical de-bleed is bleed/inputs/sheetNN/back.jpg of the sheet with the
same text as <photo name>.txt; without a match, <photo name>-back.jpg next to the photo is used.
"""
import sys
import time
from itertools import permutations, product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from artifact_remover import HEIGHT, WIDTH
from bleed.removers import ClassicBleedRemover, LearnedBleedRemover
from blur.removers import ClassicBlurRemover, LearnedBlurRemover
from shadow.removers import ClassicShadowRemover, LearnedShadowRemover

ROOT = Path(__file__).resolve().parent


class PretrainedShadowRemover(LearnedShadowRemover):
    """BEDSR-Net with the authors' published weights, used when the fine-tuned ones are not installed."""

    def __init__(self) -> None:
        import run_bedsr
        import torch
        self.rb, self.mode = run_bedsr, 'ratio'
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        run_bedsr.verify_files(run_bedsr.DEFAULT_BEDSR, pretrained=True)
        self.benet, self.gen = run_bedsr.build_models(run_bedsr.DEFAULT_BEDSR, self.device, None)


def load(path: Path) -> np.ndarray:
    """Photo as a uint8 RGB array, resized to (HEIGHT, WIDTH, 3)."""
    image = np.array(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


def back_of(photo: Path) -> np.ndarray | None:
    """Reverse side of a photo's sheet, or None.

    The multi-artifact photos are of the same ten sheets as bleed/inputs, so the clean back photo
    of the sheet with the same text is used. Otherwise the back photo taken with the photo."""
    text = photo.with_suffix('.txt')
    if text.exists():
        for truth in sorted((ROOT / 'bleed/inputs').glob('sheet*/truth.txt')):
            if truth.read_text().split() == text.read_text().split() and (truth.parent / 'back.jpg').exists():
                return load(truth.parent / 'back.jpg')
    own = photo.with_name(photo.stem + '-back.jpg')
    return load(own) if own.exists() else None


def make(name: str, *remover_classes):
    """Make one remover (this loads its weights), trying each class in turn. None if none can be set up."""
    for remover_class in remover_classes:
        try:
            remover = remover_class()
            print(f'ready:   {name} ({remover_class.__name__})')
            return remover
        except (Exception, SystemExit) as error:
            print(f'MISSING: {name} ({remover_class.__name__}: {str(error).splitlines()[0][:120]})')
    return None


# Make each remover once: a classical and a learned method for each artifact.
removers = {
    'de-shadow-classical': make('de-shadow-classical', ClassicShadowRemover),
    'de-shadow-learned': make('de-shadow-learned', LearnedShadowRemover, PretrainedShadowRemover),  # BEDSR-Net
    'de-blur-classical': make('de-blur-classical', ClassicBlurRemover),
    'de-blur-learned': make('de-blur-learned', LearnedBlurRemover),        # NAFNet
    'de-bleed-classical': make('de-bleed-classical', ClassicBleedRemover),  # needs the back photo
    'de-bleed-learned': make('de-bleed-learned', LearnedBleedRemover),      # DE-GAN
}

# Which artifacts each set of photos has.
artifacts = {
    'shadow-blur': ['shadow', 'blur'],
    'bleed-blur': ['bleed', 'blur'],
    'bleed-shadow': ['bleed', 'shadow'],
    'bleed-shadow-blur': ['bleed', 'shadow', 'blur'],
}


def all_orders(present: list[str]) -> list[str]:
    """Every order of the needed modules with every classical/learned choice, as 'first_second_third'."""
    names = []
    for order in permutations(present):
        for steps in product(*[[f'de-{a}-classical', f'de-{a}-learned'] for a in order]):
            names.append('_'.join(steps))
    return names


orders = {name: all_orders(present) for name, present in artifacts.items()}


def steps_of(order: str) -> list[str]:
    """'de-shadow-classical_de-blur-learned' -> ['de-shadow-classical', 'de-blur-learned']."""
    return order.split('_')


def main() -> None:
    inputs = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / 'multi/inputs').glob('*/*.jpg'))
    photos = [p for p in inputs if not p.stem.endswith('-back')]

    for photo in photos:
        front = load(photo)
        back = back_of(photo)

        done = {}  # result (or error) of each step sequence already run on this photo, shared between orders
        for name in orders.get(photo.parent.name, []):
            steps = steps_of(name)
            if any(removers[step] is None for step in steps):
                continue  # a remover in this order is missing
            if 'de-bleed-classical' in steps and back is None:
                continue  # no back photo
            output = ROOT / 'multi/outputs' / photo.parent.name / name / f'{photo.stem}.png'
            if output.exists():
                continue  # already done; delete the file to redo it
            start = time.time()
            image = front
            for i, step in enumerate(steps):
                key = tuple(steps[:i + 1])
                if key not in done:
                    try:
                        done[key] = removers[step].filter(image, back)
                    except Exception as error:
                        done[key] = error
                image = done[key]
                if isinstance(image, Exception):
                    break
            if isinstance(image, Exception):
                print(f'{photo.stem}  {name}: FAILED at {step} ({str(image)[:80]})')
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(output)
            print(f'{photo.stem}  {name}: saved ({time.time() - start:.0f} s)')


if __name__ == '__main__':
    main()
