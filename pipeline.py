"""Multi-artifact pipeline: chain the artifact removers in different orders.

    uv run pipeline.py                          # every photo in multi/inputs/<set>/
    uv run pipeline.py multi/inputs/shadow-blur/IMG_5486.jpg

Results are saved in multi/outputs/<set>/<pipeline name>/<photo name>.png.
A photo of the reverse side, if there is one, is named <photo name>-back.jpg.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from artifact_remover import HEIGHT, WIDTH
from bleed.removers import ClassicBleedRemover, LearnedBleedRemover
from blur.removers import BlurRemover
from shadow.removers import ClassicShadowRemover, LearnedShadowRemover

ROOT = Path(__file__).resolve().parent


def load(path: Path) -> np.ndarray:
    """Photo as a uint8 RGB array, resized to (HEIGHT, WIDTH, 3)."""
    image = np.array(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


def make(name: str, remover_class):
    """Make one remover (this loads its weights). Returns None if it cannot be set up."""
    try:
        remover = remover_class()
        print(f'ready:   {name}')
        return remover
    except (Exception, SystemExit) as error:
        print(f'MISSING: {name} ({str(error).splitlines()[0][:150]})')
        return None


# Make each remover once.
removers = {
    'de-shadow': make('de-shadow', ClassicShadowRemover),
    'de-shadow-learned': make('de-shadow-learned', LearnedShadowRemover),  # BEDSR-Net, needs its weights
    'de-blur': make('de-blur', BlurRemover),                               # pen -> NAFNet, pencil -> classical
    'de-bleed': make('de-bleed', ClassicBleedRemover),                     # needs the back photo
    'de-bleed-learned': make('de-bleed-learned', LearnedBleedRemover),     # DE-GAN, needs its weights
}
if removers['de-blur'] and removers['de-blur'].learned is None:
    print('NOTE:    de-blur is running without NAFNet (classical only)')

# Each pipeline is a list of removers, run left to right. Add or reorder freely.
# Order notes:
#   de-bleed first:        it needs the original colours and must line up with the back photo.
#   de-shadow before de-blur: de-blur returns a grey page with the paper already set to white.
#   de-bleed-learned last: it returns pure black-on-white text.
pipelines = {
    'de-shadow_de-blur': ['de-shadow', 'de-blur'],
    'de-blur_de-shadow': ['de-blur', 'de-shadow'],
    'de-shadow-learned_de-blur': ['de-shadow-learned', 'de-blur'],
    'de-shadow_de-blur_de-bleed-learned': ['de-shadow', 'de-blur', 'de-bleed-learned'],
    'de-blur_de-bleed-learned': ['de-blur', 'de-bleed-learned'],
    'de-bleed-learned_de-blur': ['de-bleed-learned', 'de-blur'],
    'de-bleed_de-blur': ['de-bleed', 'de-blur'],
    'de-bleed_de-shadow_de-blur': ['de-bleed', 'de-shadow', 'de-blur'],
}


def main() -> None:
    inputs = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / 'multi/inputs').glob('*/*.jpg'))
    photos = [p for p in inputs if not p.stem.endswith('-back')]

    for photo in photos:
        front = load(photo)
        back_path = photo.with_name(photo.stem + '-back.jpg')
        back = load(back_path) if back_path.exists() else None

        for name, steps in pipelines.items():
            if any(removers[step] is None for step in steps):
                continue  # a remover in this pipeline is missing
            if 'de-bleed' in steps and back is None:
                continue  # no back photo
            output = ROOT / 'multi/outputs' / photo.parent.name / name / f'{photo.stem}.png'
            if output.exists():
                continue  # already done; delete the file to redo it
            start = time.time()
            try:
                image = front
                for step in steps:
                    image = removers[step].filter(image, back)
            except Exception as error:
                print(f'{photo.stem}  {name}: FAILED at {step} ({error})')
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(output)
            print(f'{photo.stem}  {name}: saved ({time.time() - start:.0f} s)')


if __name__ == '__main__':
    main()
