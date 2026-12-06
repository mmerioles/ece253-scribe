"""Example: chain artifact removers in different orders on one photo.

    uv run pipeline.py

Results are saved in outputs/pipeline/<pipeline name>.png.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from bleed.removers import ClassicBleedRemover, LearnedBleedRemover
from blur.removers import ClassicBlurRemover   # LearnedBlurRemover needs the NAFNet clone + weights, see blur/learned/README.md
# from shadow.removers import ClassicShadowRemover   # add once it exists

ROOT = Path(__file__).resolve().parent


def load(path: Path) -> np.ndarray:
    """Photo as an RGB array, shape (4000, 3000, 3)."""
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))


# Make each remover once; the constructor loads its weights/settings.
classic_bleed = ClassicBleedRemover()
learned_bleed = LearnedBleedRemover()
classic_blur = ClassicBlurRemover()   # ~30-40 s per photo on CPU; its guards return the contrast-stretched page when there is no reliable blur kernel

# Each pipeline is a list of removers, run left to right. Try any order.
# The learned bleed remover outputs black-on-white text, so keep it last.
pipelines = {
    'classic_bleed': [classic_bleed],
    'learned_bleed': [learned_bleed],
    'classic_then_learned_bleed': [classic_bleed, learned_bleed],
    # 'blur_then_classic_bleed': [classic_blur, classic_bleed],   # uncomment to try; blur output is grayscale so run bleed first if it needs colour
    # 'shadow_blur_bleed': [shadow, classic_blur, classic_bleed],
}

front = load(ROOT / 'bleed/inputs/sheet04/front-01.jpg')
back = load(ROOT / 'bleed/inputs/sheet04/back.jpg')

output = ROOT / 'outputs/pipeline'
output.mkdir(parents=True, exist_ok=True)
for name, removers in pipelines.items():
    image = front
    for remover in removers:
        image = remover.filter(image, back)
    Image.fromarray(image).save(output / f'{name}.png')
    print(f'{name}: saved {output / name}.png')
