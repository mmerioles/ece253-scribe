"""Example: chain artifact removers in different orders on one photo.

    uv run pipeline.py

Results are saved in outputs/pipeline/<pipeline name>.png.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from bleed.removers import ClassicBleedRemover, LearnedBleedRemover
from blur.removers import BlurRemover   # routes pen -> NAFNet, pencil -> classical; falls back to classical without the NAFNet weights (blur/learned/README.md)
# from shadow.removers import ClassicShadowRemover   # add once it exists

ROOT = Path(__file__).resolve().parent


def load(path: Path) -> np.ndarray:
    """Photo as an RGB array, shape (4000, 3000, 3)."""
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))


# Make each remover once; the constructor loads its weights/settings.
classic_bleed = ClassicBleedRemover()
learned_bleed = LearnedBleedRemover()
blur = BlurRemover()   # pen: NAFNet (~1 s GPU / ~1 min CPU); pencil or no weights: classical v2 (~30-40 s CPU)

# Each pipeline is a list of removers, run left to right. Try any order.
# The learned bleed remover outputs black-on-white text, so keep it last.
pipelines = {
    'classic_bleed': [classic_bleed],
    'learned_bleed': [learned_bleed],
    'classic_then_learned_bleed': [classic_bleed, learned_bleed],
    # 'classic_bleed_then_blur': [classic_bleed, blur],   # uncomment to try; blur output is grayscale, so run colour-based steps first
    # 'shadow_bleed_blur': [shadow, classic_bleed, blur],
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
