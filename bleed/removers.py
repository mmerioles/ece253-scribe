"""Bleed removers built on the shared ArtifactRemover base class.

    remover = LearnedBleedRemover()
    clean = remover.filter(front)
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BLEED = Path(__file__).resolve().parent
sys.path[:0] = [str(BLEED.parent), str(BLEED / 'classic'), str(BLEED / 'learned')]

from artifact_remover import HEIGHT, WIDTH, ArtifactRemover


class ClassicBleedRemover(ArtifactRemover):
    """Rowley-Brooke with foreground protection. Needs the front and the back photo."""

    def __init__(self) -> None:
        import recover_overlap
        self.run = recover_overlap.run

    def filter(self, image: np.ndarray, back: np.ndarray | None = None) -> np.ndarray:
        assert image.shape == (HEIGHT, WIDTH, 3) and back is not None and back.shape == image.shape
        # The classical code reads and writes files, so use a temporary folder.
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(image).save(f'{folder}/front.png')
            Image.fromarray(back).save(f'{folder}/back.png')
            self.run(f'{folder}/front.png', f'{folder}/back.png', folder, save='minimal')
            return np.array(Image.open(f'{folder}/minimal.png').convert('RGB'))


class LearnedBleedRemover(ArtifactRemover):
    """Fine-tuned DE-GAN. Needs the front photo only. Output is black text on white."""

    def __init__(self) -> None:
        import torch
        import degan
        weights = degan.WEIGHTS / 'degan_bleed.pt'
        saved = torch.load(weights, map_location='cpu', weights_only=True)
        self.long_side = saved.get('long_side', 2000)  # resolution the network runs at
        self.threshold = saved['threshold']
        self.generator = degan.load_generator(weights)
        self.degan = degan

    def filter(self, image: np.ndarray, back: np.ndarray | None = None) -> np.ndarray:
        assert image.shape == (HEIGHT, WIDTH, 3)
        scale = self.long_side / HEIGHT
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (round(WIDTH * scale), round(HEIGHT * scale)), interpolation=cv2.INTER_AREA)
        paper = self.degan.enhance(self.generator, gray.astype(np.float32) / 255)
        binary = cv2.resize(self.degan.binarize(paper, self.threshold), (WIDTH, HEIGHT))
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
