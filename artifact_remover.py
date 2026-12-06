"""Base class that every artifact remover (shadow, blur, bleed) inherits from."""
from abc import ABC, abstractmethod

import numpy as np

# Every remover takes and returns the same kind of image, so they can be chained in any order:
# a NumPy array, dtype uint8 (values 0-255), RGB channel order, shape (HEIGHT, WIDTH, 3).
HEIGHT = 4000
WIDTH = 3000


class ArtifactRemover(ABC):

    def __init__(self) -> None:
        """Load whatever the remover needs (weights, settings). Override in the subclass."""

    @abstractmethod
    def filter(self, image: np.ndarray, back: np.ndarray | None = None) -> np.ndarray:
        """Return the cleaned image.

        image: the photo, uint8 RGB array of shape (HEIGHT, WIDTH, 3).
        back:  photo of the reverse side, same type and shape; only removers that need it use it.
        returns: uint8 RGB array of shape (HEIGHT, WIDTH, 3)."""
