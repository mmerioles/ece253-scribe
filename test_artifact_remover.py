"""Checks for the shared ArtifactRemover base class (no model weights needed)."""
import unittest

from artifact_remover import HEIGHT, WIDTH, ArtifactRemover


class ArtifactRemoverTest(unittest.TestCase):
    def test_image_size(self):
        self.assertEqual((HEIGHT, WIDTH), (4000, 3000))

    def test_base_class_cannot_be_used_directly(self):
        with self.assertRaises(TypeError):
            ArtifactRemover()

    def test_bleed_removers_inherit_it(self):
        from bleed.removers import ClassicBleedRemover, LearnedBleedRemover
        for remover in (ClassicBleedRemover, LearnedBleedRemover):
            self.assertTrue(issubclass(remover, ArtifactRemover))

    def test_blur_removers_inherit_it(self):
        from blur.removers import BlurRemover, ClassicBlurRemover, LearnedBlurRemover
        for remover in (BlurRemover, ClassicBlurRemover, LearnedBlurRemover):
            self.assertTrue(issubclass(remover, ArtifactRemover))


if __name__ == '__main__':
    unittest.main()
