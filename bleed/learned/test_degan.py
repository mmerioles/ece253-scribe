"""Checks for the learned (DE-GAN) branch that need no downloaded data or weights."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import degan
import synth
from run_learned import despeckle, otsu, sauvola
from train import f_measure


class Identity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x


class DeganTest(unittest.TestCase):
    def test_network_shapes_match_the_keras_model(self):
        generator, discriminator = degan.Generator().eval(), degan.Discriminator().eval()
        # 31,031,685 is model.count_params() for the authors' generator_model(biggest_layer=1024).
        self.assertEqual(sum(p.numel() for p in generator.parameters()), 31_031_685)
        x = torch.rand(1, 1, 256, 256)
        with torch.no_grad():
            y = generator(x)
            self.assertEqual(tuple(y.shape), (1, 1, 256, 256))
            self.assertTrue(0 <= y.min() and y.max() <= 1)
            self.assertEqual(tuple(discriminator(y, x).shape), (1, 1, 16, 16))

    def test_tiling_reassembles_the_image(self):
        gray = np.random.default_rng(0).random((300, 700), dtype=np.float32)
        for overlap in (0, 32):
            out = degan.enhance(Identity(), gray, overlap=overlap)
            self.assertEqual(out.shape, gray.shape)
            np.testing.assert_allclose(out, gray, atol=1e-5)

    def test_binarize_polarity(self):
        np.testing.assert_array_equal(degan.binarize(np.array([[0.1, 0.99]]), 0.95), [[0, 255]])

    def test_thinning_keeps_a_one_pixel_line(self):
        mask = np.zeros((20, 40), bool)
        mask[8:13, 5:35] = True
        skeleton = synth.thin(mask)
        self.assertTrue(skeleton.any())
        self.assertTrue((skeleton.sum(0) <= 1).all())
        self.assertFalse((skeleton & ~mask).any())

    def test_synthetic_pair(self):
        mask = np.zeros((600, 600), bool)
        for row in range(60, 560, 70):
            mask[row:row + 7, 40:560] = True
        image, target, density = synth.photo_sample(np.random.default_rng(1), [(mask, synth.thin(mask))])
        for array in (image, target, density):
            self.assertEqual(array.shape, (256, 256))
            self.assertTrue(0 <= array.min() and array.max() <= 1)
        self.assertEqual(set(np.unique(target)) - {0.0, 1.0}, set())

    def test_despeckle_removes_only_small_components(self):
        image = np.full((40, 40), 255, np.uint8)
        image[5:7, 5:7] = 0
        image[20:30, 10:30] = 0
        cleaned = despeckle(image, 20)
        self.assertEqual(cleaned[5, 5], 255)
        self.assertEqual((cleaned == 0).sum(), 200)

    def test_threshold_controls_and_f_measure(self):
        gray = np.full((120, 120), 0.8, np.float32)
        gray[50:60, 20:100] = 0.1
        truth = gray < 0.5
        for result in (otsu(gray), sauvola(gray)):
            self.assertGreater(f_measure(result < 128, truth)[0], 0.95)
        self.assertEqual(f_measure(truth, truth)[0], 1.0)


if __name__ == '__main__':
    unittest.main()
