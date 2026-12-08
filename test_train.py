"""Regression tests for the tiny convolutional model and result schema."""
import unittest

import numpy as np

from train import TinyCNN, run


class CNNTests(unittest.TestCase):
    def test_filter_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(2026)
        images = rng.uniform(size=(5, 8, 8)).astype(np.float32)
        labels = np.arange(5)
        model = TinyCNN(seed=7, channels=3)
        patches = model.patches(images)
        self.assertEqual(patches.shape, (5, 36, 9))

        def loss():
            logits = model.forward(patches)[0].astype(np.float64)
            exps = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = exps / exps.sum(axis=1, keepdims=True)
            return -np.log(probs[np.arange(len(labels)), labels]).mean()

        index = (4, 0)
        old = model.kernels[index].copy()
        epsilon = 1e-3
        model.kernels[index] = old + epsilon
        upper = loss()
        model.kernels[index] = old - epsilon
        lower = loss()
        model.kernels[index] = old
        model.step(patches, labels, learning_rate=0.1)
        observed = (old - model.kernels[index]) / 0.1
        expected = (upper - lower) / (2 * epsilon)
        self.assertAlmostEqual(float(observed), float(expected), delta=3e-4)

    def test_quick_run_beats_chance(self):
        result = run(seed=42, epochs=5)
        self.assertEqual(result["split"], {"train": 1347, "test": 450})
        self.assertGreater(result["cnn"]["accuracy"], 0.90)
        self.assertEqual(sum(map(sum, result["cnn"]["confusion_matrix"])), 450)
        self.assertLess(result["train_cross_entropy"][-1], result["train_cross_entropy"][0])


if __name__ == "__main__":
    unittest.main()
