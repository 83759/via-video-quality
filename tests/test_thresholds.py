"""Validation-only threshold selection and checkpoint persistence."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from experiments.thresholds import select_thresholds
from methods.cnn import CNNMethod


class ThresholdTests(unittest.TestCase):
    def test_thresholds_maximize_f1_with_tied_scores(self):
        truth = np.array([[0, 1], [1, 0], [0, 1], [1, 0], [1, 1]])
        scores = np.array([[0.1, 0.3], [0.2, 0.1], [0.2, 0.4], [0.3, 0.4], [0.4, 0.5]])
        thresholds = select_thresholds(truth, scores, 0.5)
        for column, threshold in enumerate(thresholds):
            candidates = np.unique(scores[:, column])
            values = [
                f1_score(truth[:, column], scores[:, column] >= t) for t in candidates
            ]
            self.assertAlmostEqual(
                f1_score(truth[:, column], scores[:, column] >= threshold), max(values)
            )
            self.assertEqual(
                threshold, candidates[np.flatnonzero(values == np.max(values))[-1]]
            )

    def test_single_class_labels_retain_defaults(self):
        truth = np.array([[0, 1], [0, 1]])
        scores = np.array([[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(select_thresholds(truth, scores, [0.4, 0.6]), [0.4, 0.6])

    def test_per_label_decisions_survive_checkpoint_reload(self):
        method = CNNMethod(
            image_size=(16, 16), threshold=0.5, dropout=0.5, device=torch.device("cpu")
        )
        method.threshold = [0.0, 1.0, 0.0, 1.0, 0.5]
        images = torch.rand(2, 3, 16, 16)
        before = method.predict(images)
        np.testing.assert_array_equal(before.labels[:, :4], [[1, 0, 1, 0]] * 2)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            method.save(checkpoint)
            method.threshold = 0.5
            method.load(checkpoint)
        np.testing.assert_array_equal(method.predict(images).labels, before.labels)
        for invalid in ([0.5, 0.5], [float("nan")] * 5, -0.1):
            with self.assertRaises(ValueError):
                method.threshold = invalid


if __name__ == "__main__":
    unittest.main()
