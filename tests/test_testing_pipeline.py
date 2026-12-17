"""The evaluator consumes identified predictions, never model-specific inputs."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from torch.utils.data import Dataset, Subset

from data import TARGET_NAMES, FrameAnnotation, VideoAnnotation
from methods.base import DatasetPredictions
from testing import test as test_method


class AnnotationOnlyDataset(Dataset):
    target_names = TARGET_NAMES

    def __init__(self):
        self.samples = [
            FrameAnnotation("train", 1, Path("unavailable.jpg"), (0,) * 5),
            FrameAnnotation("test", 1, Path("unavailable.jpg"), (0, 1, 0, 1, 0)),
            FrameAnnotation("test", 2, Path("unavailable.jpg"), (1, 0, 1, 0, 1)),
        ]
        self.videos = [
            VideoAnnotation("train", (0,), -1),
            VideoAnnotation("test", (1, 2), 1),
        ]
        self.test = Subset(self, [1, 2])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        raise AssertionError("Testing must not load or transform model inputs")


class TestingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.dataset = AnnotationOnlyDataset()
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name)
        self.pipeline = Mock()
        self.predictions = DatasetPredictions(
            target_names=("blood", "blurry"),
            identifiers=[("test", 2), ("test", 1)],
            scores=np.array([[0.2, 0.8], [0.9, 0.1]]),
            labels=np.array([[0, 1], [1, 0]]),
        )
        self.pipeline.predict.return_value = self.predictions

    def tearDown(self):
        self.temporary.cleanup()

    def evaluate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return test_method(
                self.pipeline, self.dataset, output_dir=self.output, make_plots=False
            )

    def test_pipeline_gets_only_test_data_and_identifiers_align_ground_truth(self):
        result = self.evaluate()
        self.pipeline.predict.assert_called_once_with(self.dataset.test)
        np.testing.assert_array_equal(result.targets, [[0, 1], [1, 0]])
        self.assertEqual(result.metrics[0]["f1_score"], 1)
        self.assertIsNone(result.t0_metrics)

    def test_optional_event_decision_is_reported_without_reselecting_it(self):
        self.predictions.t0 = {"test": 1}
        self.predictions.t0_scores = np.array([0.9, 0.1])
        result = self.evaluate()
        self.assertEqual(result.t0_metrics["mae_frames"], 1)
        self.assertEqual(result.t0_metrics["mean_signed_error_frames"], -1)
        self.assertEqual(result.t0_metrics["early_rate"], 1.0)
        self.assertEqual(result.t0_metrics["late_rate"], 0.0)
        predictions_csv = (self.output / "t0_predictions.csv").read_text(
            encoding="utf-8"
        )
        self.assertIn("signed_error_frames", predictions_csv)
        self.assertIn("-1", predictions_csv)
        self.assertTrue((self.output / "t0_scores.csv").is_file())

    def test_missing_duplicate_or_outside_frames_are_rejected(self):
        for identifiers in (
            [("test", 1)],
            [("test", 1), ("test", 1)],
            [("train", 1), ("test", 2)],
        ):
            with self.subTest(identifiers=identifiers):
                self.predictions.identifiers = identifiers
                with self.assertRaisesRegex(ValueError, "every dataset frame"):
                    self.evaluate()

    def test_invalid_optional_event_predictions_are_rejected(self):
        for locations, scores in (
            ({"train": 1}, np.array([0.5, 0.5])),
            ({"test": 3}, np.array([0.5, 0.5])),
            ({"test": 1}, np.array([np.nan, 0.5])),
            ({"test": 1}, None),
        ):
            with self.subTest(locations=locations, scores=scores):
                self.predictions.t0 = locations
                self.predictions.t0_scores = scores
                with self.assertRaises(ValueError):
                    self.evaluate()


if __name__ == "__main__":
    unittest.main()
