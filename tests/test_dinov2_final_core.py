"""Pure-torch and evaluator unit tests for t0 presence metrics and per-label forwarding."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from torch.utils.data import Dataset, Subset

from data import TARGET_NAMES, FrameAnnotation, VideoAnnotation
from methods.base import DatasetPredictions
from methods.per_label.pipeline import PerLabelPipeline
from testing import test as test_method


class MixedT0Dataset(Dataset):
    target_names = TARGET_NAMES

    def __init__(self):
        self.samples = [
            FrameAnnotation("train_a", 1, Path("u.jpg"), (0,) * 5),
            FrameAnnotation("test_present", 1, Path("u.jpg"), (0, 0, 0, 0, 0)),
            FrameAnnotation("test_present", 2, Path("u.jpg"), (1, 0, 0, 0, 0)),
            FrameAnnotation("test_absent", 1, Path("u.jpg"), (0, 1, 0, 0, 0)),
            FrameAnnotation("test_absent", 2, Path("u.jpg"), (0, 1, 0, 0, 0)),
        ]
        self.videos = [
            VideoAnnotation("train_a", (0,), 0),
            VideoAnnotation("test_present", (1, 2), 1),
            VideoAnnotation("test_absent", (3, 4), -1),
        ]
        self.test = Subset(self, [1, 2, 3, 4])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        raise AssertionError("Evaluator must not load model inputs")


class T0PresenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = MixedT0Dataset()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)

    def _base_predictions(self) -> DatasetPredictions:
        identifiers = [
            ("test_present", 1),
            ("test_present", 2),
            ("test_absent", 1),
            ("test_absent", 2),
        ]
        scores = np.array(
            [
                [0.1, 0.1, 0.1, 0.1, 0.1],
                [0.9, 0.1, 0.1, 0.1, 0.1],
                [0.1, 0.9, 0.1, 0.1, 0.1],
                [0.1, 0.9, 0.1, 0.1, 0.1],
            ]
        )
        return DatasetPredictions(
            target_names=TARGET_NAMES,
            identifiers=identifiers,
            scores=scores,
            labels=(scores >= 0.5).astype(np.int64),
            t0={"test_present": 2, "test_absent": 1},
            t0_scores=np.array([0.1, 0.9, 0.6, 0.4]),
            t0_present={"test_present": True, "test_absent": False},
            t0_present_scores={"test_present": 0.85, "test_absent": 0.15},
        )

    def test_presence_metrics_and_per_label_forwarding(self):
        preds = self._base_predictions()
        other = DatasetPredictions(
            target_names=TARGET_NAMES,
            identifiers=preds.identifiers,
            scores=np.full_like(preds.scores, 0.2),
            labels=np.zeros_like(preds.labels),
            t0={"test_present": 1, "test_absent": 1},
            t0_scores=np.array([0.8, 0.2, 0.5, 0.5]),
        )
        src_a = Mock()
        src_a.predict.return_value = preds
        src_b = Mock()
        src_b.predict.return_value = other

        choices = {label: "a" for label in TARGET_NAMES}
        choices["blood"] = "b"
        unified = PerLabelPipeline({"a": src_a, "b": src_b}, choices, t0_source="a")
        with contextlib.redirect_stdout(io.StringIO()):
            result = test_method(
                unified, self.dataset, output_dir=self.output, make_plots=False
            )

        self.assertEqual(result.t0_metrics["presence_f1"], 1.0)
        metrics = json.loads((self.output / "t0_metrics.json").read_text())
        self.assertEqual(metrics["annotated_videos"], 1)
        self.assertEqual(metrics["total_videos"], 2)
        self.assertEqual(metrics["max_error_frames"], 0)
        self.assertEqual(metrics["presence_accuracy"], 1.0)
        self.assertEqual(metrics["presence_f1"], 1.0)
        self.assertEqual(metrics["presence_roc_auc"], 1.0)
        self.assertEqual(metrics["all_videos_exact_accuracy"], 1.0)

        csv_text = (self.output / "t0_predictions.csv").read_text(encoding="utf-8")
        self.assertIn("target_present", csv_text)
        self.assertIn("present_score", csv_text)

    def test_invalid_presence_predictions_are_rejected(self):
        pipeline = Mock()
        for present, scores in (
            ({"test_present": True}, {"test_present": 0.5, "test_absent": 0.5}),
            ({"test_present": True, "test_absent": False}, None),
            (
                {"test_present": True, "test_absent": False},
                {"test_present": 1.2, "test_absent": 0.1},
            ),
        ):
            preds = self._base_predictions()
            preds.t0_present = present
            preds.t0_present_scores = scores
            pipeline.predict.return_value = preds
            with self.subTest(present=present, scores=scores):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(ValueError):
                        test_method(
                            pipeline,
                            self.dataset,
                            output_dir=self.output,
                            make_plots=False,
                        )


if __name__ == "__main__":
    unittest.main()
