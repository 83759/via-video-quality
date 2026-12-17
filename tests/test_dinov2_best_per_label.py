"""Cervix-focused features, per-label assembly, and the dinov2_best_per_label experiment."""

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from data import TARGET_NAMES, CervixQualityDataset
from experiments.common import save_splits, split_cases
from experiments.dinov2_best_per_label import evaluate, experiment, sources
from methods.base import DatasetPredictions
from methods.dinov2_cervix.model import (
    DINOV2_FEATURE_SIZE,
    FEATURE_SIZE,
    MASK_STATISTICS,
    ROI_INDEX,
    CervixTemporalCNN,
    mask_statistics,
    portrait_frame,
)
from methods.dinov2_tcn import DINOv2TCNMethod
from methods.per_label import PerLabelPipeline


def statistic(values, name):
    return float(values[0, MASK_STATISTICS.index(name)])


class FixedPipeline:
    def __init__(self, value, identifiers, t0):
        self.value = value
        self.identifiers = identifiers
        self.t0 = t0

    def predict(self, dataset):
        scores = np.full((len(self.identifiers), len(TARGET_NAMES)), self.value)
        return DatasetPredictions(
            scores=scores,
            labels=(scores > 0.5).astype(np.int64),
            target_names=TARGET_NAMES,
            identifiers=self.identifiers,
            t0={"case_a": self.t0},
            t0_scores=np.full(len(self.identifiers), self.value),
        )


class FakeViT(nn.Module):
    embed_dim = 8
    num_prefix_tokens = 1

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(3, self.embed_dim)
        self.blocks = nn.ModuleList(
            [nn.Linear(self.embed_dim, self.embed_dim) for _ in range(3)]
        )
        self.norm = nn.LayerNorm(self.embed_dim)

    def forward_features(self, pixels):
        tokens = self.embed(F.avg_pool2d(pixels, 56).flatten(2).transpose(1, 2))
        tokens = torch.cat([tokens.mean(dim=1, keepdim=True), tokens], dim=1)
        for block in self.blocks:
            tokens = tokens + block(tokens)
        return self.norm(tokens)


def fixture_preprocess(image):
    pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(pixels).permute(2, 0, 1)


def fixture_encoder(feature_size, name):
    class Encoder(nn.Module):
        cache_key = name
        preprocess = staticmethod(fixture_preprocess)

        def __init__(self, *args):
            super().__init__()

        def forward(self, images):
            return images.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, feature_size)

    return Encoder


class CervixFeatureTests(unittest.TestCase):
    def test_landscape_frames_rotate_clockwise_and_stay_whole(self):
        image = Image.new("RGB", (80, 40), (0, 0, 0))
        image.paste((255, 255, 255), (0, 0, 80, 4))

        pixels = portrait_frame(image)

        self.assertEqual(tuple(pixels.shape), (3, 384, 384))
        # The top edge of a landscape frame becomes the right edge.
        self.assertGreater(int(pixels[:, :, -1].min()), 200)
        self.assertEqual(int(pixels[:, :, 0].max()), 0)

    def test_mask_statistics_describe_size_position_and_border_contact(self):
        centred = torch.zeros(1, 100, 100)
        centred[0, 40:60, 40:60] = 1
        corner = torch.zeros(1, 100, 100)
        corner[0, :20, :20] = 1

        self.assertAlmostEqual(statistic(mask_statistics(centred), "area"), 0.04)
        self.assertAlmostEqual(
            statistic(mask_statistics(centred), "centre_x"), 0.5, places=2
        )
        self.assertEqual(statistic(mask_statistics(centred), "border_share"), 0)
        self.assertLess(statistic(mask_statistics(corner), "centre_y"), 0.15)
        self.assertGreater(statistic(mask_statistics(corner), "border_share"), 0.4)
        self.assertEqual(
            statistic(mask_statistics(torch.zeros(1, 10, 10)), "confidence"), 0
        )

    def test_roi_uses_only_its_frame_and_other_labels_ignore_mask_statistics(self):
        torch.manual_seed(0)
        model = CervixTemporalCNN(
            feature_size=FEATURE_SIZE,
            width=8,
            dilations=(1, 2),
            dropout=0.0,
            num_labels=len(TARGET_NAMES),
        ).eval()
        features = torch.randn(1, 6, FEATURE_SIZE)
        mask = torch.ones(1, 6, dtype=torch.bool)
        logits = model(features, mask).quality

        changed_neighbour = features.clone()
        changed_neighbour[0, 0] += 1
        torch.testing.assert_close(
            model(changed_neighbour, mask).quality[0, 1:, ROI_INDEX],
            logits[0, 1:, ROI_INDEX],
        )

        changed_statistics = features.clone()
        changed_statistics[..., 2 * DINOV2_FEATURE_SIZE :] += 1
        changed = model(changed_statistics, mask).quality
        others = [i for i in range(len(TARGET_NAMES)) if i != ROI_INDEX]
        torch.testing.assert_close(changed[..., others], logits[..., others])
        self.assertFalse(
            torch.allclose(changed[..., ROI_INDEX], logits[..., ROI_INDEX])
        )


class PerLabelPipelineTests(unittest.TestCase):
    def test_each_label_and_t0_come_from_their_chosen_source(self):
        identifiers = [("case_a", 1), ("case_a", 2)]
        sources = {
            "low": FixedPipeline(0.2, identifiers, t0=1),
            # Rows in another order must still align by identifier.
            "high": FixedPipeline(0.9, identifiers[::-1], t0=2),
        }
        choice = {label: "low" for label in TARGET_NAMES}
        choice["roi"] = "high"

        predictions = PerLabelPipeline(sources, choice, t0_source="high").predict(None)

        roi = TARGET_NAMES.index("roi")
        np.testing.assert_allclose(predictions.scores[:, roi], 0.9)
        self.assertTrue((np.delete(predictions.scores, roi, axis=1) == 0.2).all())
        self.assertEqual(predictions.t0, {"case_a": 2})
        with self.assertRaises(ValueError):
            PerLabelPipeline(sources, {"roi": "low"}, t0_source="low")


class DINOv2BestPerLabelExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        with (self.root / "annotations_frames.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "frame", *TARGET_NAMES])
            for case in range(10):
                directory = self.root / f"case_{case:02d}"
                directory.mkdir()
                for frame in range(1, 5):
                    Image.new("RGB", (32, 16), (frame * 40, case * 20, 50)).save(
                        directory / f"frame_{frame:03d}.jpg"
                    )
                    writer.writerow([directory.name, frame, *([frame % 2] * 5)])
        with (self.root / "annotations_exams.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "t0"])
            for case in range(10):
                writer.writerow([f"case_{case:02d}", 2])
        working_dir = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, working_dir)
        backbone = patch("methods.dinov2_roi.method.dinov2_backbone", lambda: FakeViT())
        backbone.start()
        self.addCleanup(backbone.stop)

    def test_selects_sources_on_validation_and_final_test_restores_the_run(self):
        config = {"root": str(self.root)}
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                sources,
                MAX_DATA_WORKERS=0,
                DINOv2Encoder=fixture_encoder(384, "fixture-dinov2"),
                CervixDINOv2Encoder=fixture_encoder(FEATURE_SIZE, "fixture-cervix"),
            ),
            patch.multiple(
                experiment,
                TCN_CHECKPOINT=self._temporal_checkpoint(),
                TEMPORAL_WIDTH=8,
                DILATIONS=(1, 2),
                TRAINABLE_BLOCKS=2,
                MAX_EPOCHS=1,
                FRAME_BATCH_SIZE=4,
            ),
            patch.object(evaluate, "MAX_DATA_WORKERS", 0),
        ):
            experiment.run(config)

            (run_dir,) = (
                self.root / "results/experiments/dinov2_best_per_label"
            ).iterdir()
            selection = json.loads((run_dir / "selection.json").read_text())
            self.assertEqual(set(selection["labels"]), set(TARGET_NAMES))
            self.assertIn(selection["t0"], {"dinov2_tcn", "dinov2_cervix"})
            self.assertNotIn(
                "roi_branch", {v for k, v in selection["labels"].items() if k != "roi"}
            )
            self.assertFalse((run_dir / "test").exists())

            with self.assertRaises(ValueError):
                evaluate.run(config, run_dir / "best_roi.pt")
            result = evaluate.run(config, run_dir / "best_roi.pt", final_test=True)
        self.assertEqual(result.predictions.shape[1], len(TARGET_NAMES))

    def _temporal_checkpoint(self) -> Path:
        dataset = CervixQualityDataset(self.root)
        train, validation = split_cases(dataset.train, train_ratio=0.7, seed=0)
        run_dir = self.root / "temporal_run"
        run_dir.mkdir()
        save_splits(
            run_dir / "splits.csv",
            train=train,
            validation=validation,
            test=dataset.test,
        )
        method = DINOv2TCNMethod(
            width=8,
            dilations=(1, 2),
            dropout=0.0,
            threshold=[0.5] * len(TARGET_NAMES),
            device=torch.device("cpu"),
        )
        method.save(run_dir / "best_dinov2_tcn.pt")
        return run_dir / "best_dinov2_tcn.pt"


if __name__ == "__main__":
    unittest.main()
