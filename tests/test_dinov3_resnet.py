"""Temporal quality branch, frame ROI/t0 branch, and the complete experiment."""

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

from data import TARGET_NAMES
from experiments.dinov3_resnet import evaluate, experiment
from experiments.dinov3_resnet.loss import FrameROIT0Loss
from methods.dinov3_resnet import FrameROIT0Method
from methods.dinov3_resnet.model import FrameImages, TemporalQualityCNN


class FixtureEncoder(nn.Module):
    cache_key = "fixture-dinov3"

    @staticmethod
    def preprocess(image):
        pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(pixels).permute(2, 0, 1)

    def forward(self, images):
        return images.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, 384)


def untrained_frame_method(**options):
    return FrameROIT0Method(**{**options, "pretrained": False})


class DINOv3ResNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        with (self.root / "annotations_frames.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "frame", *TARGET_NAMES])
            for case in range(10):
                directory = self.root / f"case_{case:02d}"
                directory.mkdir()
                for frame in range(1, 4 + case % 2):
                    Image.new("RGB", (32, 16), color=(frame * 40, case * 20, 50)).save(
                        directory / f"frame_{frame:03d}.jpg"
                    )
                    writer.writerow([directory.name, frame, *([frame % 2] * 5)])
        with (self.root / "annotations_exams.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "t0"])
            for case in range(10):
                writer.writerow([f"case_{case:02d}", "not visible" if case == 0 else 2])

    def tearDown(self):
        self.temporary.cleanup()

    def test_temporal_kernel_sizes_keep_one_output_per_frame(self):
        for kernel_size in (3, 5, 9):
            model = TemporalQualityCNN(
                feature_size=384,
                width=8,
                kernel_size=kernel_size,
                dilations=(1, 2, 4),
                dropout=0.0,
                num_labels=4,
            )
            features = torch.randn(2, 7, 384)
            mask = torch.ones(2, 7, dtype=torch.bool)
            self.assertEqual(tuple(model(features, mask).shape), (2, 7, 4))

    def test_frames_keep_their_borders(self):
        image = Image.new("RGB", (64, 32), (0, 0, 0))
        image.paste((255, 255, 255), (0, 0, 4, 32))

        pixels = FrameImages().preprocess(image)

        self.assertEqual(tuple(pixels.shape), (3, 224, 224))
        self.assertEqual(pixels.dtype, torch.uint8)
        self.assertGreater(int(pixels[:, :, 0].min()), 200)

    def test_frame_branch_scores_frames_independently_with_frozen_batch_norm(self):
        method = FrameROIT0Method(
            pretrained=False, threshold=0.5, device=torch.device("cpu")
        )
        images = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
        changed = images.clone()
        changed[2:] = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)

        np.testing.assert_allclose(
            method.predict(images).scores[:2],
            method.predict(changed).scores[:2],
            rtol=1e-5,
            atol=1e-6,
        )
        method.model.train()
        self.assertTrue(
            all(
                not module.training
                for module in method.model.modules()
                if isinstance(module, nn.BatchNorm2d)
            )
        )

    def test_frame_loss_separates_videos_and_ignores_missing_t0(self):
        criterion = FrameROIT0Loss(roi_positive_weight=torch.ones(1), t0_weight=0.5)
        logits = torch.randn(5, 2)
        targets = torch.tensor([[0.0], [1.0], [0.0], [1.0], [0.0]])

        both = criterion(logits, targets, torch.tensor([1, 0]), [3, 2])
        first_only = criterion(logits, targets, torch.tensor([1, -1]), [3, 2])
        first_alone = criterion(logits[:3], targets[:3], torch.tensor([1]), [3])

        # Each video's t0 is a softmax over its own frames only.
        torch.testing.assert_close(first_only["t0_loss"], first_alone["t0_loss"] / 2)
        self.assertGreater(float(both["t0_loss"]), float(first_only["t0_loss"]))
        torch.testing.assert_close(
            both["loss"], both["roi_loss"] + 0.5 * both["t0_loss"]
        )

    def test_experiment_selects_settings_and_saved_run_can_be_final_tested(self):
        working_dir = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, working_dir)
        dataset_config = {"root": str(self.root)}

        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                experiment,
                DINOv3Encoder=FixtureEncoder,
                FrameROIT0Method=untrained_frame_method,
                KERNEL_SIZES=(3, 5),
                BACKBONE_LEARNING_RATES=(1e-5, 1e-4),
                TEMPORAL_MAX_EPOCHS=1,
                FRAME_MAX_EPOCHS=1,
                FRAME_VIDEOS_PER_STEP=2,
                MAX_DATA_WORKERS=0,
            ),
        ):
            experiment.run(dataset_config)

        (run_dir,) = (self.root / "results/experiments/dinov3_resnet").iterdir()
        thresholds = json.loads((run_dir / "thresholds.json").read_text())
        self.assertEqual(set(thresholds), set(TARGET_NAMES))
        for trials in ("frame_trials", "temporal_trials"):
            with (run_dir / trials / "trials.csv").open() as source:
                selected = [row["selected"] for row in csv.DictReader(source)]
            self.assertEqual(selected.count("True"), 1)
        self.assertTrue((run_dir / "validation/predictions.csv").is_file())
        self.assertFalse((run_dir / "test").exists())

        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                evaluate,
                DINOv3Encoder=FixtureEncoder,
                MAX_DATA_WORKERS=0,
            ),
        ):
            with self.assertRaises(ValueError):
                evaluate.run(dataset_config, run_dir / "best_temporal.pt")
            evaluate.run(
                dataset_config,
                run_dir / "best_temporal.pt",
                final_test=True,
            )
        (evaluation_dir,) = (
            self.root / "results/experiments/dinov3_resnet_evaluate"
        ).iterdir()
        self.assertTrue((evaluation_dir / "test/predictions.csv").is_file())


if __name__ == "__main__":
    unittest.main()
