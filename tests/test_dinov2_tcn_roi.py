"""ROI-only branch on letterboxed frames, combined with a frozen temporal model."""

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
from experiments.dinov2_tcn_roi import evaluate, experiment
from methods.dinov2_roi import ROIMethod
from methods.dinov2_roi.model import LetterboxFrames
from methods.dinov2_tcn import DINOv2TCNMethod


class FakeViT(nn.Module):
    """Small stand-in with the timm ViT attributes that ROIViT uses."""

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
        patches = F.avg_pool2d(pixels, 56).flatten(2).transpose(1, 2)
        tokens = self.embed(patches)
        tokens = torch.cat([tokens.mean(dim=1, keepdim=True), tokens], dim=1)
        for block in self.blocks:
            tokens = tokens + block(tokens)
        return self.norm(tokens)


class FixtureEncoder(nn.Module):
    cache_key = "fixture-dinov2"

    @staticmethod
    def preprocess(image):
        pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(pixels).permute(2, 0, 1)

    def forward(self, images):
        return images.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, 384)


def fake_backbone(**options):
    return FakeViT()


class DINOv2TCNROITests(unittest.TestCase):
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
                writer.writerow([f"case_{case:02d}", 2])
        patcher = patch("methods.dinov2_roi.method.dinov2_backbone", fake_backbone)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.temporary.cleanup()

    def test_letterbox_keeps_whole_portrait_and_landscape_frames(self):
        for size in ((40, 80), (80, 60)):
            image = Image.new("RGB", size, (0, 0, 0))
            image.paste((255, 255, 255), (0, 0, size[0], 2))

            pixels = LetterboxFrames.preprocess(image)

            self.assertEqual(tuple(pixels.shape), (3, 224, 224))
            self.assertEqual(pixels.dtype, torch.uint8)
            # The top row of the frame survives, inside the black padding.
            self.assertGreater(int(pixels.amax(dim=(0, 2)).max()), 200)
            self.assertEqual(int(pixels[:, :, 0].max()) == 0, size[0] < size[1])

    def test_only_the_chosen_blocks_and_head_train(self):
        device = torch.device("cpu")
        head_only = ROIMethod(trainable_blocks=0, threshold=0.5, device=device)
        last_two = ROIMethod(trainable_blocks=2, threshold=0.5, device=device)

        self.assertFalse(
            any(p.requires_grad for p in head_only.model.backbone.parameters())
        )
        blocks = last_two.model.backbone.blocks
        self.assertFalse(any(p.requires_grad for p in blocks[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in blocks[-1].parameters()))
        self.assertTrue(all(p.requires_grad for p in last_two.model.head.parameters()))
        with self.assertRaises(ValueError):
            ROIMethod(trainable_blocks=4, threshold=0.5, device=device)

    def test_experiment_trains_roi_only_and_saved_run_can_be_final_tested(self):
        working_dir = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, working_dir)
        dataset_config = {"root": str(self.root)}
        temporal_checkpoint = self._temporal_checkpoint()
        temporal_before = torch.load(temporal_checkpoint, weights_only=True)

        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                experiment,
                DINOv2Encoder=FixtureEncoder,
                TRAINABLE_BLOCKS=(0, 2),
                MAX_EPOCHS=1,
                FRAME_BATCH_SIZE=4,
                MAX_DATA_WORKERS=0,
            ),
        ):
            experiment.run(dataset_config, temporal_checkpoint)

        (run_dir,) = (self.root / "results/experiments/dinov2_tcn_roi").iterdir()
        self.assertEqual(
            json.loads((run_dir / "thresholds.json").read_text()).keys(), {"roi"}
        )
        with (run_dir / "trials.csv").open() as source:
            selected = [row["selected"] for row in csv.DictReader(source)]
        self.assertEqual(selected.count("True"), 1)
        self.assertFalse((run_dir / "test").exists())

        # The temporal model is copied unchanged, and supplies non-ROI labels.
        temporal_after = torch.load(run_dir / "best_dinov2_tcn.pt", weights_only=True)
        for name, weights in temporal_before["state_dict"].items():
            torch.testing.assert_close(temporal_after["state_dict"][name], weights)

        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                evaluate,
                DINOv2Encoder=FixtureEncoder,
                MAX_DATA_WORKERS=0,
            ),
        ):
            with self.assertRaises(ValueError):
                evaluate.run(dataset_config, run_dir / "best_roi.pt")
            result = evaluate.run(
                dataset_config, run_dir / "best_roi.pt", final_test=True
            )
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
