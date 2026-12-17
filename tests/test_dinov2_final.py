"""End-to-end and architecture tests for dinov2_final sequential, t0 presence, and augmentation."""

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

from data import TARGET_NAMES
from experiments.dinov2_final import evaluate, experiment, settings, sources
from experiments.dinov2_final.augmentation import (
    ROI_AUGMENTATION_SPECS,
    augment_sequence_batch,
    build_roi_augmentation,
)
from experiments.dinov2_final.loss import SequentialQualityLoss, T0EventLoss
from methods.dinov2_final import (
    QUALITY_ONLY_TARGETS,
    SequentialQualityMethod,
    T0EventMethod,
)
from methods.dinov2_final.model import SequentialQualityCNN, T0EventTCN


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
    pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1)


def fixture_encoder(feature_size):
    class Encoder(nn.Module):
        cache_key = f"fixture-dinov2-{feature_size}"
        preprocess = staticmethod(fixture_preprocess)

        def forward(self, images):
            return images.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, feature_size)

    return Encoder


class DINOv2FinalUnitTests(unittest.TestCase):
    def test_t0_event_handles_mixed_present_and_absent_videos(self):
        torch.manual_seed(0)
        model = T0EventTCN(
            feature_size=16,
            width=8,
            dilations=(1, 2),
            dropout=0.0,
            kernel_size=5,
            past_steps=2,
        )
        features = torch.randn(2, 5, 16)
        mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
        targets = torch.randint(0, 2, (2, 5, len(TARGET_NAMES)), dtype=torch.float32)
        t0 = torch.tensor([2, -1])

        logits = model(features, mask)
        self.assertEqual(tuple(logits.t0_presence.shape), (2,))
        criterion = T0EventLoss(positive_weights=torch.ones(len(TARGET_NAMES)))
        losses = criterion.components(logits, targets, t0, mask)
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(losses["loss"]))

    def test_sequential_quality_masks_hidden_roi_context_and_gates_scores(self):
        torch.manual_seed(1)
        model = SequentialQualityCNN(
            feature_size=12,
            width=8,
            dilations=(1, 2),
            dropout=0.0,
            mask_roi_context=True,
        ).eval()
        features = torch.randn(1, 4, 12)
        mask = torch.ones(1, 4, dtype=torch.bool)
        visible = torch.tensor([[True, False, True, True]])

        base = model(features, mask, visible).quality
        perturbed = features.clone()
        perturbed[0, 1] += 10.0
        after = model(perturbed, mask, visible).quality
        torch.testing.assert_close(after[0, [0, 2, 3]], base[0, [0, 2, 3]])

        # All-ROI=1 video must yield finite zero loss without NaN.
        seq_loss = SequentialQualityLoss(
            positive_weights=torch.ones(len(QUALITY_ONLY_TARGETS))
        )
        all_hidden = torch.zeros(1, 4, dtype=torch.bool)
        loss = seq_loss(
            base,
            torch.zeros(1, 4, len(QUALITY_ONLY_TARGETS)),
            all_hidden,
        )
        self.assertEqual(float(loss.item()), 0.0)

        method = SequentialQualityMethod(
            feature_size=12,
            width=8,
            dilations=(1, 2),
            dropout=0.0,
            threshold=0.5,
            device=torch.device("cpu"),
            gate_by_roi=True,
        )
        preds = method.predict(features[0], roi_visible_mask=visible[0])
        self.assertEqual(float(preds.scores[1].max()), 0.0)

    def test_augmentation_presets_and_sequence_batch_invariants(self):
        frame = torch.randint(0, 255, (3, 224, 224), dtype=torch.uint8)
        batch_frames = torch.randint(0, 255, (10, 3, 224, 224), dtype=torch.uint8)
        for preset in ROI_AUGMENTATION_SPECS:
            aug = build_roi_augmentation(preset)
            self.assertEqual(aug.group_size, 1)
            out = aug(frame)
            self.assertEqual(tuple(out.shape), (3, 224, 224))
            self.assertEqual(out.dtype, torch.uint8)
            batch_out = aug(batch_frames)
            self.assertEqual(tuple(batch_out.shape), (10, 3, 224, 224))
            self.assertEqual(batch_out.dtype, torch.uint8)

        torch.manual_seed(0)
        batch = augment_sequence_batch(
            [
                {
                    "features": torch.ones(3, 8),
                    "target": torch.zeros(3, len(TARGET_NAMES)),
                    "roi_visible_mask": torch.tensor([True, True, False]),
                    "t0": 1,
                },
                {
                    "features": torch.ones(4, 8),
                    "target": torch.zeros(4, len(TARGET_NAMES)),
                    "roi_visible_mask": torch.tensor([True, True, True, True]),
                    "t0": -1,
                },
            ],
            noise_std=0.02,
            frame_dropout=0.2,
            shift_max=2,
            has_roi_masks=True,
        )
        self.assertEqual(int(batch["t0"][1].item()), -1)
        t0_pos = int(batch["t0"][0].item())
        self.assertGreaterEqual(t0_pos, 1)
        self.assertGreater(float(batch["features"][0, t0_pos].abs().sum().item()), 0.0)

    def test_tcn_methods_disable_cudnn(self):
        from methods.dinov2_roi.method import ROIMethod
        from methods.dinov2_tcn.method import DINOv2TCNMethod
        from methods.torch_method import TorchMethod
        from methods.video_tcn.method import VideoTCNMethod

        self.assertTrue(TorchMethod.use_cudnn)
        self.assertTrue(ROIMethod.use_cudnn)
        for cls in (
            VideoTCNMethod,
            DINOv2TCNMethod,
            T0EventMethod,
            SequentialQualityMethod,
        ):
            self.assertFalse(cls.use_cudnn)

        method = T0EventMethod(
            feature_size=8,
            width=4,
            dilations=(1, 2),
            dropout=0.0,
            device=torch.device("cpu"),
        )
        criterion = T0EventLoss(positive_weights=torch.ones(len(TARGET_NAMES)))
        optimizer = torch.optim.AdamW(method.model.parameters(), lr=1e-3)
        loader = [
            {
                "features": torch.randn(1, 4, 8),
                "mask": torch.ones(1, 4, dtype=torch.bool),
                "target": torch.zeros(1, 4, len(TARGET_NAMES)),
                "t0": torch.tensor([1]),
            }
        ]
        with patch(
            "torch.backends.cudnn.flags", wraps=torch.backends.cudnn.flags
        ) as flags:
            method._epoch(loader, criterion, optimizer)
            method.predict(torch.randn(4, 8))
        enabled_calls = [call.kwargs.get("enabled") for call in flags.call_args_list]
        self.assertEqual(enabled_calls, [False, False])


class FinalExperimentFixture(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

        with (self.root / "annotations_frames.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "frame", *TARGET_NAMES])
            for case in range(14):
                directory = self.root / f"case_{case:02d}"
                directory.mkdir()
                for frame in range(1, 5):
                    Image.new("RGB", (32, 16), (frame * 40, case * 15, 50)).save(
                        directory / f"frame_{frame:03d}.jpg"
                    )
                    writer.writerow([directory.name, frame, *([frame % 2] * 5)])

        with (self.root / "annotations_exams.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "t0"])
            for case in range(14):
                writer.writerow(
                    [f"case_{case:02d}", "not visible" if case % 4 == 0 else 2]
                )

        working_dir = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, working_dir)

        patcher = patch("methods.dinov2_roi.method.dinov2_backbone", lambda: FakeViT())
        patcher.start()
        self.addCleanup(patcher.stop)

        encoder = patch.object(sources, "DINOv2Encoder", fixture_encoder(384))
        encoder.start()
        self.addCleanup(encoder.stop)
        small_run = patch.multiple(
            settings,
            DILATIONS=(1, 2),
            MAX_TEMPORAL_EPOCHS=1,
            MAX_ROI_EPOCHS=1,
            FRAME_BATCH_SIZE=4,
            MAX_DATA_WORKERS=0,
            TIMING_COLD_VIDEOS=1,
        )
        small_run.start()
        self.addCleanup(small_run.stop)


class DINOv2FinalExperimentTests(FinalExperimentFixture):
    def test_experiment_runs_validation_and_restores_for_final_test(self):
        config = {"root": str(self.root)}
        # The run must ignore the cervix U-Net even when its weights exist.
        weights = (
            self.root / "results/models/cervix_segmentation/resnet34_best_model.pth"
        )
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"not loaded")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                experiment,
                CV_SELECTED={
                    "quality_tcn": settings.QualityCandidate(
                        8, 3, 1e-3, 0.0, 0.02, 0.05
                    ),
                    "roi_branch": settings.ROICandidate("rich", 2),
                    "t0_loc": settings.T0LocCandidate(
                        8, 5, 2, 1e-3, 0.0, 0.25, 1.0, 0.5
                    ),
                    "t0_event": settings.T0Candidate(
                        8, 5, 2, 1e-3, 0.0, 0.25, 1.0, 0.5, 0.5, 2
                    ),
                },
            ),
        ):
            experiment.run(config)
            (run_dir,) = (self.root / "results/experiments/dinov2_final").iterdir()
            self.assertFalse((run_dir / "test").exists())
            for expected in (
                "t0_audit.json",
                "candidates_validation.csv",
                "selection.json",
                "timing.json",
                "best_quality_tcn.pt",
                "best_roi.pt",
                "best_t0_loc.pt",
                "best_t0_event.pt",
            ):
                self.assertTrue((run_dir / expected).is_file(), expected)

            selection = json.loads((run_dir / "selection.json").read_text())
            self.assertEqual(set(selection["labels"]), set(TARGET_NAMES))
            self.assertEqual(selection["labels"]["roi"], "roi_branch")
            for defect in QUALITY_ONLY_TARGETS:
                self.assertEqual(selection["labels"][defect], "quality_tcn")
            self.assertEqual(selection["t0"], "t0_loc")
            self.assertEqual(selection["t0_presence"], "t0_event")
            self.assertIn("quality_tcn", selection["validation"])
            self.assertNotIn("cervix_tcn", selection["validation"])
            self.assertFalse((run_dir / "best_cervix_tcn.pt").exists())
            self.assertNotIn("use_cervix", selection)
            run_settings = json.loads((run_dir / "settings.json").read_text())
            self.assertNotIn("use_cervix_segmentation", run_settings)
            self.assertFalse((self.root / "results/features/dinov2_cervix").exists())

            with self.assertRaises(ValueError):
                evaluate.run(config, run_dir / "best_roi.pt")
            result = evaluate.run(config, run_dir / "best_roi.pt", final_test=True)
            resumed = experiment.run(
                config,
                checkpoint_path=run_dir / "best_roi.pt",
                final_test=False,
            )

            # Runs fitted with the cervix segmentation cannot be restored.
            (run_dir / "selection.json").write_text(
                json.dumps({**selection, "use_cervix": True})
            )
            with self.assertRaisesRegex(ValueError, "cervix segmentation"):
                evaluate.run(config, run_dir / "best_roi.pt", final_test=True)

        self.assertEqual(result.predictions.shape[1], len(TARGET_NAMES))
        self.assertIsNotNone(resumed.t0_metrics)
        self.assertIn("presence_accuracy", result.t0_metrics)
        self.assertGreaterEqual(result.t0_metrics["annotated_videos"], 1)
        self.assertIn("max_error_frames", result.t0_metrics)


if __name__ == "__main__":
    unittest.main()
