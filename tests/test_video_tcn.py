"""Video grouping, temporal masking, frozen features, and joint evaluation."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet18_Weights, resnet18

from data import TARGET_NAMES, CervixQualityDataset, read_t0_annotations
from experiments.common import case_ids, check_checkpoint_split
from experiments.video_tcn.loss import VideoLoss
from methods.video_tcn import ResNet18Encoder, VideoTCNMethod
from methods.video_tcn.data import VideoFeatures, pad_videos
from methods.video_tcn.features import extract_video_features
from methods.video_tcn.method import select_t0_positions
from methods.video_tcn.model import TemporalCNN, VideoLogits, resolve_past_steps
from methods.video_tcn.pipeline import VideoPipeline
from testing import evaluate


class FixtureEncoder(nn.Module):
    cache_key = "fixture-encoder"

    @staticmethod
    def preprocess(image):
        pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(pixels).permute(2, 0, 1)

    def forward(self, images):
        return images.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, 512)


class VideoTests(unittest.TestCase):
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
                    Image.new("RGB", (16, 16), color=(frame * 40, case * 20, 50)).save(
                        directory / f"frame_{frame:03d}.jpg"
                    )
                    writer.writerow([directory.name, frame, *([frame % 2] * 5)])
        with (self.root / "annotations_exams.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "t0"])
            for case in range(10):
                writer.writerow([f"case_{case:02d}", "not visible" if case == 0 else 2])
        self.encoder = FixtureEncoder()
        self.frames = CervixQualityDataset(self.root, transform=self.encoder.preprocess)
        features = {
            f"case_{case:02d}": torch.randn(3 + case % 2, 512) for case in range(10)
        }
        self.videos = VideoFeatures(self.frames, features)

    def tearDown(self):
        self.temporary.cleanup()

    def method(self):
        return VideoTCNMethod(
            width=8,
            dilations=(1, 2),
            dropout=0.1,
            threshold=0.5,
            device=torch.device("cpu"),
        )

    def test_sequences_keep_shared_holdout_and_actual_frame_numbers(self):
        grouped_frames = [
            index for video in self.frames.videos for index in video.indices
        ]
        self.assertEqual(sorted(grouped_frames), list(range(len(self.frames))))
        test_frames = [
            index for video in self.frames.test_videos for index in video.indices
        ]
        self.assertEqual(sorted(test_frames), sorted(self.frames.test.indices))
        self.assertEqual(
            set(case_ids(self.frames.test)), set(case_ids(self.videos.test))
        )
        self.assertFalse(
            set(case_ids(self.videos.train)) & set(case_ids(self.videos.test))
        )
        self.assertEqual(self.videos[0]["t0"], -1)
        self.assertEqual(self.videos[1]["t0"], 1)
        batch = pad_videos([self.videos[0], self.videos[1]])
        self.assertEqual(batch["features"].shape, (2, 4, 512))
        self.assertEqual(
            batch["mask"].tolist(), [[True, True, True, False], [True] * 4]
        )
        self.assertEqual(batch["t0"].tolist(), [-1, 1])
        invalid = self.root / "invalid.csv"
        invalid.write_text("case,t0\nexample,9\n")
        with self.assertRaisesRegex(ValueError, "annotated frame"):
            read_t0_annotations(invalid, {"example": [1, 3, 5]})

    def test_feature_adapter_uses_loaded_annotations_after_source_files_are_removed(
        self,
    ):
        (self.root / "annotations_frames.csv").unlink()
        (self.root / "annotations_exams.csv").unlink()

        adapted = VideoFeatures(self.frames, self.videos.features)
        self.assertEqual(adapted[1]["t0"], 1)
        self.assertEqual(adapted[1]["frame_index"].tolist(), [1, 2, 3, 4])
        torch.testing.assert_close(adapted[1]["target"], self.videos[1]["target"])
        self.assertEqual(case_ids(adapted.test), case_ids(self.videos.test))

    def test_padding_does_not_change_valid_predictions(self):
        model = TemporalCNN(
            feature_size=512,
            width=8,
            dilations=(1, 2, 4),
            dropout=0,
            num_labels=5,
        ).eval()
        short = torch.randn(1, 3, 512)
        original = model(short, torch.ones(1, 3, dtype=torch.bool))
        padded = torch.cat([short, torch.zeros(1, 8, 512)], dim=1)
        mask = torch.arange(11).unsqueeze(0) < 3
        output = model(padded, mask)
        torch.testing.assert_close(output.quality[:, :3], original.quality)
        torch.testing.assert_close(output.t0[:, :3], original.t0)
        self.assertTrue(torch.isneginf(output.t0[:, 3:]).all())

    def test_video_pipeline_only_reads_frames_in_the_requested_partition(self):
        for index in self.frames.train.indices:
            self.frames.samples[index].image_path.unlink()
        pipeline = VideoPipeline(
            self.method(),
            encoder=self.encoder,
            cache_dir=self.root / "cache",
            batch_size=8,
            num_workers=0,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.predict(self.frames.test)
        expected = {
            (self.frames.samples[index].case_id, self.frames.samples[index].frame_index)
            for index in self.frames.test.indices
        }
        self.assertEqual(set(result.identifiers), expected)
        self.assertEqual(set(result.t0), set(case_ids(self.frames.test)))

    def test_video_pipeline_rejects_partial_sequences(self):
        pipeline = VideoPipeline(
            self.method(),
            encoder=self.encoder,
            cache_dir=self.root / "cache",
            batch_size=8,
            num_workers=0,
        )
        partial = Subset(self.frames, [0])
        with self.assertRaisesRegex(ValueError, "requires all frames"):
            pipeline.predict(partial)

    def test_joint_loss_ignores_padding_and_missing_events(self):
        criterion = VideoLoss(positive_weights=torch.ones(5), t0_weight=1)
        quality = torch.randn(2, 4, 5, requires_grad=True)
        event = torch.randn(2, 4, requires_grad=True)
        mask = torch.tensor([[True, True, False, False], [True] * 4])
        targets = torch.zeros_like(quality)
        t0 = torch.tensor([-1, 2])
        logits = VideoLogits(quality, event.masked_fill(~mask, float("-inf")))
        loss = criterion(logits, targets, t0, mask)
        changed_quality = quality.detach().clone()
        changed_quality[~mask] = 1000
        torch.testing.assert_close(
            loss, criterion(VideoLogits(changed_quality, logits.t0), targets, t0, mask)
        )
        loss.backward()
        self.assertEqual(quality.grad[~mask].abs().sum().item(), 0)
        self.assertEqual(event.grad[0].abs().sum().item(), 0)
        self.assertGreater(event.grad[1].abs().sum().item(), 0)
        missing = criterion(logits, targets, torch.tensor([-1, -1]), mask)
        self.assertTrue(torch.isfinite(missing))

    def test_loss_components_preserve_weighting_and_missing_event_normalization(self):
        criterion = VideoLoss(positive_weights=torch.ones(5), t0_weight=0.25)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        logits = VideoLogits(
            torch.zeros(2, 3, 5),
            torch.zeros(2, 3).masked_fill(~mask, float("-inf")),
        )
        targets = torch.zeros(2, 3, 5)
        components = criterion.components(logits, targets, torch.tensor([-1, 1]), mask)

        self.assertAlmostEqual(components["quality_loss"].item(), np.log(2), places=6)
        self.assertAlmostEqual(components["t0_loss"].item(), np.log(3) / 2, places=6)
        torch.testing.assert_close(
            components["loss"],
            components["quality_loss"] + 0.25 * components["t0_loss"],
        )
        missing = criterion.components(logits, targets, torch.tensor([-1, -1]), mask)
        self.assertEqual(missing["t0_loss"].item(), 0)
        torch.testing.assert_close(missing["loss"], missing["quality_loss"])

    def test_epoch_diagnostics_weight_uneven_batches_by_video_count(self):
        method = self.method()
        criterion = VideoLoss(positive_weights=torch.ones(5), t0_weight=0.25)
        videos = Subset(self.videos, [0, 1, 2])
        with contextlib.redirect_stdout(io.StringIO()):
            split_batches = method._epoch(
                DataLoader(videos, batch_size=2, collate_fn=pad_videos), criterion
            )
            single_batch = method._epoch(
                DataLoader(videos, batch_size=3, collate_fn=pad_videos), criterion
            )
        for name in ("loss", "quality_loss", "t0_loss"):
            self.assertAlmostEqual(split_batches[name], single_batch[name], places=6)
        self.assertAlmostEqual(
            split_batches["loss"],
            split_batches["quality_loss"] + 0.25 * split_batches["t0_loss"],
            places=6,
        )

    def test_resnet_is_pretrained_frozen_and_stays_in_eval_mode(self):
        backbone = resnet18(weights=None)
        with patch(
            "methods.video_tcn.model.resnet18", return_value=backbone
        ) as builder:
            encoder = ResNet18Encoder(ResNet18_Weights.IMAGENET1K_V1)
        builder.assert_called_once_with(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
        before = encoder.backbone.bn1.running_mean.clone()
        encoder.train()
        features = encoder(torch.randn(2, 3, 32, 32))
        self.assertEqual(features.shape, (2, 512))
        self.assertFalse(features.requires_grad)
        torch.testing.assert_close(before, encoder.backbone.bn1.running_mean)

    def test_feature_cache_reuses_only_matching_sources_and_encoder(self):
        options = dict(
            cache_dir=self.root / "cache",
            batch_size=8,
            num_workers=0,
            device=torch.device("cpu"),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            original = extract_video_features(self.encoder, self.frames, **options)
            with patch.object(
                self.encoder, "forward", side_effect=AssertionError("cache miss")
            ):
                cached = extract_video_features(self.encoder, self.frames, **options)
            for case in original:
                torch.testing.assert_close(original[case], cached[case])
            self.encoder.cache_key = "new-encoder"
            with patch.object(
                self.encoder, "forward", wraps=self.encoder.forward
            ) as encode:
                extract_video_features(self.encoder, self.frames, **options)
                self.assertTrue(encode.called)

    def test_training_checkpoint_roundtrip_and_event_evaluation(self):
        method = self.method()
        checkpoint = self.root / "best.pt"
        criterion = VideoLoss(positive_weights=torch.ones(5), t0_weight=0.25)
        with contextlib.redirect_stdout(io.StringIO()):
            history = method.fit(
                DataLoader(self.videos.train, batch_size=3, collate_fn=pad_videos),
                DataLoader(self.videos.test, batch_size=2, collate_fn=pad_videos),
                optimizer=torch.optim.Adam(method.model.parameters(), lr=0.001),
                criterion=criterion,
                num_epochs=2,
                checkpoint_path=checkpoint,
            )
        method.threshold = [0.1, 0.2, 0.3, 0.4, 0.5]
        method.save(checkpoint)
        restored = VideoTCNMethod.from_checkpoint(
            checkpoint, device=torch.device("cpu")
        )
        before = method.predict(self.videos[1]["features"])
        after = restored.predict(self.videos[1]["features"])
        np.testing.assert_array_equal(before.labels, after.labels)
        np.testing.assert_allclose(before.t0_scores, after.t0_scores)
        self.assertAlmostEqual(float(after.t0_scores.sum()), 1, places=6)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline = VideoPipeline(
                method,
                encoder=self.encoder,
                cache_dir=self.root / "cache",
                batch_size=8,
                num_workers=0,
            )
            selected_frames = list(
                self.frames.videos[0].indices + self.frames.videos[1].indices
            )
            result = evaluate(
                pipeline,
                Subset(self.frames, selected_frames),
                output_dir=self.root / "evaluation",
                split_name="validation",
                make_plots=False,
            )
        self.assertEqual(result.predictions.shape, (7, 5))
        self.assertEqual(result.t0_metrics["annotated_videos"], 1)
        self.assertIn(history["best_epoch"], (1, 2))
        for phase in ("train", "validation"):
            self.assertEqual(len(history[f"{phase}_quality_loss"]), 2)
            self.assertEqual(len(history[f"{phase}_t0_loss"]), 2)
            self.assertEqual(len(history[f"{phase}_t0_mae"]), 2)
            self.assertEqual(len(history[f"{phase}_t0_bias"]), 2)
            np.testing.assert_allclose(
                history[f"{phase}_loss"],
                np.array(history[f"{phase}_quality_loss"])
                + 0.25 * np.array(history[f"{phase}_t0_loss"]),
                rtol=1e-6,
            )
        self.assertTrue((self.root / "evaluation/t0_scores.csv").is_file())

    def test_tuning_tests_only_the_selected_checkpoint_after_all_trials(self):
        from experiments import common
        from experiments.video_tcn import training
        from experiments.video_tcn_tune import experiment as tuning

        output = self.root / "tuning"
        output.mkdir()
        candidates = (
            tuning.Candidate(
                width=8, dropout=0.1, learning_rate=1e-3, weight_decay=1e-3
            ),
            tuning.Candidate(
                width=4, dropout=0.5, learning_rate=3e-4, weight_decay=1e-2
            ),
        )
        run_trial = tuning._run_trial
        transform = VideoPipeline.transform
        completed_trials = []
        transformed_cases = []
        test_cases = set(case_ids(self.frames.test))

        def scored_trial(*args, **kwargs):
            row = run_trial(*args, **kwargs)
            # Force the earlier checkpoint to win; the final trial must be discarded.
            row["validation_loss"] = 0.1 + len(completed_trials)
            completed_trials.append(row)
            return row

        def checked_transform(pipeline, dataset):
            cases = set(case_ids(dataset))
            if cases & test_cases:
                self.assertEqual(cases, test_cases)
                self.assertEqual(len(completed_trials), len(candidates))
                self.assertTrue((output / "selection.json").is_file())
            transformed_cases.append(cases)
            return transform(pipeline, dataset)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", SLURM_CPUS_PER_TASK="2"))
            stack.enter_context(
                patch.multiple(
                    tuning,
                    CANDIDATES=candidates,
                    MAX_EPOCHS=2,
                    EARLY_STOPPING_PATIENCE=1,
                    DILATIONS=(1, 2),
                    FEATURE_BATCH_SIZE=8,
                    MAX_DATA_WORKERS=0,
                    FEATURE_CACHE=self.root / "cache",
                )
            )
            stack.enter_context(
                patch.object(tuning, "create_run_dir", return_value=output)
            )
            stack.enter_context(
                patch.object(tuning, "ResNet18Encoder", return_value=self.encoder)
            )
            stack.enter_context(
                patch.object(tuning, "_run_trial", side_effect=scored_trial)
            )
            stack.enter_context(
                patch.object(VideoPipeline, "transform", new=checked_transform)
            )
            threshold_selection = stack.enter_context(
                patch.object(
                    training, "tune_thresholds", wraps=training.tune_thresholds
                )
            )
            final_test = stack.enter_context(
                patch.object(common, "test", wraps=common.test)
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            method, trials, result = tuning.run({"root": self.root}, final_test=True)

        self.assertEqual(len(trials), 2)
        final_test.assert_called_once()
        self.assertEqual(
            sum(bool(cases & test_cases) for cases in transformed_cases), 1
        )
        self.assertEqual(threshold_selection.call_count, 2)
        validation_cases = [
            set(case_ids(call.args[1])) for call in threshold_selection.call_args_list
        ]
        self.assertEqual(validation_cases[0], validation_cases[1])
        self.assertFalse(validation_cases[0] & test_cases)
        selection = json.loads((output / "selection.json").read_text())
        self.assertEqual(selection["trial"], "01")
        self.assertEqual(method.architecture["width"], candidates[0].width)
        for filename in (
            "best_video_tcn.pt",
            "history.json",
            "thresholds.json",
            "splits.csv",
        ):
            self.assertEqual(
                (output / filename).read_bytes(),
                (output / "trials/01" / filename).read_bytes(),
            )
        with (output / "trials.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([row["trial"] for row in rows], ["01", "02"])
        self.assertEqual(result.predictions.shape[0], len(self.frames.test))
        self.assertTrue((output / "test/t0_errors.png").is_file())
        check_checkpoint_split(self.frames, output / "best_video_tcn.pt")

    def test_complete_experiment_keeps_test_videos_out_of_threshold_selection(self):
        from experiments.video_tcn import experiment as video_tcn
        from experiments.video_tcn import training

        output = self.root / "run"
        output.mkdir()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", SLURM_CPUS_PER_TASK="2"))
            stack.enter_context(
                patch.multiple(
                    video_tcn,
                    NUM_EPOCHS=1,
                    HIDDEN_WIDTH=8,
                    DILATIONS=(1, 2),
                    FEATURE_BATCH_SIZE=8,
                    MAX_DATA_WORKERS=0,
                    FEATURE_CACHE=self.root / "cache",
                )
            )
            stack.enter_context(
                patch.object(video_tcn, "create_run_dir", return_value=output)
            )
            stack.enter_context(
                patch.object(video_tcn, "ResNet18Encoder", return_value=self.encoder)
            )
            select = stack.enter_context(
                patch.object(
                    training, "tune_thresholds", wraps=training.tune_thresholds
                )
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            method, history, result = video_tcn.run(
                {"root": self.root}, final_test=True
            )
        validation = select.call_args.args[1]
        self.assertFalse(set(case_ids(validation)) & set(case_ids(self.videos.test)))
        self.assertEqual(history["best_epoch"], 1)
        self.assertEqual(
            result.predictions.shape[0],
            sum(len(v["features"]) for v in self.videos.test),
        )
        self.assertTrue((output / "test/roc_curves.png").is_file())
        self.assertTrue((output / "test/t0_errors.png").is_file())
        self.assertTrue((output / "loss_curves.png").is_file())
        self.assertEqual(json.loads((output / "history.json").read_text()), history)
        self.assertEqual(
            check_checkpoint_split(self.videos, output / "best_video_tcn.pt"),
            output / "splits.csv",
        )
        settings = json.loads((output / "settings.json").read_text())
        self.assertTrue(settings["encoder_frozen"])
        self.assertEqual(len(method.threshold), 5)

        from experiments.video_tcn import evaluate as video_tcn_evaluate

        evaluation_dir = self.root / "checkpoint_evaluation"
        evaluation_dir.mkdir()
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(video_tcn_evaluate, "FEATURE_CACHE", self.root / "cache")
            )
            stack.enter_context(
                patch.object(
                    video_tcn_evaluate, "create_run_dir", return_value=evaluation_dir
                )
            )
            stack.enter_context(
                patch.object(
                    video_tcn_evaluate, "ResNet18Encoder", return_value=self.encoder
                )
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            reloaded = video_tcn_evaluate.run(
                {"root": self.root},
                checkpoint_path=output / "best_video_tcn.pt",
                final_test=True,
            )
        np.testing.assert_array_equal(result.predictions, reloaded.predictions)
        self.assertEqual(result.t0_metrics, reloaded.t0_metrics)

    def test_resolve_past_steps_validates_kernel_and_offset(self):
        self.assertEqual(resolve_past_steps(3), 1)
        self.assertEqual(resolve_past_steps(5), 2)
        self.assertEqual(resolve_past_steps(5, 3), 3)
        self.assertEqual(resolve_past_steps(5, 4), 4)
        for bad_args in ((4, None), (0, None), (5, -1), (5, 5)):
            with self.subTest(bad_args=bad_args), self.assertRaises(ValueError):
                resolve_past_steps(*bad_args)

    def test_past_shifted_kernel_controls_future_lookahead_and_padding(self):
        sequence = torch.randn(1, 7, 16)
        mask = torch.ones(1, 7, dtype=torch.bool)
        for past_steps in (2, 3, 4):
            model = TemporalCNN(
                feature_size=16,
                width=8,
                dilations=(1,),
                dropout=0,
                num_labels=5,
                kernel_size=5,
                past_steps=past_steps,
            ).eval()
            padded = torch.cat([sequence, torch.zeros(1, 5, 16)], dim=1)
            padded_mask = torch.arange(12).unsqueeze(0) < 7
            torch.testing.assert_close(
                model(padded, padded_mask).quality[:, :7],
                model(sequence, mask).quality,
            )

        # With single block k=5, past=3, future reach is 1 frame: changing t+2 does not change t.
        shifted = TemporalCNN(
            feature_size=16,
            width=8,
            dilations=(1,),
            dropout=0,
            num_labels=5,
            kernel_size=5,
            past_steps=3,
        ).eval()
        base = shifted(sequence, mask)
        future_perturbed = sequence.clone()
        future_perturbed[:, 4:, :] += 5.0
        perturbed = shifted(future_perturbed, mask)
        torch.testing.assert_close(perturbed.quality[:, :3], base.quality[:, :3])
        self.assertFalse(torch.allclose(perturbed.quality[:, 3], base.quality[:, 3]))

    def test_temporal_checkpoint_loads_legacy_and_custom_kernel(self):
        method = VideoTCNMethod(
            width=8,
            dilations=(1, 2),
            dropout=0.1,
            threshold=0.5,
            device=torch.device("cpu"),
            kernel_size=5,
            past_steps=3,
        )
        checkpoint_path = self.root / "custom_kernel.pt"
        method.save(checkpoint_path)
        reloaded = VideoTCNMethod.from_checkpoint(
            checkpoint_path, device=torch.device("cpu")
        )
        self.assertEqual(reloaded.architecture["kernel_size"], 5)
        self.assertEqual(reloaded.architecture["past_steps"], 3)

        legacy_method = VideoTCNMethod(
            width=8,
            dilations=(1, 2),
            dropout=0.1,
            threshold=0.5,
            device=torch.device("cpu"),
        )
        legacy_path = self.root / "legacy_kernel.pt"
        legacy_method.save(legacy_path)
        legacy_payload = torch.load(legacy_path, map_location="cpu")
        legacy_payload["architecture"].pop("kernel_size")
        legacy_payload["architecture"].pop("past_steps")
        torch.save(legacy_payload, legacy_path)
        restored_legacy = VideoTCNMethod.from_checkpoint(
            legacy_path, device=torch.device("cpu")
        )
        self.assertEqual(restored_legacy.architecture["kernel_size"], 3)
        self.assertEqual(restored_legacy.architecture["past_steps"], 1)
        self.assertEqual(restored_legacy.architecture["padding_mode"], "zeros")
        self.assertFalse(restored_legacy.architecture["use_temporal_diff"])

    def test_replicate_padding_and_temporal_diff_preserve_mask_and_shift_equivariance(
        self,
    ):
        model = TemporalCNN(
            feature_size=8,
            width=4,
            dilations=(1, 2),
            dropout=0,
            num_labels=5,
            kernel_size=5,
            past_steps=2,
            padding_mode="replicate",
            use_temporal_diff=True,
        ).eval()
        sequence = torch.randn(1, 6, 8)
        mask = torch.ones(1, 6, dtype=torch.bool)
        padded = torch.cat([sequence, torch.zeros(1, 5, 8)], dim=1)
        padded_mask = torch.arange(11).unsqueeze(0) < 6
        out_short = model(sequence, mask)
        out_padded = model(padded, padded_mask)
        torch.testing.assert_close(out_padded.quality[:, :6], out_short.quality)
        torch.testing.assert_close(out_padded.t0[:, :6], out_short.t0)

        # Shift equivariance: prepending steady pre-start copies of frame 0 shifts single-block t0 outputs identically.
        local_model = TemporalCNN(
            feature_size=8,
            width=4,
            dilations=(1,),
            dropout=0,
            num_labels=5,
            kernel_size=5,
            past_steps=2,
            padding_mode="replicate",
            use_temporal_diff=True,
        ).eval()
        shift = 12
        shifted = torch.cat([sequence[:, :1, :].expand(1, shift, -1), sequence], dim=1)
        shifted_mask = torch.ones(1, 6 + shift, dtype=torch.bool)
        torch.testing.assert_close(
            local_model(shifted, shifted_mask).t0[:, shift:],
            local_model(sequence, mask).t0,
        )

        with self.assertRaises(ValueError):
            TemporalCNN(
                feature_size=8,
                width=4,
                dilations=(1,),
                dropout=0,
                num_labels=5,
                padding_mode="invalid",
            )

    def test_distance_aware_t0_loss_and_expected_decoding(self):
        criterion = VideoLoss(
            positive_weights=torch.ones(5),
            t0_weight=1.0,
            quality_weight=0.0,
            t0_l1_weight=0.5,
            t0_gaussian_sigma=1.0,
        )
        targets = torch.zeros(1, 6, 5)
        mask = torch.ones(1, 6, dtype=torch.bool)
        t0 = torch.tensor([1])
        quality = torch.zeros(1, 6, 5, requires_grad=True)
        near_logits = torch.tensor(
            [[-5.0, -5.0, 5.0, -5.0, -5.0, -5.0]], requires_grad=True
        )
        far_logits = torch.tensor(
            [[-5.0, -5.0, -5.0, -5.0, -5.0, 5.0]], requires_grad=True
        )
        near_loss = criterion(VideoLogits(quality, near_logits), targets, t0, mask)
        far_loss = criterion(VideoLogits(quality, far_logits), targets, t0, mask)
        self.assertLess(near_loss.item(), far_loss.item())

        # Missing-t0 batch with quality_weight=0 still supports backward cleanly.
        unlabelled = criterion(
            VideoLogits(quality, near_logits), targets, torch.tensor([-1]), mask
        )
        unlabelled.backward()

        probs = torch.tensor([[0.40, 0.05, 0.10, 0.45]])
        self.assertEqual(select_t0_positions(probs, mode="argmax").item(), 3)
        self.assertEqual(select_t0_positions(probs, mode="expected").item(), 2)
        early_spike = torch.tensor([[0.45, 0.05, 0.25, 0.25]])
        self.assertEqual(select_t0_positions(early_spike, mode="argmax").item(), 0)
        self.assertEqual(select_t0_positions(early_spike, mode="expected").item(), 1)

    def test_method_roundtrip_with_replicate_diff_and_expected_prediction(self):
        method = VideoTCNMethod(
            width=8,
            dilations=(1, 2),
            dropout=0.1,
            threshold=0.5,
            device=torch.device("cpu"),
            kernel_size=5,
            past_steps=2,
            padding_mode="replicate",
            use_temporal_diff=True,
            t0_prediction="expected",
        )
        path = self.root / "advanced.pt"
        method.save(path)
        reloaded = VideoTCNMethod.from_checkpoint(path, device=torch.device("cpu"))
        self.assertEqual(reloaded.architecture["padding_mode"], "replicate")
        self.assertTrue(reloaded.architecture["use_temporal_diff"])
        self.assertEqual(reloaded.t0_prediction, "expected")

    def test_shift_training_batch_shifts_only_annotated_videos(self):
        from experiments.dinov2_t0_tune.experiment import shift_training_batch

        torch.manual_seed(0)
        videos = [
            {
                "case_id": "a",
                "features": torch.randn(4, 8),
                "target": torch.zeros(4, 5),
                "frame_index": torch.arange(1, 5),
                "t0": 1,
            },
            {
                "case_id": "b",
                "features": torch.randn(4, 8),
                "target": torch.zeros(4, 5),
                "frame_index": torch.arange(1, 5),
                "t0": -1,
            },
        ]
        batch = shift_training_batch(videos, shift_max=10)
        self.assertGreaterEqual(batch["t0"][0].item(), 1)
        self.assertEqual(batch["t0"][1].item(), -1)
        self.assertEqual(batch["mask"][1].sum().item(), 4)


if __name__ == "__main__":
    unittest.main()
