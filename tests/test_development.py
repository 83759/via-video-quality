"""Development predictions stay on validation; only explicit testing reads holdout."""

import contextlib
import csv
import importlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image
from torch import nn

import main
from data import TARGET_NAMES, CervixQualityDataset
from experiments import common
from experiments.common import case_ids, load_split
from methods.frame_pipeline import FrameInputs


@contextlib.contextmanager
def temporal_modules(family="resnet"):
    """Isolate orchestration from the optional pretrained encoder dependency.

    For ResNet control tests without torchvision, supply import symbols only.
    DINO tests require the real torchvision installation. Constructing a stub encoder
    still fails: tests must inject FixtureEncoder. Real TCN layers, training,
    losses, checkpoints, threshold search, and evaluation remain in use.
    This does not verify torchvision integration or its pretrained weights.
    """
    modules = {}
    if family == "resnet" and importlib.util.find_spec("torchvision") is None:
        torchvision = types.ModuleType("torchvision")
        torchvision.__path__ = []
        models = types.ModuleType("torchvision.models")
        models.ResNet18_Weights = types.SimpleNamespace(IMAGENET1K_V1=object())
        models.resnet18 = Mock(side_effect=AssertionError("Use the fixture encoder"))
        modules = {"torchvision": torchvision, "torchvision.models": models}
    with patch.dict(sys.modules, modules):
        name = "dinov2_tcn" if family == "dinov2" else "video_tcn"
        yield (
            importlib.import_module(f"experiments.{name}.experiment"),
            importlib.import_module(f"experiments.{name}_tune.experiment"),
        )


class FixtureEncoder(nn.Module):
    cache_key = "development-fixture"

    def __init__(self, feature_size=512):
        super().__init__()
        self.feature_size = feature_size
        self.cache_key = f"development-fixture-{feature_size}"

    @staticmethod
    def preprocess(image):
        pixels = np.array(image, dtype=np.float32) / 255
        return torch.from_numpy(pixels).permute(2, 0, 1)

    def forward(self, images):
        return images.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, self.feature_size)


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        with (self.root / "annotations_frames.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "frame", *TARGET_NAMES])
            for number in range(10):
                case = f"fixture_{number}"
                (self.root / case).mkdir()
                for frame in range(1, 4):
                    Image.new("RGB", (16, 16), (frame * 60, number * 20, 30)).save(
                        self.root / case / f"frame_{frame:03d}.jpg"
                    )
                    writer.writerow([case, frame, *([frame % 2] * 5)])
        with (self.root / "annotations_exams.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "t0"])
            writer.writerows((f"fixture_{number}", 2) for number in range(10))
        self.dataset = CervixQualityDataset(self.root)
        self.test_cases = set(case_ids(self.dataset.test))
        self.output = self.root / "run"
        self.output.mkdir()
        self.allow_test = False
        self.test_calls = 0
        self.threshold_cases = []

    def guard_frames(self, stack):
        getitem = FrameInputs.__getitem__

        def checked(inputs, index):
            if inputs.samples[index].case_id in self.test_cases:
                self.assertTrue(self.allow_test, "Holdout image read before opt-in")
            return getitem(inputs, index)

        stack.enter_context(patch.object(FrameInputs, "__getitem__", new=checked))
        stack.enter_context(patch.dict("os.environ", SLURM_CPUS_PER_TASK="2"))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def guard_selection(self, stack, module):
        select = module.tune_thresholds

        def checked(method, validation, **options):
            inputs = getattr(validation, "dataset", validation)
            # A video Subset owns its indices; a frame DataLoader owns FrameInputs.
            if not hasattr(validation, "batch_size"):
                inputs = validation
            cases = set(case_ids(inputs))
            saved_validation = load_split(
                self.dataset, self.output / "splits.csv", "validation"
            )
            expected = set(case_ids(saved_validation))
            self.assertEqual(cases, expected)
            self.assertFalse(cases & self.test_cases)
            self.threshold_cases.append(cases)
            return select(method, validation, **options)

        stack.enter_context(
            patch.object(module, "tune_thresholds", side_effect=checked)
        )

    def guard_final_test(self, stack, checkpoint, final_test, *, completed=None):
        evaluate_test = common.test

        def checked(pipeline, dataset, **options):
            self.assertTrue(final_test, "Default run requested test evaluation")
            if completed is not None:
                self.assertEqual(len(completed), 2)
                self.assertEqual(pipeline.method.architecture["width"], 4)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            for name, value in pipeline.method.model.state_dict().items():
                torch.testing.assert_close(value.cpu(), saved["state_dict"][name])
            self.assertEqual(pipeline.method.threshold, saved["threshold"])
            self.test_calls += 1
            self.allow_test = True
            return evaluate_test(pipeline, dataset, make_plots=False, **options)

        stack.enter_context(patch.object(common, "test", side_effect=checked))

    def assert_outputs(self, result, final_test, checkpoint):
        validation = load_split(self.dataset, self.output / "splits.csv", "validation")
        with (self.output / "validation/predictions.csv").open() as source:
            rows = list(csv.DictReader(source))
        cases = {row["case_id"] for row in rows}
        self.assertEqual(cases, set(case_ids(validation)))
        self.assertEqual(
            {(row["case_id"], int(row["frame_index"])) for row in rows},
            {
                (
                    self.dataset.samples[index].case_id,
                    self.dataset.samples[index].frame_index,
                )
                for index in validation.indices
            },
        )
        self.assertEqual(len(rows), len(validation) * len(TARGET_NAMES))
        self.assertFalse(cases & self.test_cases)
        self.assertEqual(self.test_calls, int(final_test))
        self.assertEqual((self.output / "test").exists(), final_test)
        settings = json.loads((self.output / "settings.json").read_text())
        self.assertEqual(settings["final_test"], final_test)
        self.assertEqual(settings["validation_metrics"], "development_fitted")
        self.assertTrue(checkpoint.is_file())
        self.assertTrue((self.output / "history.json").is_file())
        self.assertTrue((self.output / "thresholds.json").is_file())
        expected_frames = len(self.dataset.test) if final_test else len(validation)
        self.assertEqual(result.predictions.shape, (expected_frames, 5))
        if final_test:
            with (self.output / "test/predictions.csv").open() as source:
                self.assertEqual(
                    {row["case_id"] for row in csv.DictReader(source)}, self.test_cases
                )

    def run_cnn(self, name, final_test):
        from experiments import cnn_training

        module = importlib.import_module(f"experiments.{name}.experiment")
        checkpoint = self.output / "best_cnn.pt"
        with contextlib.ExitStack() as stack:
            self.guard_frames(stack)
            self.guard_selection(stack, cnn_training)
            self.guard_final_test(stack, checkpoint, final_test)
            stack.enter_context(
                patch.multiple(
                    module,
                    IMAGE_SIZE=(16, 16),
                    NUM_EPOCHS=1,
                    BATCH_SIZE=4,
                    MAX_DATA_WORKERS=0,
                )
            )
            stack.enter_context(
                patch.object(cnn_training, "create_run_dir", return_value=self.output)
            )
            method, _, result = module.run({"root": self.root}, final_test=final_test)
            restored = module.build_method(device=torch.device("cpu"))
            restored.load(checkpoint)
        self.assert_outputs(result, final_test, checkpoint)
        self.assertEqual(method.threshold, restored.threshold)
        self.assertEqual(len(self.threshold_cases), 1)

    def test_standard_default_is_validation_only(self):
        self.run_cnn("cnn", False)

    def test_branched_default_is_validation_only(self):
        self.run_cnn("branched_cnn", False)

    def test_standard_final_test_uses_selected_checkpoint(self):
        self.run_cnn("cnn", True)

    def test_branched_final_test_uses_selected_checkpoint(self):
        self.run_cnn("branched_cnn", True)

    def test_checkpoint_evaluation_restores_thresholds_with_opt_in(self):
        from experiments.cnn import evaluate

        self.run_cnn("cnn", False)
        checkpoint = self.output / "best_cnn.pt"
        destination = self.root / "checkpoint_evaluation"
        destination.mkdir()
        saved_checkpoint = checkpoint.read_bytes()
        with contextlib.ExitStack() as stack:
            self.guard_frames(stack)
            stack.enter_context(
                patch(
                    "methods.torch_method.TorchMethod.fit",
                    side_effect=AssertionError(
                        "Checkpoint evaluation must not retrain"
                    ),
                )
            )
            stack.enter_context(
                patch(
                    "experiments.thresholds.select_thresholds",
                    side_effect=AssertionError(
                        "Checkpoint evaluation must not tune thresholds"
                    ),
                )
            )
            stack.enter_context(
                patch.object(evaluate, "create_run_dir", return_value=destination)
            )
            self.allow_test = True
            result = evaluate.run(
                {"root": self.root}, checkpoint_path=checkpoint, final_test=True
            )
        self.assertEqual(checkpoint.read_bytes(), saved_checkpoint)
        thresholds = torch.load(checkpoint, map_location="cpu", weights_only=True)[
            "threshold"
        ]
        np.testing.assert_array_equal(
            result.predictions, (result.scores >= thresholds).astype(np.int64)
        )
        self.assertEqual(result.predictions.shape, (len(self.dataset.test), 5))
        self.assertTrue((destination / "test/metrics_summary.csv").is_file())
        settings = json.loads((destination / "settings.json").read_text())
        self.assertTrue(settings["final_test"])

    def run_temporal(self, final_test, *, tuning, family="resnet"):
        with (
            temporal_modules(family) as (video, search),
            contextlib.ExitStack() as stack,
        ):
            module = search if tuning else video
            dino = family == "dinov2"
            checkpoint = self.output / (
                "best_dinov2_tcn.pt" if dino else "best_video_tcn.pt"
            )
            completed = [] if tuning else None
            self.guard_frames(stack)
            from experiments.video_tcn import training

            self.guard_selection(stack, training)
            self.guard_final_test(stack, checkpoint, final_test, completed=completed)
            stack.enter_context(
                patch.object(
                    module,
                    "DINOv2Encoder" if dino else "ResNet18Encoder",
                    return_value=FixtureEncoder(384 if dino else 512),
                )
            )
            stack.enter_context(
                patch.object(module, "create_run_dir", return_value=self.output)
            )
            stack.enter_context(
                patch.multiple(
                    module,
                    DILATIONS=(1, 2),
                    MAX_DATA_WORKERS=0,
                    FEATURE_CACHE=self.root / "cache",
                )
            )
            if tuning:
                stack.enter_context(
                    patch.multiple(
                        module,
                        MAX_EPOCHS=1,
                        CANDIDATES=(
                            module.Candidate(4, 0.1, 1e-3, 1e-4),
                            module.Candidate(8, 0.1, 1e-3, 1e-4),
                        ),
                    )
                )
                trial = module._run_trial

                def ranked_trial(*args, **options):
                    row = trial(*args, **options)
                    row["validation_loss"] = 0.1 + len(completed)
                    completed.append(row)
                    return row

                stack.enter_context(
                    patch.object(module, "_run_trial", side_effect=ranked_trial)
                )
            else:
                stack.enter_context(
                    patch.multiple(module, NUM_EPOCHS=1, HIDDEN_WIDTH=4)
                )
            method, _, result = module.run({"root": self.root}, final_test=final_test)
            self.assert_outputs(result, final_test, checkpoint)
            self.assertEqual(len(self.threshold_cases), 2 if tuning else 1)
            if tuning:
                selection = json.loads((self.output / "selection.json").read_text())
                self.assertEqual(selection["trial"], "01")
                self.assertEqual(method.architecture["width"], 4)
                self.assertEqual(
                    checkpoint.read_bytes(),
                    (self.output / "trials/01" / checkpoint.name).read_bytes(),
                )
                self.assertFalse(list((self.output / "trials").glob("*/test")))

    def test_temporal_default_does_not_read_holdout(self):
        self.run_temporal(False, tuning=False)

    def test_temporal_final_test_uses_selected_checkpoint(self):
        self.run_temporal(True, tuning=False)

    def test_tuning_default_does_not_read_holdout(self):
        self.run_temporal(False, tuning=True)

    def test_tuning_final_test_uses_only_selected_winner(self):
        self.run_temporal(True, tuning=True)

    def test_dino_default_does_not_read_holdout(self):
        self.run_temporal(False, tuning=False, family="dinov2")

    def test_dino_final_test_uses_selected_checkpoint(self):
        self.run_temporal(True, tuning=False, family="dinov2")

    def test_dino_tuning_default_does_not_read_holdout(self):
        self.run_temporal(False, tuning=True, family="dinov2")

    def test_dino_tuning_final_test_uses_only_selected_winner(self):
        self.run_temporal(True, tuning=True, family="dinov2")

    def test_dino_checkpoint_evaluation_requires_opt_in_without_training(self):
        with temporal_modules("dinov2"):
            self.run_temporal(False, tuning=False, family="dinov2")
            evaluate = importlib.import_module("experiments.dinov2_tcn.evaluate")
            checkpoint = self.output / "best_dinov2_tcn.pt"
            before = checkpoint.read_bytes()
            destination = self.root / "dino_evaluation"
            destination.mkdir()
            with contextlib.ExitStack() as stack:
                self.guard_frames(stack)
                stack.enter_context(
                    patch.object(
                        evaluate, "DINOv2Encoder", return_value=FixtureEncoder(384)
                    )
                )
                stack.enter_context(
                    patch.object(evaluate, "create_run_dir", return_value=destination)
                )
                stack.enter_context(
                    patch.object(evaluate, "FEATURE_CACHE", self.root / "eval_cache")
                )
                stack.enter_context(
                    patch(
                        "methods.torch_method.TorchMethod.fit",
                        side_effect=AssertionError(
                            "Checkpoint evaluation must not retrain"
                        ),
                    )
                )
                stack.enter_context(
                    patch(
                        "experiments.thresholds.select_thresholds",
                        side_effect=AssertionError(
                            "Evaluation must not tune thresholds"
                        ),
                    )
                )
                with self.assertRaisesRegex(ValueError, "--final-test"):
                    evaluate.run({"root": self.root}, checkpoint_path=checkpoint)
                self.allow_test = True
                result = evaluate.run(
                    {"root": self.root}, checkpoint_path=checkpoint, final_test=True
                )
            self.assertEqual(checkpoint.read_bytes(), before)
            threshold = torch.load(checkpoint, map_location="cpu", weights_only=True)[
                "threshold"
            ]
            np.testing.assert_array_equal(
                result.predictions, (result.scores >= threshold).astype(np.int64)
            )
            self.assertEqual(result.predictions.shape, (len(self.dataset.test), 5))
            self.assertTrue((destination / "test/metrics_summary.csv").is_file())

    def test_dummy_smoke_check_uses_only_development(self):
        from experiments.dummy import experiment

        with contextlib.ExitStack() as stack:
            self.guard_frames(stack)
            stack.enter_context(
                patch.object(experiment, "create_run_dir", return_value=self.output)
            )
            experiment.run({"root": self.root})
        with (self.output / "predictions.csv").open() as source:
            self.assertEqual(
                {row["case_id"] for row in csv.DictReader(source)},
                set(case_ids(self.dataset.train)),
            )


class DispatchTests(unittest.TestCase):
    def test_cli_forwards_opt_in_in_either_argument_order(self):
        for arguments, expected in (
            (["--experiment", "cnn"], False),
            (["--experiment", "cnn", "--final-test"], True),
            (["--final-test", "--experiment", "video_tcn_tune"], True),
        ):
            with self.subTest(arguments=arguments):
                experiment = Mock()
                with (
                    patch.object(sys, "argv", ["main.py", *arguments]),
                    patch.object(main, "load_config", return_value={"dataset": {}}),
                    patch.object(main, "import_module", return_value=experiment),
                ):
                    main.main()
                experiment.run.assert_called_once_with({}, final_test=expected)

    def test_test_only_commands_require_opt_in_before_loading_data(self):
        for name in (
            "cnn_evaluate",
            "video_tcn_evaluate",
            "dinov2_tcn_evaluate",
            "laplacian",
        ):
            with self.subTest(experiment=name):
                with (
                    patch.object(sys, "argv", ["main.py", "--experiment", name]),
                    patch.object(main, "load_config") as load,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    main.main()
                load.assert_not_called()

    def test_direct_test_only_calls_require_opt_in(self):
        from experiments.cnn import evaluate
        from experiments.laplacian import experiment

        for run in (evaluate.run, experiment.run):
            with self.assertRaisesRegex(ValueError, "--final-test"):
                run({})
        with temporal_modules():
            module = importlib.import_module("experiments.video_tcn.evaluate")
            with self.assertRaisesRegex(ValueError, "--final-test"):
                module.run({})


if __name__ == "__main__":
    unittest.main()
