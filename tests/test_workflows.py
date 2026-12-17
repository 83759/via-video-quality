"""Checks for method contracts, experiment splits, and shared evaluation."""

import contextlib
import csv
import io
import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import TARGET_NAMES, CervixQualityDataset, select_test_cases
from experiments.common import (
    case_ids,
    check_checkpoint_split,
    load_split,
    save_splits,
    split_cases,
    targets,
)
from methods.base import Predictions
from methods.branched_cnn import BranchedCNNMethod
from methods.cnn import CNNMethod
from methods.frame_pipeline import FramePipeline
from methods.laplacian.method import LaplacianMethod
from testing import evaluate
from testing import test as evaluate_test_set
from testing.metrics import compute_metrics


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rows, columns = np.indices((224, 224))
        self.sharp = Image.fromarray(
            (((rows // 8 + columns // 8) % 2) * 255).astype(np.uint8)
        )
        self.blurred = self.sharp.filter(ImageFilter.GaussianBlur(radius=4))
        with (self.root / "annotations_frames.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["case", "frame", *TARGET_NAMES])
            for case_index in range(6):
                case = f"case_{case_index}"
                (self.root / case).mkdir()
                for frame, image in enumerate((self.sharp, self.blurred), start=1):
                    image.save(self.root / case / f"frame_{frame:03d}.jpg")
                    writer.writerow(
                        [
                            case,
                            frame,
                            int(frame == 2),
                            0,
                            1,
                            case_index % 2,
                            int(frame == 1),
                        ]
                    )

    def tearDown(self):
        self.temporary.cleanup()

    def dataset(self, method):
        return CervixQualityDataset(self.root, transform=method.preprocess)

    def cnn(self):
        return CNNMethod(
            image_size=(16, 16),
            threshold=0.5,
            dropout=0.5,
            device=torch.device("cpu"),
        )

    def test_shared_split_is_complete_disjoint_and_independent_of_method(self):
        cnn_data = self.dataset(self.cnn())
        laplacian_data = self.dataset(
            LaplacianMethod(image_size=(32, 32), threshold=50)
        )
        self.assertEqual(len(set(case_ids(cnn_data.test))), 1)
        self.assertEqual(len(set(case_ids(cnn_data.train))), 5)
        self.assertFalse(set(case_ids(cnn_data.train)) & set(case_ids(cnn_data.test)))
        self.assertEqual(
            sorted(cnn_data.train.indices + cnn_data.test.indices),
            list(range(len(cnn_data))),
        )
        self.assertEqual(case_ids(cnn_data.test), case_ids(laplacian_data.test))

        path = self.root / "annotations_frames.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n")
        reordered = self.dataset(self.cnn())
        self.assertEqual(case_ids(cnn_data.test), case_ids(reordered.test))

    def test_stratification_keeps_rare_labels_in_both_partitions(self):
        cases = [f"case_{index:03d}" for index in range(100)]
        frames = np.full(100, 10)
        positive = np.zeros((100, 5))
        for column, count in enumerate((40, 8, 20, 6, 60)):
            positive[:count, column] = 10 if column != 4 else 1
        selected = select_test_cases(cases, frames, positive)
        self.assertEqual(len(selected), 15)
        test_indices = [i for i, case in enumerate(cases) if case in selected]
        train_indices = [i for i, case in enumerate(cases) if case not in selected]
        for indices in (train_indices, test_indices):
            self.assertTrue((positive[indices].sum(axis=0) > 0).all())
            self.assertTrue(
                (positive[indices] < frames[indices, None]).any(axis=0).all()
            )
        actual = (positive[test_indices] > 0).sum(axis=0)
        expected = (positive > 0).sum(axis=0) * 0.15
        self.assertTrue((np.abs(actual - expected) <= 1).all())
        reversed_selection = select_test_cases(
            cases[::-1], frames[::-1], positive[::-1]
        )
        self.assertEqual(selected, reversed_selection)

    def test_single_class_and_single_video_split_handling(self):
        cases = [f"case_{index}" for index in range(20)]
        selected = select_test_cases(cases, np.ones(20), np.zeros((20, 5)))
        self.assertEqual(len(selected), 3)
        with self.assertRaisesRegex(ValueError, "At least two videos"):
            select_test_cases(["only_case"], [1], [[0] * 5])

    def test_checkpoint_split_rejects_old_or_changed_holdout(self):
        dataset = self.dataset(self.cnn())
        checkpoint = self.root / "checkpoint.pt"
        with self.assertRaisesRegex(ValueError, "retrain"):
            check_checkpoint_split(dataset, checkpoint)
        train, validation = split_cases(dataset.train, train_ratio=0.6, seed=7)
        path = self.root / "splits.csv"
        save_splits(path, train=train, validation=validation, test=dataset.test)
        self.assertEqual(check_checkpoint_split(dataset, checkpoint), path)
        save_splits(path, train=dataset.test, validation=validation, test=train)
        with self.assertRaisesRegex(ValueError, "different test split"):
            check_checkpoint_split(dataset, checkpoint)

    def test_laplacian_score_direction_and_threshold_boundary(self):
        method = LaplacianMethod(image_size=(224, 224), threshold=100)
        images = torch.stack(
            [method.preprocess(self.sharp), method.preprocess(self.blurred)]
        )
        result = method.predict(images)
        np.testing.assert_array_equal(result.labels, [[0], [1]])
        self.assertLess(result.scores[0, 0], result.scores[1, 0])
        boundary = LaplacianMethod(
            image_size=(224, 224), threshold=-result.scores[1, 0]
        )
        self.assertEqual(boundary.predict(images).labels[1, 0], 0)

    def test_testing_reports_only_supported_labels_and_saves_plots(self):
        method = LaplacianMethod(image_size=(224, 224), threshold=100)
        dataset = CervixQualityDataset(self.root)
        output = self.root / "evaluation"
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_test_set(
                FramePipeline(method, batch_size=5, num_workers=0),
                dataset,
                output_dir=output,
            )
        self.assertEqual(result.target_names, ("blurry",))
        self.assertEqual(result.metrics[0]["accuracy"], 1)
        self.assertEqual(result.metrics[0]["auc"], 1)
        self.assertEqual(result.predictions.shape, (len(dataset.test), 1))
        for name in (
            "metrics_summary.csv",
            "predictions.csv",
            "roc_curves.png",
            "confusion_matrices.png",
            "metrics_bar_chart.png",
        ):
            self.assertTrue((output / name).is_file(), name)
        with (output / "predictions.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual({row["label"] for row in rows}, {"blurry"})
        self.assertEqual(len(rows), len(dataset.test))
        self.assertEqual({row["case_id"] for row in rows}, set(case_ids(dataset.test)))

    def test_testing_uses_method_label_order(self):
        method = LaplacianMethod(image_size=(224, 224), threshold=100)
        dataset = self.dataset(method)
        method.target_names = ("occlusion", "blurry")
        with patch.object(
            method,
            "predict",
            side_effect=lambda images: Predictions(
                np.zeros((len(images), 2)), np.zeros((len(images), 2))
            ),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                result = evaluate(
                    FramePipeline(method, batch_size=4, num_workers=0),
                    dataset,
                    output_dir=self.root / "reordered",
                    split_name="validation",
                    make_plots=False,
                )
        np.testing.assert_array_equal(
            result.targets, dataset.targets[:, [4, 0]].numpy()
        )

    def test_single_class_metrics_do_not_invent_auc(self):
        zeros = np.zeros((3, 1))
        result = compute_metrics(zeros, zeros, zeros, ("blurry",))[0]
        self.assertTrue(np.isnan(result["auc"]))
        self.assertTrue(np.isnan(result["average_precision"]))
        self.assertEqual(result["tn"], 3)

    def test_metrics_reject_invalid_predictions(self):
        truth = np.array([[0], [1]])
        for predicted, score in [
            (np.array([[0], [2]]), truth),
            (truth, np.array([[0], [np.nan]])),
            (truth, np.zeros((2, 2))),
        ]:
            with self.assertRaises(ValueError):
                compute_metrics(truth, predicted, score, ("blurry",))

    def test_split_helpers_preserve_video_groups_and_saved_assignments(self):
        dataset = self.dataset(self.cnn())
        development = Subset(dataset.train, list(range(8)))
        train, validation = split_cases(development, train_ratio=0.6, seed=7)
        self.assertFalse(set(case_ids(train)) & set(case_ids(validation)))
        self.assertEqual(len(train) + len(validation), len(development))
        path = self.root / "splits.csv"
        save_splits(path, train=train, validation=validation)
        restored = load_split(development, path, "validation")
        self.assertEqual(case_ids(restored), case_ids(validation))
        self.assertFalse(set(case_ids(train)) & set(case_ids(dataset.test)))
        self.assertFalse(set(case_ids(validation)) & set(case_ids(dataset.test)))
        expected = torch.stack([train[i]["target"] for i in range(len(train))])
        torch.testing.assert_close(targets(train), expected)
        with self.assertRaises(ValueError):
            save_splits(path, train=train, validation=train)

    def test_cnn_training_checkpoint_and_prediction_roundtrip(self):
        torch.manual_seed(42)
        method = self.cnn()
        dataset = self.dataset(method)
        train, validation = split_cases(dataset.train, train_ratio=0.67, seed=42)
        checkpoint = self.root / "model.pt"
        with contextlib.redirect_stdout(io.StringIO()):
            history = method.fit(
                DataLoader(train, batch_size=4),
                DataLoader(validation, batch_size=4),
                optimizer=torch.optim.Adam(method.model.parameters(), lr=0.001),
                criterion=nn.BCEWithLogitsLoss(),
                num_epochs=1,
                checkpoint_path=checkpoint,
            )
        self.assertEqual(history["best_epoch"], 1)
        images = next(iter(DataLoader(validation, batch_size=4)))["image"]
        expected = method.predict(images)
        restored = self.cnn()
        restored.load(checkpoint)
        np.testing.assert_allclose(restored.predict(images).scores, expected.scores)
        legacy = self.root / "legacy.pt"
        torch.save(method.model.state_dict(), legacy)
        restored.load(legacy)
        np.testing.assert_allclose(restored.predict(images).scores, expected.scores)

    def test_cnn_releases_training_workers_before_testing(self):
        from experiments import cnn_training, common
        from experiments.cnn import experiment

        existing_workers = {child.pid for child in multiprocessing.active_children()}

        def check_workers_and_test(method, dataset, **options):
            current_workers = {child.pid for child in multiprocessing.active_children()}
            self.assertFalse(current_workers - existing_workers)
            return evaluate_test_set(method, dataset, make_plots=False, **options)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", SLURM_CPUS_PER_TASK="2"))
            stack.enter_context(patch.multiple(experiment, NUM_EPOCHS=1, BATCH_SIZE=2))
            stack.enter_context(
                patch.object(experiment, "build_method", side_effect=self.cnn)
            )
            stack.enter_context(
                patch.object(cnn_training, "create_run_dir", return_value=self.root)
            )
            test_call = stack.enter_context(
                patch.object(common, "test", side_effect=check_workers_and_test)
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            _, history, result = experiment.run({"root": self.root}, final_test=True)

        test_call.assert_called_once()
        self.assertEqual(history["best_epoch"], 1)
        self.assertEqual(result.predictions.shape, (2, len(TARGET_NAMES)))

    def test_branched_cnn_keeps_label_branches_independent(self):
        method = BranchedCNNMethod(
            image_size=(16, 16),
            threshold=0.5,
            dropout=0.5,
            device=torch.device("cpu"),
        )
        model = method.model.eval()
        images = torch.rand(2, 3, 16, 16)
        before = model(images).detach()
        self.assertEqual(tuple(model.branches), TARGET_NAMES)
        self.assertEqual(before.shape, (2, len(TARGET_NAMES)))

        blood_index = TARGET_NAMES.index("blood")
        model(images)[:, blood_index].sum().backward()
        self.assertGreater(model.shared[0].weight.grad.abs().sum().item(), 0)
        for name, branch in model.branches.items():
            gradient = branch[0].weight.grad.abs().sum().item()
            if name == "blood":
                self.assertGreater(gradient, 0)
            else:
                self.assertEqual(gradient, 0)

        with torch.no_grad():
            model.branches["blood"][-1].bias.add_(1)
        expected = before.clone()
        expected[:, blood_index] += 1
        torch.testing.assert_close(model(images), expected)

    def test_branched_experiment_trains_saves_and_tests_shared_holdout(self):
        from experiments import cnn_training
        from experiments.branched_cnn import experiment as branched_cnn

        output = self.root / "branched_run"
        output.mkdir()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", SLURM_CPUS_PER_TASK="2"))
            stack.enter_context(
                patch.multiple(
                    branched_cnn,
                    IMAGE_SIZE=(16, 16),
                    NUM_EPOCHS=1,
                    BATCH_SIZE=2,
                    MAX_DATA_WORKERS=0,
                )
            )
            create_run = stack.enter_context(
                patch.object(cnn_training, "create_run_dir", return_value=output)
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            method, history, result = branched_cnn.run(
                {"root": self.root}, final_test=True
            )
            restored = branched_cnn.build_method(device=torch.device("cpu"))

        create_run.assert_called_once_with("branched_cnn")
        self.assertIsInstance(method, BranchedCNNMethod)
        self.assertEqual(history["best_epoch"], 1)
        self.assertEqual(result.target_names, TARGET_NAMES)
        self.assertEqual(result.predictions.shape, (2, len(TARGET_NAMES)))
        dataset = self.dataset(method)
        checkpoint = output / "best_cnn.pt"
        check_checkpoint_split(dataset, checkpoint)
        restored.load(checkpoint)
        images = next(iter(DataLoader(dataset.test, batch_size=2)))["image"]
        np.testing.assert_allclose(restored.predict(images).scores, result.scores)
        np.testing.assert_array_equal(
            restored.predict(images).labels, result.predictions
        )
        self.assertEqual(restored.threshold, method.threshold)
        threshold_record = json.loads((output / "thresholds.json").read_text())
        self.assertEqual(set(threshold_record), set(TARGET_NAMES))
        self.assertEqual(threshold_record["roi"]["selection"], "single_class_fallback")

        train, validation = split_cases(
            dataset.train, train_ratio=branched_cnn.TRAIN_RATIO, seed=branched_cnn.SEED
        )
        for name, expected in (("train", train), ("validation", validation)):
            saved = load_split(dataset, output / "splits.csv", name)
            self.assertEqual(set(case_ids(saved)), set(case_ids(expected)))
        settings = json.loads((output / "settings.json").read_text())
        self.assertEqual(settings["method"], "BranchedCNNMethod")
        self.assertTrue((output / "test" / "metrics_summary.csv").is_file())
        self.assertTrue((output / "test" / "roc_curves.png").is_file())

    def test_training_restores_best_epoch_instead_of_last(self):
        method = self.cnn()
        parameter = next(method.model.parameters())

        def epoch(loader, criterion, optimizer=None):
            if optimizer is not None:
                with torch.no_grad():
                    parameter.add_(1)
                return {"loss": 1.0}
            return {"loss": next(validation_losses)}

        validation_losses = iter([1.0, 2.0])
        before = parameter.detach().clone()
        with patch.object(method, "_epoch", side_effect=epoch):
            with contextlib.redirect_stdout(io.StringIO()):
                history = method.fit(
                    [1],
                    [1],
                    optimizer=torch.optim.SGD(method.model.parameters(), lr=0.1),
                    criterion=nn.BCEWithLogitsLoss(),
                    num_epochs=2,
                    checkpoint_path=self.root / "best.pt",
                )
        torch.testing.assert_close(parameter, before + 1)
        self.assertEqual(history["best_epoch"], 1)

    def test_early_stopping_resets_after_improvement_and_restores_best_epoch(self):
        method = self.cnn()
        parameter = next(method.model.parameters())
        before = parameter.detach().clone()
        validation_losses = iter([1.0, 0.8, 0.9, 0.7, 0.8, 0.9])

        def epoch(loader, criterion, optimizer=None):
            if optimizer is not None:
                with torch.no_grad():
                    parameter.add_(1)
                return {"loss": 1.0}
            return {"loss": next(validation_losses)}

        with patch.object(method, "_epoch", side_effect=epoch):
            with contextlib.redirect_stdout(io.StringIO()):
                history = method.fit(
                    [1],
                    [1],
                    optimizer=torch.optim.SGD(method.model.parameters(), lr=0.1),
                    criterion=nn.BCEWithLogitsLoss(),
                    num_epochs=10,
                    checkpoint_path=self.root / "best.pt",
                    early_stopping_patience=2,
                )

        self.assertEqual(len(history["train_loss"]), 6)
        self.assertEqual(history["best_epoch"], 4)
        torch.testing.assert_close(parameter, before + 4)

    def test_saliency_is_experiment_code_and_preserves_parameter_gradients(self):
        from experiments.cnn.explain import compute_attribution

        method = self.cnn()
        image = method.preprocess(self.sharp)
        saliency, probabilities, probability = compute_attribution(
            method.model, image, 0
        )
        self.assertEqual(saliency.shape, (16, 16))
        self.assertEqual(probabilities.shape, (5,))
        self.assertTrue(np.isfinite(saliency).all())
        self.assertTrue(0 <= probability <= 1)
        self.assertTrue(
            all(parameter.grad is None for parameter in method.model.parameters())
        )

    def test_saliency_run_restores_and_uses_per_label_thresholds(self):
        from experiments.cnn import explain

        method = self.cnn()
        method.threshold = [0.1, 0.2, 0.3, 0.4, 0.5]
        dataset = self.dataset(method)
        train, validation = split_cases(dataset.train, train_ratio=0.8, seed=42)
        checkpoint = self.root / "best_cnn.pt"
        method.save(checkpoint)
        save_splits(
            self.root / "splits.csv",
            train=train,
            validation=validation,
            test=dataset.test,
        )
        output = self.root / "saliency"
        output.mkdir()
        restored = self.cnn()

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(explain, "build_method", return_value=restored)
            )
            stack.enter_context(
                patch.object(explain, "create_run_dir", return_value=output)
            )
            panels = stack.enter_context(
                patch.object(
                    explain,
                    "plot_attribution_panel",
                    wraps=explain.plot_attribution_panel,
                )
            )
            stack.enter_context(
                patch(
                    "experiments.common.test",
                    side_effect=AssertionError(
                        "Saliency must not evaluate test by default"
                    ),
                )
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            explain.run({"root": self.root}, checkpoint_path=checkpoint)

        self.assertEqual(restored.threshold, method.threshold)
        self.assertEqual(panels.call_count, len(explain.DEFECTS_TO_ANALYZE))
        for call in panels.call_args_list:
            name = call.kwargs["target_name"]
            self.assertEqual(
                call.kwargs["threshold"], method.threshold[TARGET_NAMES.index(name)]
            )
            self.assertTrue(call.kwargs["output_path"].is_file())


if __name__ == "__main__":
    unittest.main()
