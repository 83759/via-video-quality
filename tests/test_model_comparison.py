"""End-to-end checks of the cross-validation folds, dinov2_final_cv, and model_comparison."""

import contextlib
import io
import json
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import test_dinov2_final
from experiments.common import (
    development_folds,
    development_validation_cases,
    load_dataset,
)
from experiments.dinov2_final import cv, experiment, settings
from experiments.model_comparison import experiment as comparison
from test_dinov2_final import fixture_encoder


class ModelComparisonTests(test_dinov2_final.FinalExperimentFixture):
    def test_cv_rejects_held_out_evaluation_before_loading_data(self):
        with self.assertRaisesRegex(ValueError, "development videos only"):
            cv.run({}, split="fold1", final_test=True)
        with self.assertRaisesRegex(ValueError, "development videos only"):
            comparison.run({}, split="fold1", final_test=True)

    def test_shipped_settings_match_the_recorded_cv_winners(self):
        root = Path(__file__).resolve().parents[1]
        selection = json.loads((root / "report/scripts/cv_selection.json").read_text())
        self.assertEqual(set(selection), set(experiment.CV_SELECTED))
        for branch, record in selection.items():
            with self.subTest(branch=branch):
                (winner,) = [
                    row["settings"]
                    for row in record["candidates"]
                    if row["candidate"] == record["selected"]
                ]
                self.assertEqual(asdict(experiment.CV_SELECTED[branch]), winner)

    def test_folds_partition_development_videos(self):
        dataset = load_dataset(
            {"root": str(self.root)}, exams_file="annotations_exams.csv"
        )
        folds = development_folds(dataset, n_folds=5, seed=42)
        development = {video.case_id for video in dataset.train_videos}
        self.assertEqual(set().union(*folds), development)
        self.assertEqual(sum(len(fold) for fold in folds), len(development))
        self.assertLessEqual(max(map(len, folds)) - min(map(len, folds)), 1)
        self.assertEqual(folds, development_folds(dataset, n_folds=5, seed=42))
        self.assertEqual(
            development_validation_cases(
                dataset, "fold2", train_ratio=0.8, seed=42, n_folds=5
            ),
            folds[1],
        )
        with self.assertRaises(ValueError):
            development_validation_cases(
                dataset, "fold6", train_ratio=0.8, seed=42, n_folds=5
            )

    def test_cv_scores_every_candidate(self):
        config = {"root": str(self.root)}
        small = dict(
            QUALITY_CANDIDATES=(settings.QualityCandidate(8, 3, 1e-3, 0.0, 0.0, 0.0),),
            ROI_CANDIDATES=(settings.ROICandidate("standard", 0),),
            T0_LOC_CANDIDATES=(
                settings.T0LocCandidate(8, 5, 2, 1e-3, 0.0, 0.25, 1.0, 0.5),
            ),
            T0_CANDIDATES=(
                settings.T0Candidate(8, 5, 2, 1e-3, 0.0, 0.25, 1.0, 0.5, 0.5, 2),
            ),
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(settings, **small),
        ):
            cv.run(config, split="fold1")
            cv.run(config, split="fold2", candidate="roi_branch:1")
            with self.assertRaises(ValueError):
                cv.run(config, split="fold2", candidate="roi_branch:3")
        runs = sorted((self.root / "results/experiments/dinov2_final_cv").iterdir())
        self.assertEqual(len(runs), 3)
        plain, single, _ = runs
        self.assertEqual(
            sorted(path.name for path in single.iterdir() if path.is_dir()),
            ["roi_branch"],
        )
        for name in ("quality_tcn", "t0_loc", "t0_event", "roi_branch"):
            self.assertTrue(
                (plain / name / "candidate_1" / "predictions.csv").is_file(), name
            )
        self.assertTrue(
            (plain / "quality_tcn/candidate_1/trials_quality.csv").is_file()
        )
        self.assertTrue((plain / "t0_event/candidate_1/t0_predictions.csv").is_file())

    def test_final_run_trains_only_the_cv_selected_settings(self):
        config = {"root": str(self.root)}
        quality = (
            settings.QualityCandidate(8, 3, 1e-3, 0.0, 0.0, 0.0),
            settings.QualityCandidate(8, 3, 5e-4, 0.0, 0.0, 0.0),
        )
        roi = settings.ROICandidate("standard", 0)
        t0_loc = settings.T0LocCandidate(8, 5, 2, 1e-3, 0.0, 0.25, 1.0, 0.5)
        t0 = settings.T0Candidate(8, 5, 2, 1e-3, 0.0, 0.25, 1.0, 0.5, 0.5, 2)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                settings,
                QUALITY_CANDIDATES=quality,
                ROI_CANDIDATES=(roi, roi),
                T0_LOC_CANDIDATES=(t0_loc, t0_loc),
                T0_CANDIDATES=(t0, t0),
            ),
            patch.multiple(
                experiment,
                CV_SELECTED={
                    "quality_tcn": quality[1],
                    "roi_branch": roi,
                    "t0_loc": t0_loc,
                    "t0_event": t0,
                },
            ),
        ):
            experiment.run(config)
        (run_dir,) = (self.root / "results/experiments/dinov2_final").iterdir()
        trials = (run_dir / "trials_quality.csv").read_text().strip().splitlines()
        self.assertEqual(len(trials), 2)
        self.assertIn("0.0005", trials[1])
        self.assertTrue((run_dir / "selection.json").is_file())

    def test_comparison_trains_every_baseline(self):
        config = {"root": str(self.root)}
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.multiple(
                comparison,
                ResNet18Encoder=lambda weights: fixture_encoder(512)(),
                CNN_EPOCHS={"simple_cnn": 1, "branched_cnn": 1},
                TCN_EPOCHS=1,
                TCN_DILATIONS=(1, 2),
                MAX_DATA_WORKERS=0,
            ),
        ):
            comparison.run(config, split="fold3")
        (run_dir,) = (self.root / "results/experiments/model_comparison").iterdir()
        for name in ("simple_cnn", "branched_cnn", "resnet_tcn"):
            self.assertTrue((run_dir / name / "predictions.csv").is_file(), name)
        self.assertTrue((run_dir / "resnet_tcn/t0_predictions.csv").is_file())


if __name__ == "__main__":
    unittest.main()
