"""Evaluate standardized method predictions against the reserved dataset."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from data import dataset_records, video_records
from methods.base import DatasetPredictions, PredictionPipeline
from testing.events import save_t0_evaluation
from testing.metrics import compute_metrics, save_metrics


@dataclass
class EvaluationResult:
    target_names: tuple[str, ...]
    targets: np.ndarray
    predictions: np.ndarray
    scores: np.ndarray
    metrics: list[dict]
    t0_metrics: Optional[dict] = None


def test(pipeline: PredictionPipeline, dataset, **options) -> EvaluationResult:
    """Pass only the dataset-owned test partition to the method pipeline."""
    return evaluate(pipeline, dataset.test, split_name="test", **options)


def evaluate(
    pipeline: PredictionPipeline,
    dataset,
    *,
    output_dir: Path,
    split_name: str,
    make_plots: bool = True,
) -> EvaluationResult:
    if not len(dataset):
        raise ValueError("Cannot evaluate an empty dataset")

    predictions = pipeline.predict(dataset)
    targets = _align_targets(dataset, predictions)
    event_targets = _validate_t0(dataset, predictions)
    result = save_evaluation(
        predictions.target_names,
        targets,
        predictions.labels,
        predictions.scores,
        predictions.identifiers,
        output_dir=output_dir,
        split_name=split_name,
        make_plots=make_plots,
    )
    if event_targets is not None:
        result.t0_metrics = save_t0_evaluation(
            predictions,
            event_targets,
            output_dir=Path(output_dir),
            make_plots=make_plots,
        )
    return result


def _align_targets(dataset, predictions: DatasetPredictions) -> np.ndarray:
    source, frames = dataset_records(dataset)
    names = tuple(predictions.target_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Prediction targets must be non-empty and unique")
    columns = [source.target_names.index(name) for name in names]
    expected = {(frame.case_id, frame.frame_index): frame.targets for frame in frames}
    identifiers = predictions.identifiers
    if len(identifiers) != len(expected) or set(identifiers) != set(expected):
        raise ValueError("Predictions must identify every dataset frame exactly once")
    return np.array([expected[identifier] for identifier in identifiers])[:, columns]


def _validate_t0(dataset, predictions: DatasetPredictions):
    if predictions.t0_scores is None:
        if predictions.t0:
            raise ValueError("t0 locations require t0 scores")
        return None
    if (
        predictions.t0_scores.shape != (len(predictions.identifiers),)
        or not np.isfinite(predictions.t0_scores).all()
    ):
        raise ValueError("t0 scores must be finite and aligned with frame predictions")

    source, videos = video_records(dataset)
    expected_cases = {video.case_id for video in videos}
    if set(predictions.t0) != expected_cases:
        raise ValueError(
            "t0 predictions must identify every dataset video exactly once"
        )
    _validate_t0_presence(predictions, expected_cases)
    identifiers = set(predictions.identifiers)
    targets = {}
    for video in videos:
        predicted_frame = predictions.t0[video.case_id]
        if (video.case_id, predicted_frame) not in identifiers:
            raise ValueError("Predicted t0 must identify a frame in its video")
        targets[video.case_id] = (
            source.samples[video.indices[video.t0_index]].frame_index
            if video.t0_index >= 0
            else None
        )
    return targets


def _validate_t0_presence(
    predictions: DatasetPredictions, expected_cases: set[str]
) -> None:
    has_decisions = predictions.t0_present is not None
    has_scores = predictions.t0_present_scores is not None
    if not has_decisions and not has_scores:
        return
    if has_decisions != has_scores:
        raise ValueError("t0_present and t0_present_scores must be provided together")
    if set(predictions.t0_present) != expected_cases or (
        set(predictions.t0_present_scores) != expected_cases
    ):
        raise ValueError(
            "t0 presence predictions must identify every dataset video exactly once"
        )
    scores = np.array(list(predictions.t0_present_scores.values()), dtype=np.float64)
    if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("t0_present_scores must be finite probabilities in [0, 1]")


def save_evaluation(
    target_names,
    targets,
    predictions,
    scores,
    identifiers,
    *,
    output_dir: Path,
    split_name: str,
    make_plots: bool = True,
) -> EvaluationResult:
    """Write the same frame metrics and plots for frame and sequence methods."""
    metrics = compute_metrics(targets, predictions, scores, target_names)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, output_dir / "metrics_summary.csv")

    with (output_dir / "predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(
            ["case_id", "frame_index", "label", "target", "prediction", "score"]
        )
        for row, (case_id, frame_index) in enumerate(identifiers):
            for column, name in enumerate(target_names):
                writer.writerow(
                    [
                        case_id,
                        frame_index,
                        name,
                        int(targets[row, column]),
                        int(predictions[row, column]),
                        float(scores[row, column]),
                    ]
                )

    if make_plots:
        from testing.plots import (
            plot_confusion_matrices,
            plot_metrics_bars,
            plot_roc_curves,
        )

        plot_roc_curves(targets, scores, target_names, output_dir / "roc_curves.png")
        plot_confusion_matrices(
            targets, predictions, target_names, output_dir / "confusion_matrices.png"
        )
        plot_metrics_bars(metrics, output_dir / "metrics_bar_chart.png")

    print(f"{split_name} results: {output_dir}", flush=True)
    return EvaluationResult(target_names, targets, predictions, scores, metrics)
