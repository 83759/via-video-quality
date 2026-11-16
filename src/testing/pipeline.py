"""Evaluate a fitted method without choosing splits or tuning its parameters."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Subset

from methods.base import Method
from testing.metrics import compute_metrics, save_metrics


@dataclass
class EvaluationResult:
    target_names: tuple[str, ...]
    targets: np.ndarray
    predictions: np.ndarray
    scores: np.ndarray
    metrics: list[dict]


def test(method: Method, dataset, **options) -> EvaluationResult:
    """Always use the dataset-owned test partition for final comparisons."""
    return evaluate(method, dataset.test, split_name="test", **options)


def evaluate(
    method: Method,
    dataset,
    *,
    output_dir: Path,
    split_name: str,
    batch_size: int,
    num_workers: int,
    progress_interval: int = 100,
    make_plots: bool = True,
) -> EvaluationResult:
    """Test predictions on the supplied dataset, preprocessed for this method.

    The caller owns the split, preprocessing, and fitted method. Scores may be
    probabilities or ranking scores; binary decisions come from the method.
    """
    if not len(dataset):
        raise ValueError("Cannot evaluate an empty dataset")
    if progress_interval < 1:
        raise ValueError("progress_interval must be positive")
    target_names = tuple(method.target_names)
    if not target_names or len(set(target_names)) != len(target_names):
        raise ValueError("Method targets must be non-empty and unique")
    source = dataset
    while isinstance(source, Subset):
        source = source.dataset
    target_indices = [source.target_names.index(name) for name in target_names]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )
    all_targets = []
    all_predictions = []
    all_scores = []
    identifiers = []
    processed = 0
    print(f"{split_name}: processed 0/{len(dataset)} frames (0.0%)", flush=True)

    for batch in loader:
        prediction = method.predict(batch["image"])
        targets = batch["target"][:, target_indices].cpu().numpy()
        if (
            prediction.labels.shape != targets.shape
            or prediction.scores.shape != targets.shape
        ):
            raise ValueError("Method prediction shape does not match its target labels")
        all_targets.append(targets)
        all_predictions.append(prediction.labels)
        all_scores.append(prediction.scores)
        identifiers.extend(zip(batch["case_id"], batch["frame_index"].tolist()))

        previous = processed
        processed += len(targets)
        if (
            processed == len(dataset)
            or processed // progress_interval > previous // progress_interval
        ):
            print(
                f"{split_name}: processed {processed}/{len(dataset)} frames "
                f"({processed / len(dataset):.1%})",
                flush=True,
            )

    targets = np.concatenate(all_targets)
    predictions = np.concatenate(all_predictions)
    scores = np.concatenate(all_scores)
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
