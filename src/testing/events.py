"""Report event-localization predictions without running or adapting a model."""

import csv
import json
from pathlib import Path

import numpy as np

from methods.base import DatasetPredictions


def save_t0_evaluation(
    predictions: DatasetPredictions,
    targets: dict,
    *,
    output_dir: Path,
    make_plots: bool,
) -> dict:
    rows = []
    for case_id, predicted_frame in predictions.t0.items():
        target = targets[case_id]
        rows.append(
            {
                "case_id": case_id,
                "target_frame": target,
                "predicted_frame": predicted_frame,
                "absolute_error_frames": (
                    abs(predicted_frame - target) if target is not None else None
                ),
            }
        )
    with (output_dir / "t0_predictions.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "t0_scores.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["case_id", "frame_index", "score"])
        for (case_id, frame), score in zip(
            predictions.identifiers, predictions.t0_scores
        ):
            writer.writerow([case_id, frame, float(score)])

    errors = np.array(
        [
            row["absolute_error_frames"]
            for row in rows
            if row["target_frame"] is not None
        ]
    )
    metrics = _event_metrics(errors, total_videos=len(rows))
    (output_dir / "t0_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if make_plots and len(errors):
        _plot_event_errors(errors, output_dir / "t0_errors.png")
    print(f"t0 metrics: {metrics}", flush=True)
    return metrics


def _event_metrics(errors: np.ndarray, *, total_videos: int) -> dict:
    metrics = {
        "annotated_videos": len(errors),
        "total_videos": total_videos,
    }
    if not len(errors):
        return metrics

    metrics.update(
        mae_frames=float(errors.mean()),
        median_error_frames=float(np.median(errors)),
        rmse_frames=float(np.sqrt(np.square(errors).mean())),
        exact_accuracy=float((errors == 0).mean()),
        within_5_frames=float((errors <= 5).mean()),
    )
    return metrics


def _plot_event_errors(errors: np.ndarray, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    bin_count = min(20, max(1, len(np.unique(errors))))
    figure, axes = plt.subplots(figsize=(7, 4))
    axes.hist(errors, bins=bin_count, edgecolor="white")
    axes.set(
        xlabel="Absolute t0 error in frames",
        ylabel="Videos",
        title="Event localization error",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
