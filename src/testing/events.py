"""Report event-localization predictions without running or adapting a model."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from methods.base import DatasetPredictions


def save_t0_evaluation(
    predictions: DatasetPredictions,
    targets: dict,
    *,
    output_dir: Path,
    make_plots: bool,
) -> dict:
    has_presence = predictions.t0_present is not None
    rows = []
    for case_id, predicted_frame in predictions.t0.items():
        target = targets[case_id]
        signed_error = predicted_frame - target if target is not None else None
        row = {
            "case_id": case_id,
            "target_frame": target,
            "predicted_frame": predicted_frame,
            "signed_error_frames": signed_error,
            "absolute_error_frames": (
                abs(signed_error) if signed_error is not None else None
            ),
        }
        if has_presence:
            row["target_present"] = int(target is not None)
            row["predicted_present"] = int(bool(predictions.t0_present[case_id]))
            row["present_score"] = float(predictions.t0_present_scores[case_id])
        rows.append(row)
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

    signed_errors = np.array(
        [
            row["signed_error_frames"]
            for row in rows
            if row["target_frame"] is not None
        ]
    )
    metrics = _event_metrics(signed_errors, rows=rows)
    (output_dir / "t0_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if make_plots and len(signed_errors):
        _plot_event_errors(signed_errors, output_dir / "t0_errors.png")
    print(f"t0 metrics: {metrics}", flush=True)
    return metrics


def _event_metrics(signed_errors: np.ndarray, *, rows: list[dict]) -> dict:
    metrics = {
        "annotated_videos": len(signed_errors),
        "total_videos": len(rows),
    }
    if len(signed_errors):
        errors = np.abs(signed_errors)
        metrics.update(
            mae_frames=float(errors.mean()),
            mean_signed_error_frames=float(signed_errors.mean()),
            median_error_frames=float(np.median(errors)),
            rmse_frames=float(np.sqrt(np.square(errors).mean())),
            max_error_frames=int(errors.max()),
            exact_accuracy=float((errors == 0).mean()),
            within_5_frames=float((errors <= 5).mean()),
            early_rate=float((signed_errors < 0).mean()),
            late_rate=float((signed_errors > 0).mean()),
        )
    if rows and "predicted_present" in rows[0]:
        metrics.update(_presence_metrics(rows))
    return metrics


def _presence_metrics(rows: list[dict]) -> dict:
    y_true = np.array([row["target_present"] for row in rows], dtype=np.int64)
    y_pred = np.array([row["predicted_present"] for row in rows], dtype=np.int64)
    y_score = np.array([row["present_score"] for row in rows], dtype=np.float64)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    has_both = len(np.unique(y_true)) == 2
    exact_all = [
        (not row["predicted_present"])
        if row["target_frame"] is None
        else (bool(row["predicted_present"]) and row["signed_error_frames"] == 0)
        for row in rows
    ]
    return {
        "presence_accuracy": float((y_true == y_pred).mean()),
        "presence_precision": float(precision),
        "presence_recall": float(recall),
        "presence_f1": float(f1),
        "presence_roc_auc": float(roc_auc_score(y_true, y_score)) if has_both else float("nan"),
        "presence_ap": float(average_precision_score(y_true, y_score)) if has_both else float("nan"),
        "all_videos_exact_accuracy": float(np.mean(exact_all)),
    }


def _plot_event_errors(signed_errors: np.ndarray, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    errors = np.abs(signed_errors)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    abs_bins = min(20, max(1, len(np.unique(errors))))
    axes[0].hist(errors, bins=abs_bins, edgecolor="white")
    axes[0].set(
        xlabel="Absolute t0 error in frames",
        ylabel="Videos",
        title="Absolute t0 error",
    )

    signed_bins = min(25, max(1, len(np.unique(signed_errors))))
    axes[1].hist(signed_errors, bins=signed_bins, edgecolor="white", color="#d97706")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1, label="Exact (0)")
    axes[1].set(
        xlabel="Signed t0 error (predicted - target)",
        ylabel="Videos",
        title="Signed t0 error (< 0 early, > 0 late)",
    )
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
