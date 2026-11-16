"""Metrics computed only for the labels a method actually predicts."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_metrics(targets, predictions, scores, target_names) -> list[dict]:
    expected_shape = (len(targets), len(target_names))
    if not len(targets) or not target_names:
        raise ValueError("Evaluation requires samples and target labels")
    if any(array.shape != expected_shape for array in (targets, predictions, scores)):
        raise ValueError("Targets, predictions, and scores must have matching shapes")
    if not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite")
    if not np.isin(targets, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Targets and predictions must be binary")

    rows = []
    for index, name in enumerate(target_names):
        truth = targets[:, index].astype(int)
        predicted = predictions[:, index].astype(int)
        score = scores[:, index]
        tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="binary", zero_division=0
        )
        has_both_classes = len(np.unique(truth)) == 2
        rows.append(
            {
                "defect": name,
                "accuracy": float(np.mean(truth == predicted)),
                "precision": float(precision),
                "recall": float(recall),
                "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
                "f1_score": float(f1),
                "auc": (
                    float(roc_auc_score(truth, score))
                    if has_both_classes
                    else float("nan")
                ),
                "average_precision": (
                    float(average_precision_score(truth, score))
                    if truth.any()
                    else float("nan")
                ),
                "positive_count": int(truth.sum()),
                "total_count": len(truth),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return rows


def save_metrics(metrics: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    print("Label          Accuracy  Precision  Recall     F1     ROC AUC     AP")
    for row in metrics:
        print(
            f"{row['defect']:<14} {row['accuracy']:8.3f} "
            f"{row['precision']:10.3f} {row['recall']:7.3f} "
            f"{row['f1_score']:7.3f} {row['auc']:10.3f} "
            f"{row['average_precision']:6.3f}"
        )
