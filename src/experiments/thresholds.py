"""Choose per-label decision thresholds using validation predictions only."""

import numpy as np
from sklearn.metrics import precision_recall_curve


def select_thresholds(targets, scores, defaults):
    """Maximize each label's F1; retain defaults when a class is absent.

    Ties use the highest threshold, favoring fewer positive predictions.
    """
    thresholds = np.broadcast_to(defaults, (scores.shape[1],)).copy()
    for column in range(scores.shape[1]):
        truth = targets[:, column]
        if len(np.unique(truth)) < 2:
            continue
        precision, recall, candidates = precision_recall_curve(truth, scores[:, column])
        denominator = precision[:-1] + recall[:-1]
        f1 = np.divide(
            2 * precision[:-1] * recall[:-1],
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        best = np.flatnonzero(f1 == f1.max())[-1]
        thresholds[column] = candidates[best]
    return thresholds.tolist()


def tune_thresholds(method, validation_loader, *, input_key="image"):
    """Set thresholds on a fitted method and return a readable selection record."""
    targets = []
    scores = []
    for batch in validation_loader:
        targets.append(batch["target"][:, method.target_indices].numpy())
        scores.append(method.predict(batch[input_key]).scores)
    targets = np.concatenate(targets)
    scores = np.concatenate(scores)
    return set_validation_thresholds(method, targets, scores)


def set_validation_thresholds(method, targets, scores):
    """Apply validation-selected thresholds and record the selection results."""
    method.threshold = select_thresholds(targets, scores, method.threshold)

    record = {}
    for column, name in enumerate(method.target_names):
        truth = targets[:, column].astype(bool)
        predicted = scores[:, column] >= method.threshold[column]
        denominator = truth.sum() + predicted.sum()
        f1 = 2 * (truth & predicted).sum() / denominator if denominator else 0.0
        status = (
            "max_validation_f1"
            if len(np.unique(truth)) == 2
            else "single_class_fallback"
        )
        record[name] = {
            "threshold": method.threshold[column],
            "validation_f1": float(f1),
            "selection": status,
        }
        print(
            f"{name}: threshold={method.threshold[column]:.4f}, validation F1={f1:.4f} ({status})",
            flush=True,
        )
    return record
