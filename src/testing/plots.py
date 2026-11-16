"""Plots shared by all methods, including methods that predict a single label."""

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve


def plot_roc_curves(targets, scores, target_names, output_path: Path) -> None:
    """Plot multi-label ROC curves with individual AUC scores."""
    plt.figure(figsize=(8, 6), dpi=150)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Guess (AUC = 0.50)")

    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#1b9e77"]
    for i, defect in enumerate(target_names):
        y_true = targets[:, i]
        y_prob = scores[:, i]
        if len(np.unique(y_true)) < 2:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            score = auc(fpr, tpr)
            plt.plot(
                fpr,
                tpr,
                color=colors[i % len(colors)],
                lw=2,
                label=f"{defect} (AUC = {score:.3f})",
            )
        except ValueError:
            continue

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.title("ROC curves per predicted label", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10, frameon=True)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved ROC curves plot to: {output_path.name}")


def plot_confusion_matrices(
    targets: np.ndarray,
    predictions: np.ndarray,
    target_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """Plot 2x2 normalized confusion matrices for each predicted defect."""
    columns = min(3, len(target_names))
    rows = (len(target_names) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 4 * rows), dpi=150, squeeze=False
    )
    axes = axes.flatten()

    for i, defect in enumerate(target_names):
        ax = axes[i]
        cm = confusion_matrix(
            targets[:, i].astype(int), predictions[:, i], labels=[0, 1]
        )
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(f"Defect: {defect.upper()}", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Absent (0)", "Present (1)"], fontsize=9)
        ax.set_yticklabels(["Absent (0)", "Present (1)"], fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

        for r in range(2):
            for c in range(2):
                count = cm[r, c]
                rate = cm_norm[r, c] * 100
                color = "white" if rate > 50 else "black"
                ax.text(
                    c,
                    r,
                    f"{count}\n({rate:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10,
                )

    for ax in axes[len(target_names) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved confusion matrices to: {output_path.name}")


def plot_metrics_bars(metrics: List[Dict[str, float]], output_path: Path) -> None:
    """Plot grouped bar chart comparing Precision, Recall, and F1 per defect."""
    defects = [m["defect"] for m in metrics]
    precision = [m["precision"] * 100 for m in metrics]
    recall = [m["recall"] * 100 for m in metrics]
    f1 = [m["f1_score"] * 100 for m in metrics]

    x = np.arange(len(defects))
    width = 0.25

    plt.figure(figsize=(10, 5), dpi=150)
    plt.bar(x - width, precision, width, label="Precision", color="#3470a3")
    plt.bar(x, recall, width, label="Recall", color="#f28e2b")
    plt.bar(x + width, f1, width, label="F1-Score", color="#59a14f")

    plt.xticks(x, defects, fontsize=11)
    plt.ylabel("Score (%)", fontsize=11)
    plt.ylim([0, 105])
    plt.title(
        "Precision, Recall, and F1-Score per Defect", fontsize=13, fontweight="bold"
    )
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved metrics bar chart to: {output_path.name}")
