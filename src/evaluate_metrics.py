"""Evaluate trained CNN and generate clinical metrics, ROC curves, and confusion matrices."""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve
from torch.utils.data import DataLoader

from data import CervixQualityDataset, TARGET_NAMES
from methods.cnn.method import SimpleCNN, preprocess, split_cases


def load_config(config_path: Path) -> dict:
    """Load dataset configuration."""
    with config_path.open(encoding="utf-8") as f:
        config = json.load(f)
    return config["dataset"]


@torch.no_grad()
def collect_predictions(
    model: SimpleCNN,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect ground-truth targets and predicted probabilities across the dataset."""
    model.eval()
    all_targets = []
    all_probs = []

    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["target"]
        logits = model(images)
        probs = torch.sigmoid(logits).cpu()

        all_targets.append(targets.numpy())
        all_probs.append(probs.numpy())

    return np.vstack(all_targets), np.vstack(all_probs)


def compute_metrics_table(
    targets: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> List[Dict[str, float]]:
    """Compute Accuracy, Precision, Recall, Specificity, F1, and AUC for each defect."""
    preds = (probs >= threshold).astype(int)
    results = []

    for i, defect in enumerate(TARGET_NAMES):
        y_true = targets[:, i].astype(int)
        y_pred = preds[:, i]
        y_prob = probs[:, i]

        acc = (y_true == y_pred).mean()
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = float(auc(fpr, tpr))
        except ValueError:
            roc_auc = 0.5

        results.append({
            "defect": defect,
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1_score": float(f1),
            "auc": roc_auc,
            "positive_count": int(y_true.sum()),
            "total_count": len(y_true),
        })

    return results


def print_and_save_table(metrics: List[Dict[str, float]], csv_path: Path) -> None:
    """Print a clean Markdown table in console and export to CSV."""
    header = (
        f"{'Defect':<14} | {'Accuracy':<9} | {'Precision':<10} | "
        f"{'Recall':<8} | {'F1-Score':<9} | {'AUC':<6} | {'Positives':<10}"
    )
    separator = "-" * len(header)
    print("\n" + separator)
    print("           DETAILED VALIDATION METRICS PER DEFECT")
    print(separator)
    print(header)
    print(separator)

    for m in metrics:
        print(
            f"{m['defect']:<14} | {m['accuracy'] * 100:>7.2f}% | "
            f"{m['precision'] * 100:>8.2f}% | {m['recall'] * 100:>6.2f}% | "
            f"{m['f1_score'] * 100:>7.2f}% | {m['auc']:>6.3f} | "
            f"{m['positive_count']:>4d}/{m['total_count']}"
        )
    print(separator + "\n")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)
    print(f"Metrics table exported to: {csv_path.name}")


def plot_roc_curves(targets: np.ndarray, probs: np.ndarray, output_path: Path) -> None:
    """Plot multi-label ROC curves with individual AUC scores."""
    plt.figure(figsize=(8, 6), dpi=150)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Guess (AUC = 0.50)")

    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#1b9e77"]
    for i, defect in enumerate(TARGET_NAMES):
        y_true = targets[:, i]
        y_prob = probs[:, i]
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            score = auc(fpr, tpr)
            plt.plot(fpr, tpr, color=colors[i % len(colors)], lw=2, label=f"{defect} (AUC = {score:.3f})")
        except ValueError:
            continue

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.title("Multi-Label ROC Curves per Defect", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10, frameon=True)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved ROC curves plot to: {output_path.name}")


def plot_confusion_matrices(
    targets: np.ndarray,
    probs: np.ndarray,
    output_path: Path,
    threshold: float = 0.5,
) -> None:
    """Plot 2x2 normalized confusion matrices for each of the 5 defects."""
    preds = (probs >= threshold).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=150)
    axes = axes.flatten()

    for i, defect in enumerate(TARGET_NAMES):
        ax = axes[i]
        cm = confusion_matrix(targets[:, i].astype(int), preds[:, i], labels=[0, 1])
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
                ax.text(c, r, f"{count}\n({rate:.1f}%)", ha="center", va="center", color=color, fontsize=10)

    # Hide unused 6th subplot
    axes[5].axis("off")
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
    plt.title("Precision, Recall, and F1-Score per Defect", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved metrics bar chart to: {output_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Run configuration file (default: config.json)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("best_cnn.pt"),
        help="Path to trained model weights (default: best_cnn.pt)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")

    dataset_config = load_config(args.config)
    ann_file = dataset_config.get("annotations_file", "annotations_frames.csv")

    dataset = CervixQualityDataset(root=dataset_config["root"], annotations_file=ann_file, transform=preprocess)
    _, val_set = split_cases(dataset)
    print(f"Validation dataset: {len(val_set)} frames")

    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=4)

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model = SimpleCNN(num_classes=len(TARGET_NAMES)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    print(f"Loaded checkpoint from: {args.checkpoint}")

    print("Running inference across validation set...")
    targets, probs = collect_predictions(model, val_loader, device)

    # 1. Compute and print table
    metrics = compute_metrics_table(targets, probs)
    print_and_save_table(metrics, Path("metrics_summary.csv"))

    # 2. Plots
    plot_roc_curves(targets, probs, Path("roc_curves.png"))
    plot_confusion_matrices(targets, probs, Path("confusion_matrices.png"))
    plot_metrics_bars(metrics, Path("metrics_bar_chart.png"))

    print("\nAll evaluation artifacts generated successfully.")


if __name__ == "__main__":
    main()

