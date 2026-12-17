"""Build report tables and figures from aggregate JSON and saved predictions.

Usage (from report/): python scripts/build_assets.py MANIFEST.json COMPARISON.json
Writes tables/*.tex and figures/roc_validation.pdf.
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).parent))
from compare_models import COMPARISONS as COMPARISON_STEPS  # noqa: E402
from compare_models import LABELS, MODELS, load_frames  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "simple_cnn": "Simple CNN",
    "branched_cnn": "Branched CNN",
    "resnet_tcn": "ResNet-18 + TCN",
    "dinov2_tcn": "DINOv2 + TCN",
    "final": "Task-Decoupled DINOv2-TCN",
}
SHORT = {
    "blurry": "Blur",
    "roi": "ROI abs.",
    "reflections": "Refl.",
    "blood": "Blood",
    "occlusion": "Occl.",
}
STEP_NAMES = {
    ("simple_cnn", "branched_cnn"): "Simple $\\to$ Branched CNN",
    ("branched_cnn", "resnet_tcn"): "Branched CNN $\\to$ ResNet+TCN",
    ("resnet_tcn", "dinov2_tcn"): "ResNet $\\to$ DINOv2 features",
    ("dinov2_tcn", "final"): "+ ROI branch, $t_0$ TCNs",
    ("simple_cnn", "final"): "Simple CNN $\\to$ Task-Decoupled",
}
COLORS = {
    "simple_cnn": "#9a9a9a",
    "branched_cnn": "#5f5f5f",
    "resnet_tcn": "#7fa7c9",
    "dinov2_tcn": "#27506A",
    "final": "#C0592B",
}


def fmt(value: float, digits: int = 2) -> str:
    return "--" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def dataset_table() -> str:
    stats = json.loads((ROOT / "data/dataset_stats.json").read_text())
    rows = [
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"Split & Videos & Frames & Blur & ROI abs. & Refl. & Blood & Occl. & $t_0$ vis. \\",
        r" & & & \multicolumn{5}{c}{\% of frames (videos)} & videos \\",
        r"\midrule",
    ]
    for name, label in (
        ("train", "Train"),
        ("validation", "Val."),
        ("test", "Test"),
        ("all", "All"),
    ):
        split = stats["splits"][name]
        cells = [
            f"{100 * p / split['frames']:.1f}\\,\\% ({v})"
            for p, v in zip(split["pos_frames"], split["pos_videos"])
        ]
        if name == "all":
            rows.append(r"\midrule")
        rows.append(
            f"{label} & {split['videos']} & {split['frames']:,} & "
            + " & ".join(cells)
            + f" & {split['t0_visible']} \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows).replace(",", "{,}")


def _ci(record: dict, key: str) -> str:
    low, high = record.get("ci95", {}).get(key, (np.nan, np.nan))
    return f"{fmt(record['metrics'][key])} {{\\scriptsize[{fmt(low)}, {fmt(high)}]}}"


def _cv(cv: dict, model: str, key: str, digits: int = 2, interval: bool = True) -> str:
    """CV mean with its 95% CI over folds."""
    entry = cv.get(model, {}).get(key)
    if not entry:
        return "--"
    if not interval:
        return fmt(entry["mean"], digits)
    low, high = (
        entry["mean"] - entry["ci95_half_width"],
        entry["mean"] + entry["ci95_half_width"],
    )
    return f"{fmt(entry['mean'], digits)} {{\\scriptsize[{fmt(low, digits)}, {fmt(high, digits)}]}}"


def _name(model: str) -> str:
    return r"\textbf{Task-Decoupled DINOv2-TCN}" if model == "final" else NAMES[model]


def main_table(comparison: dict) -> str:
    cv = comparison["cv"]["models"]
    rows = [
        r"\begin{tabular}{@{}l|ccc|cc@{}}",
        r"\toprule",
        (
            r" & \multicolumn{3}{c|}{5-fold CV: macro score, mean [95\% CI]}"
            r" & \multicolumn{2}{c}{CV: $t_0$ error (frames)} \\"
        ),
        r"Model & AUC & AP & F1 & MAE & max \\",
        r"\midrule",
    ]
    for model in MODELS:
        if model not in cv:
            continue
        cells = [_cv(cv, model, key) for key in ("macro_auc", "macro_ap", "macro_f1")]
        worst = cv.get(model, {}).get("t0_max_error")
        cells += [
            _cv(cv, model, "t0_mae", interval=False),
            str(int(max(worst["folds"]))) if worst else "--",
        ]
        rows.append(f"{_name(model)} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def steps_table(comparison: dict) -> str:
    """Mean change of each step over the CV folds, with paired t-test p-values."""
    cv_tests = comparison["cv"]["paired_t"]
    rows = [
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{5-fold CV: $\Delta$ ($p$)} \\",
        r"Step & AUC & AP & $t_0$ MAE \\",
        r"\midrule",
    ]

    def cell(items, first, second, metric, key):
        for item in items:
            if (
                item["from"] == first
                and item["to"] == second
                and item["metric"] == metric
            ):
                return f"{item[key]:+.3f} ({_p(item['p'])})"
        return "--"

    for first, second in COMPARISON_STEPS:
        cells = [
            cell(cv_tests, first, second, m, "mean_difference")
            for m in ("macro_auc", "macro_ap", "t0_mae")
        ]
        rows.append(f"{STEP_NAMES[(first, second)]} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def _p(value: float) -> str:
    return (
        "$<$0.001"
        if value < 0.001
        else f"{value:.3f}"
        if value < 0.01
        else f"{value:.2f}"
    )


def test_table(comparison: dict) -> str:
    """The final model on the test videos, with thresholds from the CV folds."""
    record = comparison["splits"]["test"]["models"]["final"]
    metrics, t0 = record["metrics"], record["t0"]
    without = comparison["splits"]["test"]["roi_without_top_video"]
    roi = without["models"]["final"]
    rows = [
        r"\begin{tabular}{@{}lc@{}}",
        r"\toprule",
        r"Metric (45 test videos) & Value \\",
        r"\midrule",
        f"Macro AUC & {_ci(record, 'macro_auc')} \\\\",
        f"Macro AP & {_ci(record, 'macro_ap')} \\\\",
        f"Macro F1 / accuracy & {fmt(metrics['macro_f1'])} / {fmt(metrics['macro_acc'])} \\\\",
        f"ROI absent: AP / F1 & {fmt(metrics['roi_ap'])} / {fmt(metrics['roi_f1'])} \\\\",
        f"\\quad without the outlier video & {fmt(roi['ap'])} / {fmt(roi['f1'])} \\\\",
        f"$t_0$ MAE / max error (frames) & {fmt(t0['mae'])} / {t0['max_error']} \\\\",
        f"$t_0$ visible: AUC & {fmt(t0['presence_auc'])} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(rows)


def per_label_table(comparison: dict) -> str:
    cv = comparison["cv"]["models"]
    rows = [
        r"\begin{tabular}{@{}l" + "c" * len(LABELS) + r"@{}}",
        r"\toprule",
        "Model & " + " & ".join(SHORT[label] for label in LABELS) + r" \\",
        r"\midrule",
    ]
    for metric, title in (
        ("auc", "ROC-AUC"),
        ("ap", "Average precision"),
        ("f1", "F1 (fitted threshold)"),
    ):
        rows.append(
            f"\\multicolumn{{{len(LABELS) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"
        )
        for model in MODELS:
            if model in cv:
                rows.append(
                    f"{NAMES[model]} & "
                    + " & ".join(
                        _cv(cv, model, f"{label}_{metric}", interval=False)
                        for label in LABELS
                    )
                    + r" \\"
                )
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def calibration_table(manifest: dict, manifest_dir: Path) -> str:
    """Share of truly positive frames by score bin, pooled over the CV folds' validation videos."""
    base = (manifest_dir / manifest["base"]).resolve()
    frames = [
        load_frames(manifest["splits"][f"fold{k}"]["final"], base) for k in range(1, 6)
    ]
    targets = np.vstack([f[1] for f in frames])
    scores = np.vstack([f[2] for f in frames])
    edges = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
    rows = [
        r"\begin{tabular}{@{}l" + "c" * len(LABELS) + r"@{}}",
        r"\toprule",
        "Score & " + " & ".join(SHORT[label] for label in LABELS) + r" \\",
        r"\midrule",
    ]
    for low, high in pairwise(edges):
        inside = (scores >= low) & ((scores < high) if high < 1 else (scores <= high))
        cells = [
            f"{100 * targets[inside[:, j], j].mean():.0f}\\,\\%"
            for j in range(len(LABELS))
        ]
        rows.append(f"{low:.1f}--{high:.1f} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def fold_figure(comparison: dict, path: Path) -> None:
    """Macro AP of each model in each fold: levels vary between folds, the ranking less."""
    cv = comparison["cv"]["models"]
    models = [m for m in MODELS if m in cv]
    values = np.array([cv[m]["macro_ap"]["folds"] for m in models])  # models x folds
    fig, axis = plt.subplots(figsize=(3.4, 1.5))
    x = np.arange(len(models))
    for fold in range(values.shape[1]):
        axis.plot(
            x, values[:, fold], color="#b8b8b8", lw=0.9, marker="o", ms=2.5, zorder=1
        )
    axis.plot(
        x,
        values.mean(axis=1),
        color="#C0592B",
        lw=1.8,
        marker="o",
        ms=4,
        zorder=2,
        label="mean of 5 folds",
    )
    axis.set_xticks(
        x,
        [
            NAMES[m]
            .replace(" + ", "\n+ ")
            .replace(" CNN", "\nCNN")
            .replace("Task-Decoupled DINOv2-TCN", "Task-Decoupled\nDINOv2-TCN")
            for m in models
        ],
        fontsize=6.5,
    )
    axis.set_ylabel("Macro AP", fontsize=7)
    axis.tick_params(axis="y", labelsize=6.5)
    axis.plot([], [], color="#b8b8b8", lw=0.9, marker="o", ms=2.5, label="one fold")
    axis.legend(fontsize=6.5, frameon=False, loc="upper left")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})


def roc_figure(manifest: dict, manifest_dir: Path, path: Path) -> None:
    """ROC curves per label, pooling the validation videos of the five CV folds."""
    base = (manifest_dir / manifest["base"]).resolve()
    folds = [manifest["splits"][f"fold{k}"] for k in range(1, 6)]
    fig, axes = plt.subplots(1, len(LABELS), figsize=(7.1, 1.75), sharey=True)
    for model in MODELS:
        if not all(model in fold for fold in folds):
            continue
        loaded = [load_frames(fold[model], base) for fold in folds]
        targets = np.vstack([frames[1] for frames in loaded])
        scores = np.vstack([frames[2] for frames in loaded])
        for column, axis in enumerate(axes):
            fpr, tpr, _ = roc_curve(targets[:, column], scores[:, column])
            axis.plot(
                fpr,
                tpr,
                color=COLORS[model],
                lw=1.1 if model != "final" else 1.6,
                label=NAMES[model],
            )
    for column, axis in enumerate(axes):
        axis.plot([0, 1], [0, 1], color="#cccccc", lw=0.6, ls="--")
        axis.set_title(SHORT[LABELS[column]], fontsize=8)
        axis.set_xlabel("False positive rate", fontsize=7)
        axis.tick_params(labelsize=6)
        axis.set_aspect("equal")
    axes[0].set_ylabel("True positive rate", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.4)
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})


def main() -> None:
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    if (ROOT / "data/dataset_stats.json").is_file():
        (ROOT / "tables/dataset.tex").write_text(dataset_table() + "\n")
    if len(sys.argv) < 3:
        return
    manifest_path = Path(sys.argv[1])
    manifest = json.loads(manifest_path.read_text())
    comparison = json.loads(Path(sys.argv[2]).read_text())
    (ROOT / "tables/main_results.tex").write_text(main_table(comparison) + "\n")
    (ROOT / "tables/per_label.tex").write_text(per_label_table(comparison) + "\n")
    (ROOT / "tables/steps.tex").write_text(steps_table(comparison) + "\n")
    (ROOT / "tables/test.tex").write_text(test_table(comparison) + "\n")
    (ROOT / "tables/calibration.tex").write_text(
        calibration_table(manifest, manifest_path.parent) + "\n"
    )
    roc_figure(manifest, manifest_path.parent, ROOT / "figures/roc_validation.pdf")
    fold_figure(comparison, ROOT / "figures/folds.pdf")


if __name__ == "__main__":
    main()
