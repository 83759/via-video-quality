"""Build report tables and figures from aggregate JSON and saved predictions.

Usage (from report_final/): python scripts/build_assets.py MANIFEST.json COMPARISON.json
Writes tables/*.tex and figures/roc_validation.pdf.
"""

from __future__ import annotations

import json
import sys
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
    "final": "Final model",
}
SHORT = {"blurry": "Blur", "roi": "ROI abs.", "reflections": "Refl.", "blood": "Blood", "occlusion": "Occl."}
STEP_NAMES = {
    ("simple_cnn", "branched_cnn"): "Simple $\\to$ Branched CNN",
    ("branched_cnn", "resnet_tcn"): "Branched CNN $\\to$ ResNet+TCN",
    ("resnet_tcn", "dinov2_tcn"): "ResNet $\\to$ DINOv2 features",
    ("dinov2_tcn", "final"): "+ ROI branch",
    ("simple_cnn", "final"): "Simple CNN $\\to$ final",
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
        r"Split & Vid. & Frames & Blur & ROI abs. & Refl. & Blood & Occl. & $t_0$ vis. \\",
        r"\midrule",
    ]
    for name, label in (("train", "Train"), ("validation", "Val."), ("test", "Test"), ("all", "All")):
        split = stats["splits"][name]
        cells = [
            f"{100 * p / split['frames']:.1f} ({v})"
            for p, v in zip(split["pos_frames"], split["pos_videos"])
        ]
        if name == "all":
            rows.append(r"\midrule")
        rows.append(
            f"{label} & {split['videos']} & {split['frames']:,} & " + " & ".join(cells)
            + f" & {split['t0_visible']} \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows).replace(",", "{,}")


def _ci(record: dict, key: str) -> str:
    low, high = record.get("ci95", {}).get(key, (np.nan, np.nan))
    return f"{fmt(record['metrics'][key])} {{\\scriptsize[{fmt(low)}, {fmt(high)}]}}"


def _mean_sd(cv: dict, model: str, key: str, digits: int = 2) -> str:
    entry = cv.get(model, {}).get(key)
    return f"{fmt(entry['mean'], digits)}$\\pm${fmt(entry['sd'], digits)}" if entry else "--"


def main_table(comparison: dict) -> str:
    holdout = comparison["splits"]["holdout"]["models"]
    cv = comparison["cv"]["models"]
    rows = [
        r"\begin{tabular}{@{}l|ccc|ccc|cc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c|}{Validation split (51 videos), 95\% CI}"
        r" & \multicolumn{3}{c|}{5-fold CV, mean$\pm$SD} & \multicolumn{2}{c}{$t_0$ MAE (frames)} \\",
        r"Model & AUC & AP & F1 & AUC & AP & F1 & Val. & CV \\",
        r"\midrule",
    ]
    for model in MODELS:
        if model not in holdout:
            continue
        record = holdout[model]
        t0 = record.get("t0") or {}
        cells = [_ci(record, key) for key in ("macro_auc", "macro_ap", "macro_f1")]
        cells += [_mean_sd(cv, model, key) for key in ("macro_auc", "macro_ap", "macro_f1")]
        cells += [fmt(t0.get("mae", np.nan)), _mean_sd(cv, model, "t0_mae")]
        name = NAMES[model] if model != "final" else r"\textbf{Final model}"
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def steps_table(comparison: dict) -> str:
    """Change of each step on validation (paired bootstrap) and CV (paired t-test)."""
    tests = comparison["splits"]["holdout"].get("paired_bootstrap", [])
    cv_tests = comparison["cv"]["paired_t"]
    rows = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Validation $\Delta$ ($p$)} & \multicolumn{2}{c}{CV $\Delta$ ($p$)} \\",
        r"Step & AUC & AP & AUC & AP \\",
        r"\midrule",
    ]

    def cell(items, first, second, metric, key):
        for item in items:
            if item["from"] == first and item["to"] == second and item["metric"] == metric:
                return f"{item[key]:+.3f} ({_p(item['p_bootstrap' if 'p_bootstrap' in item else 'p'])})"
        return "--"

    for first, second in COMPARISON_STEPS:
        cells = [cell(tests, first, second, m, "difference") for m in ("macro_auc", "macro_ap")]
        cells += [cell(cv_tests, first, second, m, "mean_difference") for m in ("macro_auc", "macro_ap")]
        rows.append(f"{STEP_NAMES[(first, second)]} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def _p(value: float) -> str:
    return "$<$0.001" if value < 0.001 else f"{value:.3f}" if value < 0.01 else f"{value:.2f}"


def per_label_table(comparison: dict, split: str = "holdout") -> str:
    models = comparison["splits"][split]["models"]
    rows = [
        r"\begin{tabular}{@{}l" + "c" * len(LABELS) + r"@{}}",
        r"\toprule",
        "Model & " + " & ".join(SHORT[l] for l in LABELS) + r" \\",
        r"\midrule",
    ]
    for metric, title in (("auc", "ROC-AUC"), ("ap", "Average precision"), ("f1", "F1 (fitted threshold)")):
        rows.append(f"\\multicolumn{{{len(LABELS) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for model in MODELS:
            if model in models:
                metrics = models[model]["metrics"]
                rows.append(
                    f"{NAMES[model]} & " + " & ".join(fmt(metrics[f'{l}_{metric}']) for l in LABELS) + r" \\"
                )
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def roc_figure(manifest: dict, manifest_dir: Path, path: Path) -> None:
    base = (manifest_dir / manifest["base"]).resolve()
    split = manifest["splits"]["holdout"]
    fig, axes = plt.subplots(1, len(LABELS), figsize=(7.1, 1.75), sharey=True)
    for model in MODELS:
        if model not in split:
            continue
        _, targets, scores = load_frames(split[model], base)
        for column, axis in enumerate(axes):
            fpr, tpr, _ = roc_curve(targets[:, column], scores[:, column])
            axis.plot(fpr, tpr, color=COLORS[model], lw=1.1 if model != "final" else 1.6,
                      label=NAMES[model])
    for column, axis in enumerate(axes):
        axis.plot([0, 1], [0, 1], color="#cccccc", lw=0.6, ls="--")
        axis.set_title(SHORT[LABELS[column]], fontsize=8)
        axis.set_xlabel("False positive rate", fontsize=7)
        axis.tick_params(labelsize=6)
        axis.set_aspect("equal")
    axes[0].set_ylabel("True positive rate", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.4)
    fig.savefig(path, bbox_inches="tight")


def main() -> None:
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "tables/dataset.tex").write_text(dataset_table() + "\n")
    if len(sys.argv) < 3:
        return
    manifest_path = Path(sys.argv[1])
    manifest = json.loads(manifest_path.read_text())
    comparison = json.loads(Path(sys.argv[2]).read_text())
    (ROOT / "tables/main_results.tex").write_text(main_table(comparison) + "\n")
    (ROOT / "tables/per_label.tex").write_text(per_label_table(comparison) + "\n")
    (ROOT / "tables/steps.tex").write_text(steps_table(comparison) + "\n")
    roc_figure(manifest, manifest_path.parent, ROOT / "figures/roc_validation.pdf")


if __name__ == "__main__":
    main()
