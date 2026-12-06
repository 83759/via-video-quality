"""Build report tables and vector figures from safe aggregate data only."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORT_DIR = Path(__file__).resolve().parent
NAVY = "#254e68"
ORANGE = "#b95726"
LIGHT_GREY = "#e5e9ec"


def read_rows(name: str) -> list[dict]:
    with (REPORT_DIR / "tables" / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def metric_cell(value: str) -> str:
    if value == "TODO":
        return r"\pending"
    if value == "NA":
        return "--"
    return f"{float(value):.3f}"


def write_comparison_tables() -> None:
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        r"Model & Macro-F1 & ROI & Blur & Refl. & Blood & Occl. & $t_0$ MAE \\",
        r"\midrule",
    ]
    for row in read_rows("model_comparison.csv"):
        values = [
            metric_cell(row[key])
            for key in ("macro_f1", "roi", "blurry", "reflections", "blood", "occlusion", "t0_mae")
        ]
        lines.append(row["model"] + " & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (REPORT_DIR / "tables" / "model_comparison.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        r"\begin{tabularx}{\columnwidth}{@{}lXc@{}}",
        r"\toprule",
        r"Factor & Contrast; endpoint & Control $\to$ variant \\",
        r"\midrule",
    ]
    for row in read_rows("ablations.csv"):
        endpoint = row["endpoint"].replace("t0", r"$t_0$")
        result = r"\pending"
        if row["status"] == "verified":
            result = metric_cell(row["control"]) + r" $\to$ " + metric_cell(row["variant"])
        lines.append(
            f"{row['factor']} & {row['contrast']}; {endpoint} & "
            + result + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    (REPORT_DIR / "tables" / "ablations.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_tables(evidence: dict) -> None:
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Run / population & Frames & F1 & AUC \\",
        r"\midrule",
    ]
    names = [
        "v1 / historical val.",
        "v2 / historical val.",
        "v3 / historical val.",
        "CNN / fitted val.",
        "CNN / test",
    ]
    for name, row in zip(names, evidence["experiments"]):
        auc = "--" if row["macro_auc"] is None else f"{row['macro_auc']:.3f}"
        lines.append(
            f"{name} & {row['frames']:,} & {row['macro_f1']:.3f} & {auc} "
            + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (REPORT_DIR / "tables" / "experiments.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Label & Val. F1 & Test F1 & Test P & Test R \\",
        r"\midrule",
    ]
    for row in evidence["cnn_labels"]:
        name = "ROI absent" if row["label"] == "roi" else row["label"].capitalize()
        values = " & ".join(
            f"{row[key]:.3f}"
            for key in ("validation_f1", "test_f1", "test_precision", "test_recall")
        )
        lines.append(f"{name} & {values} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (REPORT_DIR / "tables" / "cnn_labels.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def draw_roi_scores(axis, evidence: dict) -> None:
    summaries = []
    selected = evidence["selected_roi_videos"]
    for split in ("validation", "test"):
        quantiles = selected[split]["positive_scores"]["quantiles"]
        summaries.append(
            dict(
                label="Validation" if split == "validation" else "Test",
                med=quantiles["median"],
                q1=quantiles["p25"],
                q3=quantiles["p75"],
                whislo=quantiles["min"],
                whishi=quantiles["max"],
                fliers=[],
            )
        )
    axis.bxp(
        summaries, showfliers=False, widths=0.4,
        boxprops={"color": NAVY}, whiskerprops={"color": NAVY},
        capprops={"color": NAVY}, medianprops={"color": ORANGE},
    )
    axis.axhline(
        selected["validation"]["threshold"],
        color=ORANGE,
        linestyle="--",
        linewidth=1.1,
        label="Fixed threshold 0.358",
    )
    axis.set(ylabel="ROI-absence score", ylim=(0, 0.44))
    axis.set_xticks([1, 2], ["Validation\n120/120 detected", "Test\n2/120 detected"])
    axis.legend(loc="lower left", fontsize=8, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)


def plot_roi_scores(evidence: dict) -> None:
    figure, axis = plt.subplots(figsize=(3.35, 2.25), layout="constrained")
    draw_roi_scores(axis, evidence)
    figure.savefig(REPORT_DIR / "figures" / "roi_score_transfer.pdf")
    plt.close(figure)


def plot_prevalence(dataset: dict) -> None:
    names = {
        "blurry": "Blurry", "roi": "ROI absent", "reflections": "Reflections",
        "blood": "Blood", "occlusion": "Occlusion",
    }
    rows = dataset["prevalence"]
    figure, axis = plt.subplots(figsize=(3.35, 1.95), layout="constrained")
    values = [100 * row["prevalence"] for row in rows]
    bars = axis.barh(
        [names[row["label"]] for row in rows], values, height=0.6,
        color=[ORANGE if row["label"] == "roi" else NAVY for row in rows],
    )
    axis.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=4, fontsize=9)
    axis.invert_yaxis()
    axis.set(xlabel="Positive annotated frames (%)", xlim=(0, 21))
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    figure.savefig(REPORT_DIR / "figures" / "dataset_prevalence.pdf")
    plt.close(figure)


def plot_roi_generalization(evidence: dict, dataset: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(7.05, 1.95), layout="constrained")
    concentration = dataset["roi_concentration"]
    counts = [
        (concentration["above_threshold_videos"], concentration["videos"]),
        (concentration["above_threshold_roi_positives"], concentration["all_roi_positives"]),
    ]
    shares = [100 * positive / total for positive, total in counts]
    positions = [0.85, 0.05]
    axes[0].barh(positions, [100, 100], color=LIGHT_GREY, height=0.28)
    axes[0].barh(positions, shares, color=ORANGE, height=0.28)
    for y, share, (count, total), label in zip(
        positions, shares, counts, ("videos", "ROI-positive frames")
    ):
        axes[0].text(0, y + 0.22, f"{count}/{total} {label} ({share:.1f}%)", fontsize=9)
    axes[0].set(xlim=(0, 100), ylim=(-0.45, 1.5), yticks=[], xlabel="Share of each population (%)")
    axes[0].set_title("(a) Videos above 25% ROI absence", loc="left", fontsize=9, fontweight="bold")
    axes[0].spines[["top", "right", "left"]].set_visible(False)
    draw_roi_scores(axes[1], evidence)
    axes[1].set_title("(b) Same checkpoint and threshold", loc="left", fontsize=9, fontweight="bold")
    figure.savefig(REPORT_DIR / "figures" / "roi_generalization.pdf")
    plt.close(figure)


def main() -> None:
    evidence = json.loads((REPORT_DIR / "tables" / "evidence.json").read_text(encoding="utf-8"))
    dataset = json.loads((REPORT_DIR / "data" / "dataset.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    (REPORT_DIR / "figures").mkdir(exist_ok=True)
    write_comparison_tables()
    plot_prevalence(dataset)
    plot_roi_generalization(evidence, dataset)
    print("Built two submission tables and two aggregate figures; from bundled data.")


if __name__ == "__main__":
    main()
