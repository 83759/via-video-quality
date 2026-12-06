"""Check report dependencies, citations and aggregate arithmetic without LaTeX."""

import csv
import json
import math
import re
from pathlib import Path


REPORT_DIR = Path(__file__).resolve().parent


def expand_inputs(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)

    def include(match):
        name = Path(match[1])
        if not name.suffix:
            name = name.with_suffix(".tex")
        return expand_inputs(REPORT_DIR / name)

    return re.sub(r"\\input\{([^}]+)\}", include, text)


def check_latex(text: str) -> None:
    if r"\mathbb" in text:
        assert r"\usepackage{amssymb}" in text, "Indicator equation needs amssymb"

    depth = 0
    for brace in re.findall(r"(?<!\\)[{}]", text):
        depth += 1 if brace == "{" else -1
        assert depth >= 0, "Closing brace without opening brace"
    assert depth == 0, "Unclosed braces"

    stack = []
    for operation, name in re.findall(r"\\(begin|end)\{([^}]+)\}", text):
        if operation == "begin":
            stack.append(name)
        else:
            assert stack and stack.pop() == name, f"Unbalanced environment: {name}"
    assert not stack, f"Unclosed environments: {stack}"

    labels = re.findall(r"\\label\{([^}]+)\}", text)
    assert len(labels) == len(set(labels)), "Duplicate labels"
    references = re.findall(r"\\(?:ref|pageref)\{([^}]+)\}", text)
    assert set(references) <= set(labels), "Missing reference labels"

    keys = set(
        re.findall(
            r"@\w+\{([^,]+),",
            (REPORT_DIR / "references.bib").read_text(encoding="utf-8"),
        )
    )
    citations = {
        key.strip()
        for group in re.findall(r"\\cite\{([^}]+)\}", text)
        for key in group.split(",")
    }
    assert citations <= keys, f"Missing citation keys: {citations - keys}"
    for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
        assert (REPORT_DIR / name).is_file(), f"Missing figure: {name}"
    print(f"LaTeX dependencies: {len(labels)} labels; {len(citations)} citation keys.")


def check_aggregates(evidence: dict) -> None:
    labels = evidence["cnn_labels"]
    validation = evidence["experiments"][3]
    test = evidence["experiments"][4]
    for key, expected in (
        ("validation_f1", validation["macro_f1"]),
        ("validation_auc", validation["macro_auc"]),
        ("validation_ap", validation["macro_ap"]),
        ("test_f1", test["macro_f1"]),
    ):
        assert math.isclose(sum(row[key] for row in labels) / 5, expected)
    for row in labels:
        tp, fp, fn = (row[f"test_{name}"] for name in ("tp", "fp", "fn"))
        assert math.isclose(row["test_f1"], 2 * tp / (2 * tp + fp + fn))
        assert math.isclose(row["test_precision"], tp / (tp + fp))
        assert math.isclose(row["test_recall"], tp / (tp + fn))

    splits = evidence["roi_split_summary"]
    overall = next(row for row in splits if row["split"] == "all")
    parts = [row for row in splits if row["split"] != "all"]
    for key in ("observed_videos", "observed_frames_before", "observed_frames_after"):
        assert overall[key] == sum(row[key] for row in parts)

    training = evidence["cnn_training"]
    history = training["history"]
    assert len(history["train_loss"]) == training["settings"]["num_epochs"]
    assert history["best_epoch"] == 1 + min(
        range(len(history["validation_loss"])), key=history["validation_loss"].__getitem__
    )
    assert min(history["validation_loss"]) == training["best_validation_loss"]

    for split, selected in evidence["selected_roi_videos"].items():
        scores = selected["positive_scores"]
        assert selected["tp"] + selected["fn"] == scores["count"]
        assert math.isclose(
            selected["tp"] / scores["count"], scores["fraction_at_or_above"]
        ), split
    print("Aggregate arithmetic: means, P/R/F1, split totals, best epoch and ROI counts agree.")

    for claim in evidence["reported_unverified"]:
        assert claim["status"] == "awaiting_experiment_artifact_verification"
        assert claim["included_in_verified_tables"] is False
    print("Team-reported 0.531 remains outside the verified comparison table.")


def check_visual_data() -> None:
    dataset = json.loads((REPORT_DIR / "data" / "dataset.json").read_text(encoding="utf-8"))
    for row in dataset["prevalence"]:
        assert row["frames"] == 35991
        assert math.isclose(row["prevalence"], row["positives"] / row["frames"])
    concentration = dataset["roi_concentration"]
    assert concentration["above_threshold_videos"] == 7
    assert concentration["above_threshold_roi_positives"] == 611
    assert math.isclose(concentration["roi_positive_share"], 611 / 858)

    for name in ("model_comparison.csv", "ablations.csv"):
        with (REPORT_DIR / "tables" / name).open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            assert row["status"] in {"verified", "pending"}
            if name == "model_comparison.csv":
                keys = ("macro_f1", "roi", "blurry", "reflections", "blood", "occlusion", "t0_mae")
                if row["status"] == "pending":
                    assert all(row[key] in {"TODO", "NA"} for key in keys)
                else:
                    assert row["evidence"] != "TODO" and row["split"] != "TODO"
                    f1 = [float(row[key]) for key in keys[1:-1]]
                    assert all(0 <= value <= 1 for value in f1)
                    assert math.isclose(float(row["macro_f1"]), sum(f1) / len(f1))
            elif row["status"] == "pending":
                assert row["control"] == row["variant"] == "TODO"
            else:
                assert row["evidence"] != "TODO" and row["split_hash"] != "TODO"
                assert float(row["control"]) >= 0 and float(row["variant"]) >= 0
    assert "0.531" not in (REPORT_DIR / "tables" / "model_comparison.tex").read_text()
    text = expand_inputs(REPORT_DIR / "main.tex")
    assert len(re.findall(r"\\begin\{figure\*?\}", text)) == 3
    assert len(re.findall(r"\\begin\{table\*?\}", text)) == 2
    assert "Evidence and completion checklist" not in text
    print("Visual data: five prevalences, ROI concentration, 3 figures and 2 tables checked.")


def main() -> None:
    check_latex(expand_inputs(REPORT_DIR / "main.tex"))
    evidence = json.loads(
        (REPORT_DIR / "tables" / "evidence.json").read_text(encoding="utf-8")
    )
    check_aggregates(evidence)
    check_visual_data()

    ethics = (REPORT_DIR / "sections" / "ethics.tex").read_text(encoding="utf-8")
    words = len(ethics.split())
    assert 200 <= words <= 400, f"Ethics section: {words} words"
    print(f"Ethics section: {words} whitespace-delimited words (required 200–400).")
    print("Static checks pass; compile and inspect the PDF to verify layout/page count.")


if __name__ == "__main__":
    main()
