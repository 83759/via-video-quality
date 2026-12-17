"""Select each branch's setting by cross-validation and write the comparison manifest.

Reads local runs from RESULTS/experiments or downloads from RESULTS/<job>/experiments.
For each branch, compare the candidate means across folds 1-5. The holdout and
test runs only supply predictions for the selected model.

- quality TCN and ROI branch: lowest validation loss;
- t0 TCN: lowest t0 MAE, then highest exact rate;
- presence TCN: highest presence accuracy, then lowest t0 MAE.

Writes MANIFEST (input of compare_models.py) and ``cv_selection.json`` next
to it.

Usage: python build_manifest.py RESULTS FINAL_RUN TEST_RUN MANIFEST
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

FOLDS = tuple(f"fold{i}" for i in range(1, 6))
BRANCHES = {
    # branch: (trials file, criteria as (column, sign); lower sign*value is better)
    "quality_tcn": ("trials_quality.csv", (("validation_loss", 1),)),
    "roi_branch": ("trials_roi.csv", (("validation_loss", 1),)),
    "t0_loc": (
        "trials_t0_loc.csv",
        (("validation_t0_mae", 1), ("validation_t0_exact", -1)),
    ),
    "t0_event": (
        "trials_t0.csv",
        (("validation_t0_presence_acc", -1), ("validation_t0_mae", 1)),
    ),
}
BASELINES = ("simple_cnn", "branched_cnn", "resnet_tcn")


def runs(results: Path, experiment: str) -> dict[tuple[str, bool], Path]:
    """Latest complete run per (split, augment) of one experiment, keyed by its settings."""
    return {key: dirs[-1] for key, dirs in all_runs(results, experiment).items()}


def all_runs(results: Path, experiment: str) -> dict[tuple[str, bool], list[Path]]:
    """Every run per (split, augment), oldest first (run directories are timestamps)."""
    found: dict[tuple[str, bool], list[Path]] = {}
    pattern = f"experiments/{experiment}/*/settings.json"
    # Keep downloaded jobs separate from local runs if both layouts exist.
    paths = list(results.glob(f"*/{pattern}")) or list(results.glob(pattern))
    for settings in sorted(paths, key=lambda path: path.parent.name):
        record = json.loads(settings.read_text())
        found.setdefault(
            (record["split"], bool(record.get("augment", False))), []
        ).append(settings.parent)
    return found


class SplitRuns:
    """The candidates of one split, merged over its runs: a rerun of one candidate wins."""

    def __init__(self, dirs: list[Path]):
        self.dirs = dirs

    def candidate(self, branch: str, name: str) -> Path:
        for run in reversed(self.dirs):
            if (run / branch / name / "predictions.csv").is_file():
                return run / branch / name
        raise SystemExit(
            f"No complete {branch}/{name} in {[str(d) for d in self.dirs]}"
        )

    def names(self, branch: str) -> list[str]:
        names = {
            path.name
            for run in self.dirs
            for path in (run / branch).glob("candidate_*")
        }
        return sorted(names, key=lambda name: int(name.split("_")[1]))


def trial(directory: Path, branch: str) -> dict[str, float]:
    file, _ = BRANCHES[branch]
    with (directory / file).open(newline="") as handle:
        (row,) = list(csv.DictReader(handle))
    values = {}
    for key, value in row.items():
        try:
            values[key] = float(value)
        except (TypeError, ValueError):
            continue  # names such as the augmentation preset
    return values


def select(cv_runs: dict[str, SplitRuns], branch: str) -> dict:
    """The candidate with the best mean criteria over the folds."""
    _, criteria = BRANCHES[branch]
    names = cv_runs[FOLDS[0]].names(branch)
    table = []
    for name in names:
        values = [
            trial(cv_runs[fold].candidate(branch, name), branch) for fold in FOLDS
        ]
        means = {
            column: float(np.mean([v[column] for v in values]))
            for column, _ in criteria
        }
        table.append(
            {
                "candidate": name,
                "settings": json.loads(
                    (
                        cv_runs[FOLDS[0]].candidate(branch, name) / "candidate.json"
                    ).read_text()
                ),
                "fold_means": means,
                "folds": {
                    column: [v[column] for v in values] for column, _ in criteria
                },
            }
        )
    best = min(
        table,
        key=lambda row: tuple(sign * row["fold_means"][c] for c, sign in criteria),
    )
    return {"selected": best["candidate"], "candidates": table}


def relative(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def baseline_predictions(run_dir: Path, results: Path) -> dict:
    predictions = {}
    for model in BASELINES:
        directory = run_dir / model
        record = {"pred": relative(directory / "predictions.csv", results)}
        events = directory / "t0_predictions.csv"
        if events.is_file():
            record["t0"] = relative(events, results)
        predictions[model] = record
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "final_run", type=Path, help="dinov2_final run directory (validation)"
    )
    parser.add_argument(
        "test_run", type=Path, help="dinov2_final_evaluate run directory"
    )
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    results = args.results.resolve()

    cv = all_runs(results, "dinov2_final_cv")
    baselines = runs(results, "model_comparison")
    # Runs recorded with augmented temporal features were an exploration, not the reported model.
    plain = {
        split: SplitRuns(dirs) for (split, augment), dirs in cv.items() if not augment
    }
    missing = [
        s for s in (*FOLDS, "holdout") if s not in plain or (s, False) not in baselines
    ]
    if missing:
        raise SystemExit(f"Missing runs for: {missing}")

    selection = {branch: select(plain, branch) for branch in BRANCHES}
    chosen = {branch: record["selected"] for branch, record in selection.items()}

    final_run = args.final_run.resolve()
    test_run = args.test_run.resolve()
    splits: dict = {
        "holdout": {
            "dinov2_tcn": {
                "pred": relative(
                    final_run / "candidates/quality_tcn/predictions.csv", results
                ),
                "t0": relative(
                    final_run / "candidates/quality_tcn/t0_predictions.csv", results
                ),
            },
            "final": {
                "pred": relative(final_run / "validation/predictions.csv", results),
                "t0": relative(final_run / "validation/t0_predictions.csv", results),
                "presence": relative(
                    final_run / "validation/t0_predictions.csv", results
                ),
            },
        },
        "test": {
            "final": {
                "pred": relative(test_run / "test/predictions.csv", results),
                "t0": relative(test_run / "test/t0_predictions.csv", results),
                "presence": relative(test_run / "test/t0_predictions.csv", results),
            }
        },
    }
    splits["holdout"].update(
        baseline_predictions(baselines[("holdout", False)], results)
    )

    for fold in FOLDS:

        def path(branch: str, file: str, fold: str = fold) -> str:
            return relative(
                plain[fold].candidate(branch, chosen[branch]) / file, results
            )

        record = {
            "dinov2_tcn": {
                "pred": path("quality_tcn", "predictions.csv"),
                "t0": path("quality_tcn", "t0_predictions.csv"),
            },
            "final": {
                "pred": path("quality_tcn", "predictions.csv"),
                "replace": {"roi": path("roi_branch", "predictions.csv")},
                "t0": path("t0_loc", "t0_predictions.csv"),
                "presence": path("t0_event", "t0_predictions.csv"),
            },
        }
        record.update(baseline_predictions(baselines[(fold, False)], results))
        splits[fold] = record

    manifest = {
        "base": os.path.relpath(results, args.manifest.resolve().parent),
        "bootstrap": ["test"],
        "thresholds_from": {"test": list(FOLDS)},
        # Scored in order: the test set reuses the folds' thresholds, so it comes last.
        "splits": {name: splits[name] for name in ("holdout", *FOLDS, "test")},
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    (args.manifest.parent / "cv_selection.json").write_text(
        json.dumps(selection, indent=2) + "\n"
    )

    print(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
