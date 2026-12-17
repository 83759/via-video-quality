"""Compare models on identical validation videos from saved per-frame predictions.

Reads a JSON manifest mapping split -> model -> prediction files and writes
``comparison.json`` with per-label and macro F1, ROC-AUC and AP, video-level
bootstrap confidence intervals on the splits listed in ``bootstrap`` (the test set),
cross-validation fold statistics with paired t-tests, and t0 metrics.

Thresholds follow ``src/experiments/thresholds.py``: per label, the score that
maximizes F1 on the evaluated split (ties keep the highest threshold). A split
listed in ``thresholds_from`` (the test set) instead uses the median of the
thresholds fitted on the listed splits (the five CV folds).

Usage: python compare_models.py MANIFEST.json OUTPUT_DIR [--bootstrap B]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

LABELS = ("blurry", "roi", "reflections", "blood", "occlusion")
MODELS = ("simple_cnn", "branched_cnn", "resnet_tcn", "dinov2_tcn", "final")
COMPARISONS = (
    ("simple_cnn", "branched_cnn"),
    ("branched_cnn", "resnet_tcn"),
    ("resnet_tcn", "dinov2_tcn"),
    ("dinov2_tcn", "final"),
    ("simple_cnn", "final"),
)
MACROS = ("macro_f1", "macro_auc", "macro_ap", "macro_acc")
SEED = 42


def read_predictions(path: Path) -> dict[tuple[str, int], np.ndarray]:
    """Return (case_id, frame_index) -> (targets[5], scores[5])."""
    rows: dict[tuple[str, int], np.ndarray] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["case_id"], int(row["frame_index"]))
            entry = rows.setdefault(key, np.full((2, len(LABELS)), np.nan))
            column = LABELS.index(row["label"])
            entry[0, column] = float(row["target"])
            entry[1, column] = float(row["score"])
    return rows


def load_frames(spec: dict, base: Path) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray]:
    rows = read_predictions(base / spec["pred"])
    for label, path in spec.get("replace", {}).items():
        column = LABELS.index(label)
        other = read_predictions(base / path)
        if other.keys() != rows.keys():
            raise ValueError(f"Replacement frames differ for {path}")
        for key, entry in rows.items():
            if other[key][0, column] != entry[0, column]:
                raise ValueError(f"Target mismatch at {key} in {path}")
            entry[1, column] = other[key][1, column]
    keys = sorted(rows)
    data = np.stack([rows[key] for key in keys])
    if np.isnan(data).any():
        raise ValueError(f"Missing label rows in {spec['pred']}")
    return keys, data[:, 0, :].astype(int), data[:, 1, :]


def select_thresholds(targets: np.ndarray, scores: np.ndarray, default: float = 0.5) -> np.ndarray:
    thresholds = np.full(scores.shape[1], default)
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
        thresholds[column] = candidates[np.flatnonzero(f1 == f1.max())[-1]]
    return thresholds


def f1_at(truth: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    predicted = scores >= threshold
    tp = np.sum(predicted & (truth == 1))
    fp = np.sum(predicted & (truth == 0))
    fn = np.sum(~predicted & (truth == 1))
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else 0.0


def frame_metrics(targets: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> dict:
    result: dict[str, float] = {}
    for column, label in enumerate(LABELS):
        truth, score = targets[:, column], scores[:, column]
        both = len(np.unique(truth)) == 2
        result[f"{label}_f1"] = f1_at(truth, score, thresholds[column])
        result[f"{label}_acc"] = float(np.mean((score >= thresholds[column]) == (truth == 1)))
        result[f"{label}_auc"] = float(roc_auc_score(truth, score)) if both else np.nan
        result[f"{label}_ap"] = float(average_precision_score(truth, score)) if both else np.nan
    for metric in ("f1", "auc", "ap", "acc"):
        result[f"macro_{metric}"] = float(np.nanmean([result[f"{l}_{metric}"] for l in LABELS]))
    return result


def read_t0(spec: dict, base: Path, presence_threshold: float | None = None) -> dict | None:
    if "t0" not in spec:
        return None
    errors, presence_truth, presence_score = [], [], []
    with (base / spec["t0"]).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["target_frame"]:
                errors.append(abs(int(row["predicted_frame"]) - int(row["target_frame"])))
    if "presence" in spec:
        with (base / spec["presence"]).open(newline="") as handle:
            for row in csv.DictReader(handle):
                presence_truth.append(1 if row["target_frame"] else 0)
                presence_score.append(float(row["present_score"]))
    errors_array = np.array(errors)
    record = {
        "visible_videos": len(errors),
        "mae": float(errors_array.mean()),
        "exact": float(np.mean(errors_array == 0)),
        "within_1": float(np.mean(errors_array <= 1)),
        "max_error": int(errors_array.max()),
    }
    if presence_score:
        truth, score = np.array(presence_truth), np.array(presence_score)
        threshold = (
            presence_threshold
            if presence_threshold is not None
            else select_thresholds(truth[:, None], score[:, None])[0]
        )
        record.update(
            presence_auc=float(roc_auc_score(truth, score)),
            presence_threshold=float(threshold),
            presence_specificity=float(np.mean(score[truth == 0] < threshold)),
            presence_recall=float(np.mean(score[truth == 1] >= threshold)),
            videos=len(truth),
        )
    return record


def roi_without_top_video(loaded: dict, keys) -> dict:
    """ROI scores without the video holding the most ROI-absent frames."""
    roi = LABELS.index("roi")
    cases = np.array([case for case, _ in keys])
    targets = next(iter(loaded.values()))[0]
    counts = {case: int(targets[cases == case, roi].sum()) for case in np.unique(cases)}
    top = max(counts, key=counts.get)
    keep = cases != top
    record = {"removed_frames": len(keys) - int(keep.sum()), "removed_positive": counts[top], "models": {}}
    for model, (model_targets, scores, thresholds) in loaded.items():
        truth, score = model_targets[keep, roi], scores[keep, roi]
        record["models"][model] = {
            "auc": float(roc_auc_score(truth, score)),
            "ap": float(average_precision_score(truth, score)),
            "f1": f1_at(truth, score, thresholds[roi]),
            "positive_frames": int(truth.sum()),
        }
    return record


def bootstrap(split: dict, keys, b: int) -> dict:
    """Video-cluster bootstrap with thresholds fixed at their split values."""
    cases = sorted({case for case, _ in keys})
    rows_of = {case: np.array([i for i, (c, _) in enumerate(keys) if c == case]) for case in cases}
    rng = np.random.default_rng(SEED)
    draws = {model: [] for model in split}
    for _ in range(b):
        sample = rng.choice(len(cases), size=len(cases), replace=True)
        index = np.concatenate([rows_of[cases[i]] for i in sample])
        for model, (targets, scores, thresholds) in split.items():
            draws[model].append(frame_metrics(targets[index], scores[index], thresholds))
    return draws


def summarize_draws(values: list[float]) -> list[float]:
    array = np.array(values, dtype=float)
    return [float(np.nanpercentile(array, 2.5)), float(np.nanpercentile(array, 97.5))]


def paired_p(differences: np.ndarray) -> float:
    differences = differences[~np.isnan(differences)]
    tail = min(np.mean(differences <= 0), np.mean(differences >= 0))
    return float(min(1.0, 2 * tail))


def write_shipped_thresholds(manifest: dict, output: dict, path: Path) -> None:
    """Save the final model's fold-median test thresholds for webapp/export_models.py --thresholds."""
    folds = manifest.get("thresholds_from", {}).get("test")
    test = output["splits"].get("test", {}).get("models", {}).get("final")
    if not isinstance(folds, list) or test is None:
        return

    def record(model: dict) -> dict:
        return {
            "thresholds": dict(zip(LABELS, model["thresholds"])),
            "t0_presence_threshold": (model["t0"] or {}).get("presence_threshold"),
        }

    path.write_text(json.dumps({
        "description": "Median over the cross-validation folds of the F1-maximizing threshold "
        "on each fold's validation videos (report/scripts/compare_models.py)",
        **record(test),
        "folds": {fold: record(output["splits"][fold]["models"]["final"]) for fold in folds},
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    base = (args.manifest.parent / manifest["base"]).resolve()
    output: dict = {"bootstrap_draws": args.bootstrap, "seed": SEED, "splits": {}}

    fold_values: dict[str, dict[str, list[float]]] = {m: {} for m in MODELS}
    for split_name, models in manifest["splits"].items():
        loaded, reference_keys = {}, None
        split_record: dict = {"models": {}}
        for model in MODELS:
            if model not in models:
                continue
            keys, targets, scores = load_frames(models[model], base)
            if reference_keys is None:
                reference_keys, reference_targets = keys, targets
            elif keys != reference_keys or not np.array_equal(targets, reference_targets):
                raise ValueError(f"{split_name}/{model}: frames or targets differ")
            source = manifest.get("thresholds_from", {}).get(split_name)
            presence_threshold = None
            if source:  # e.g. test: the median of the thresholds fitted on each CV fold
                sources = [source] if isinstance(source, str) else source
                fitted = [output["splits"][name]["models"][model] for name in sources]
                thresholds = np.median([record["thresholds"] for record in fitted], axis=0)
                presence = [(record["t0"] or {}).get("presence_threshold") for record in fitted]
                if all(value is not None for value in presence):
                    presence_threshold = float(np.median(presence))
            else:
                thresholds = select_thresholds(targets, scores)
            loaded[model] = (targets, scores, thresholds)
            metrics = frame_metrics(targets, scores, thresholds)
            split_record["models"][model] = {
                "metrics": metrics,
                "thresholds": thresholds.tolist(),
                "thresholds_from": source or split_name,
                "t0": read_t0(models[model], base, presence_threshold),
            }
            if split_name.startswith("fold"):
                t0 = split_record["models"][model]["t0"] or {}
                extra = {f"t0_{k}": t0[k] for k in ("mae", "exact", "max_error") if k in t0}
                if "presence_auc" in t0:
                    extra["presence_auc"] = t0["presence_auc"]
                for key, value in {**metrics, **extra}.items():
                    fold_values[model].setdefault(key, []).append(value)
        cases = sorted({case for case, _ in reference_keys})
        split_record["videos"] = len(cases)
        split_record["frames"] = len(reference_keys)
        split_record["positive_frames"] = dict(zip(LABELS, reference_targets.sum(0).tolist()))
        split_record["roi_without_top_video"] = roi_without_top_video(loaded, reference_keys)

        if split_name in manifest.get("bootstrap", ["holdout"]) and args.bootstrap:
            draws = bootstrap(loaded, reference_keys, args.bootstrap)
            for model, model_draws in draws.items():
                split_record["models"][model]["ci95"] = {
                    key: summarize_draws([d[key] for d in model_draws]) for key in model_draws[0]
                }
            tests = []
            for first, second in COMPARISONS:
                if first in draws and second in draws:
                    for metric in MACROS:
                        diff = np.array([s[metric] - f[metric] for f, s in zip(draws[first], draws[second])])
                        observed = (
                            split_record["models"][second]["metrics"][metric]
                            - split_record["models"][first]["metrics"][metric]
                        )
                        tests.append({
                            "from": first, "to": second, "metric": metric,
                            "difference": observed, "ci95": summarize_draws(diff.tolist()),
                            "p_bootstrap": paired_p(diff),
                        })
            split_record["paired_bootstrap"] = tests
        output["splits"][split_name] = split_record

    cv: dict = {"models": {}, "paired_t": []}
    for model, values in fold_values.items():
        if values:
            cv["models"][model] = {
                key: {
                    "mean": float(np.mean(v)),
                    "sd": float(np.std(v, ddof=1)),
                    # 95% CI of the mean over folds (t distribution, df = folds - 1).
                    "ci95_half_width": float(
                        stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))
                    ),
                    "folds": v,
                }
                for key, v in values.items()
            }
    for first, second in COMPARISONS:
        if first in cv["models"] and second in cv["models"]:
            for metric in (*MACROS, "t0_mae"):
                if metric not in cv["models"][first] or metric not in cv["models"][second]:
                    continue
                a = np.array(cv["models"][first][metric]["folds"])
                b = np.array(cv["models"][second][metric]["folds"])
                test = stats.ttest_rel(b, a)
                cv["paired_t"].append({
                    "from": first, "to": second, "metric": metric,
                    "mean_difference": float(np.mean(b - a)),
                    "t": float(test.statistic), "df": len(a) - 1, "p": float(test.pvalue),
                })
    output["cv"] = cv
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(output, indent=2))
    write_shipped_thresholds(manifest, output, args.output / "cv_thresholds.json")
    print(json.dumps({s: {m: {k: round(v, 4) for k, v in r["metrics"].items() if k.startswith("macro")}
                          for m, r in rec["models"].items()} for s, rec in output["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()
