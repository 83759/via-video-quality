"""Run an experiment with the configured dataset."""

import argparse
from importlib import import_module
from pathlib import Path

from configuration import load_config

EXPERIMENTS = {
    "cnn": "experiments.cnn.experiment",
    "branched_cnn": "experiments.branched_cnn.experiment",
    "video_tcn": "experiments.video_tcn.experiment",
    "video_tcn_tune": "experiments.video_tcn_tune.experiment",
    "video_tcn_evaluate": "experiments.video_tcn.evaluate",
    "dinov2_tcn": "experiments.dinov2_tcn.experiment",
    "dinov2_tcn_tune": "experiments.dinov2_tcn_tune.experiment",
    "dinov2_t0_tune": "experiments.dinov2_t0_tune.experiment",
    "dinov2_tcn_evaluate": "experiments.dinov2_tcn.evaluate",
    "dinov3_resnet": "experiments.dinov3_resnet.experiment",
    "dinov3_resnet_evaluate": "experiments.dinov3_resnet.evaluate",
    "dinov2_tcn_roi": "experiments.dinov2_tcn_roi.experiment",
    "dinov2_tcn_roi_evaluate": "experiments.dinov2_tcn_roi.evaluate",
    "dinov2_best_per_label": "experiments.dinov2_best_per_label.experiment",
    "dinov2_best_per_label_evaluate": "experiments.dinov2_best_per_label.evaluate",
    "dinov2_final": "experiments.dinov2_final.experiment",
    "dinov2_final_evaluate": "experiments.dinov2_final.evaluate",
    "dinov2_final_cv": "experiments.dinov2_final.cv",
    "model_comparison": "experiments.model_comparison.experiment",
    "laplacian": "experiments.laplacian.experiment",
    "dummy": "experiments.dummy.experiment",
    "cnn_evaluate": "experiments.cnn.evaluate",
    "cnn_explain": "experiments.cnn.explain",
}


CHECKPOINT_EXPERIMENTS = {
    name for name in EXPERIMENTS if name.endswith("_evaluate")
} | {"cnn_explain", "dinov2_tcn_roi", "dinov2_final"}
SPLIT_EXPERIMENTS = ("dinov2_final_cv", "model_comparison")


def _experiment_options(args: argparse.Namespace) -> dict:
    options = {} if args.experiment == "dummy" else {"final_test": args.final_test}
    if args.checkpoint is not None:
        options["checkpoint_path"] = args.checkpoint

    if (args.split is not None) != (args.experiment in SPLIT_EXPERIMENTS):
        names = " and ".join(SPLIT_EXPERIMENTS)
        raise ValueError(f"--split is required by, and only used by, {names}")
    if args.split is not None:
        options["split"] = args.split

    if args.candidate:
        if args.experiment != "dinov2_final_cv":
            raise ValueError("--candidate is only used by dinov2_final_cv")
        options["candidate"] = args.candidate
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Dataset path configuration (default: config.json)",
    )
    parser.add_argument(
        "--experiment",
        "--method",
        dest="experiment",
        default="cnn",
        choices=EXPERIMENTS,
        help="Experiment to execute; --method is a compatibility alias",
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Explicitly evaluate the held-out test set after model selection",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Existing checkpoint for a checkpoint evaluation or explanation experiment",
    )
    parser.add_argument(
        "--split",
        help="Development split for dinov2_final_cv and model_comparison: holdout or fold1-fold5",
    )
    parser.add_argument(
        "--candidate",
        help="dinov2_final_cv: score only this candidate, as BRANCH:INDEX (e.g. roi_branch:2)",
    )
    args = parser.parse_args()

    try:
        name = args.experiment
        if (name.endswith("_evaluate") or name == "laplacian") and not args.final_test:
            raise ValueError(f"{name} requires --final-test")
        if name == "dummy" and args.final_test:
            raise ValueError("dummy is a development-only infrastructure smoke check")

        config = load_config(args.config)
        if args.checkpoint and name not in CHECKPOINT_EXPERIMENTS:
            raise ValueError("--checkpoint is only used by checkpoint experiments")
        experiment = import_module(EXPERIMENTS[name])
        experiment.run(config["dataset"], **_experiment_options(args))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
