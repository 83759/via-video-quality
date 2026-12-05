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
    "laplacian": "experiments.laplacian.experiment",
    "dummy": "experiments.dummy.experiment",
    "cnn_evaluate": "experiments.cnn.evaluate",
    "cnn_explain": "experiments.cnn.explain",
}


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
    args = parser.parse_args()

    try:
        if args.experiment in (
            "cnn_evaluate",
            "video_tcn_evaluate",
            "dinov2_tcn_evaluate",
            "dinov3_resnet_evaluate",
            "dinov2_tcn_roi_evaluate",
            "dinov2_best_per_label_evaluate",
            "dinov2_final_evaluate",
            "laplacian",
        ):
            if not args.final_test:
                raise ValueError(f"{args.experiment} requires --final-test")
        if args.experiment == "dummy" and args.final_test:
            raise ValueError("dummy is a development-only infrastructure smoke check")
        config = load_config(args.config)
        if args.checkpoint and args.experiment not in (
            "cnn_evaluate",
            "cnn_explain",
            "video_tcn_evaluate",
            "dinov2_tcn_evaluate",
            "dinov3_resnet_evaluate",
            "dinov2_tcn_roi",
            "dinov2_tcn_roi_evaluate",
            "dinov2_best_per_label_evaluate",
            "dinov2_final",
            "dinov2_final_evaluate",
        ):
            raise ValueError("--checkpoint is only used by checkpoint experiments")
        experiment = import_module(EXPERIMENTS[args.experiment])
        options = {} if args.experiment == "dummy" else {"final_test": args.final_test}
        if args.checkpoint is not None:
            options["checkpoint_path"] = args.checkpoint
        experiment.run(config["dataset"], **options)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
