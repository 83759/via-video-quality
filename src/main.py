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
    "dinov2_tcn_evaluate": "experiments.dinov2_tcn.evaluate",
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
        "--checkpoint",
        type=Path,
        help="Existing checkpoint for a checkpoint evaluation or explanation experiment",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        if args.checkpoint and args.experiment not in (
            "cnn_evaluate",
            "cnn_explain",
            "video_tcn_evaluate",
            "dinov2_tcn_evaluate",
        ):
            raise ValueError("--checkpoint is only used by checkpoint experiments")
        experiment = import_module(EXPERIMENTS[args.experiment])
        options = {}
        if args.checkpoint is not None:
            options["checkpoint_path"] = args.checkpoint
        experiment.run(config["dataset"], **options)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
