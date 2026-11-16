"""Run an experiment with the configured dataset."""

import argparse
from importlib import import_module
from pathlib import Path

from configuration import load_config


EXPERIMENTS = {
    "cnn": "experiments.cnn.experiment",
    "branched_cnn": "experiments.branched_cnn",
    "laplacian": "experiments.laplacian",
    "dummy": "experiments.dummy",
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
        help="Existing checkpoint for cnn_evaluate or cnn_explain",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        if args.checkpoint and args.experiment not in ("cnn_evaluate", "cnn_explain"):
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
