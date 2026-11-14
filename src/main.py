"""Run methods with the configured dataset."""

import argparse
import json
from pathlib import Path


def load_config(config_path: Path) -> dict:
    config_path = config_path.expanduser().resolve()

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    if not isinstance(config, dict) or not isinstance(config.get("dataset"), dict):
        raise ValueError("Config must contain a dataset object with a root path")

    root = config["dataset"].get("root")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("dataset.root must be a non-empty path string")

    dataset_root = Path(root).expanduser()

    if not dataset_root.is_absolute():
        dataset_root = config_path.parent / dataset_root

    dataset_root = dataset_root.resolve()

    if not dataset_root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset_root}")

    config["dataset"]["root"] = dataset_root
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Run configuration file (default: config.json)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="cnn",
        choices=["dummy", "cnn", "laplacian"],
        help="Method to execute (default: cnn)",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        selected_method = config.get("method", args.method)

        if selected_method == "dummy":
            from methods.dummy.method import run
        elif selected_method == "cnn":
            from methods.cnn.method import run
        elif selected_method == "laplacian":
            from methods.laplacian.method import run
        else:
            raise ValueError(f"Unknown method: {selected_method}")

        run(config["dataset"])
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
