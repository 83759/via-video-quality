"""Load the run configuration and validate the dataset location."""

import argparse
import json
from pathlib import Path


def load_dataset_root(config_path: Path) -> Path:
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

    return dataset_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Run configuration file (default: config.json)",
    )
    args = parser.parse_args()

    try:
        dataset_root = load_dataset_root(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Dataset directory: {dataset_root}")


if __name__ == "__main__":
    main()
