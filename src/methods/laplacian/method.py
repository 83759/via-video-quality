"""Predict only blurriness using a fixed Laplacian variance threshold."""

import numpy as np
from PIL import Image

from data import CervixQualityDataset


IMAGE_SIZE = (224, 224)
# Starting value; calibrate on representative images at IMAGE_SIZE.
BLUR_THRESHOLD = 100.0
PROGRESS_INTERVAL = 100


def laplacian_variance(image: Image.Image) -> float:
    """Measure sharpness at a fixed resolution using grayscale values in [0, 255]."""
    grayscale = image.convert("L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(grayscale, dtype=np.float64)

    # Use only interior pixels so artificial image borders do not affect the score.
    laplacian = (
        pixels[:-2, 1:-1]
        + pixels[2:, 1:-1]
        + pixels[1:-1, :-2]
        + pixels[1:-1, 2:]
        - 4 * pixels[1:-1, 1:-1]
    )
    return float(laplacian.var())


def predict(image: Image.Image) -> dict:
    """Return the blurry annotation, with 1 indicating a score below the threshold."""
    return {"blurry": int(laplacian_variance(image) < BLUR_THRESHOLD)}


def run(dataset_config: dict) -> list[dict]:
    """Predict blurry for every annotated frame and report its accuracy."""
    print("Loading annotated frames...", flush=True)
    dataset = CervixQualityDataset(
        root=dataset_config["root"],
        annotations_file=dataset_config.get(
            "annotations_file", "annotations_frames.csv"
        ),
    )
    blurry_index = dataset.target_names.index("blurry")
    predictions = []
    correct = 0
    blurry_count = 0
    total_frames = len(dataset)

    print(f"Processed 0/{total_frames} frames (0.0%)", flush=True)

    for processed, sample in enumerate(dataset, start=1):
        prediction = predict(sample["image"])
        correct += prediction["blurry"] == int(sample["target"][blurry_index])
        blurry_count += prediction["blurry"]
        predictions.append(
            {
                "case_id": sample["case_id"],
                "frame_index": sample["frame_index"],
                **prediction,
            }
        )

        if processed % PROGRESS_INTERVAL == 0 or processed == total_frames:
            print(
                f"Processed {processed}/{total_frames} frames "
                f"({processed / total_frames:.1%})",
                flush=True,
            )

    print(f"Annotated frames: {total_frames}")
    print("Predicted annotation: blurry")
    print(f"Laplacian variance threshold: {BLUR_THRESHOLD:g}")
    print(f"Predicted blurry frames: {blurry_count}/{total_frames}")
    print(f"Blurry accuracy: {correct / total_frames:.2%}")
    return predictions
