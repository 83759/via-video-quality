"""Run the exported dinov2_final models on a video or a set of frames.

Uses the ONNX models and settings of a model release, the same ones the phone
app runs, downloaded by scripts/download_models.sh into models/TAG/,
and reproduces the app's predictions without PyTorch: every frame gets a
score and a decision for each label, and the recording gets a t0 frame and
whether t0 is in it at all.

The input is one of:
- a video file, sampled at one frame per second like the app's photos;
- a folder or ZIP of frames, such as a dataset case or a ZIP saved by the
  app. Files named frame_*.jpg are used when present, in name order.

    pip install onnxruntime numpy Pillow opencv-python-headless
    python src/predict_video.py exam.mp4 --output results.csv

Only video files need OpenCV.
"""

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

# Where scripts/download_models.sh puts its default release.
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "via-video-quality-v2"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
ROI_SOURCE = "roi_branch"
BATCH_SIZE = 16


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "input", type=Path, help="video file, folder of frames, or ZIP of frames"
    )
    parser.add_argument(
        "--output", type=Path, help="write per-frame results to this CSV"
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=MODEL_DIR,
        help="folder with the ONNX models and settings.json (default: %(default)s)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="use at most this many frames (default: the app's recording length; 0 for all)",
    )
    args = parser.parse_args()

    settings = load_settings(args.models)
    max_frames = settings["frames"] if args.max_frames is None else args.max_frames
    frames = read_frames(args.input, max_frames or None)
    if not frames:
        sys.exit(f"No frames found in {args.input}")
    print(f"Read {len(frames)} frames from {args.input}", file=sys.stderr)

    result = predict(settings, args.models, frames)
    print_summary(result)
    if args.output:
        write_csv(args.output, result)
        print(f"Per-frame results written to {args.output}", file=sys.stderr)


def load_settings(model_dir: Path) -> dict:
    path = model_dir / "settings.json"
    if not path.is_file():
        sys.exit(f"{path} not found; run scripts/download_models.sh")
    settings = json.loads(path.read_text())
    if "segmentation_size" in settings:
        sys.exit(f"{path} is from an old export that used the cervix segmentation")
    missing = [
        name
        for name in settings["model_bytes"]
        if not (model_dir / f"{name}.onnx").is_file()
    ]
    if missing:
        sys.exit(
            f"Missing models in {model_dir}: {', '.join(missing)}; run scripts/download_models.sh"
        )
    return settings


def read_frames(path: Path, max_frames: int | None) -> list[Image.Image]:
    """Decode each frame before closing its file, including images inside ZIPs."""
    if not path.exists():
        sys.exit(f"{path} not found")
    if path.is_dir():
        files = image_names(str(item.relative_to(path)) for item in path.rglob("*"))
        return [_read_rgb(path / name) for name in files[:max_frames]]
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            files = image_names(archive.namelist())
            return [
                _read_rgb(io.BytesIO(archive.read(name))) for name in files[:max_frames]
            ]
    return video_frames(path, max_frames)


def _read_rgb(source: Path | io.BytesIO) -> Image.Image:
    with Image.open(source) as image:
        return image.convert("RGB")


def image_names(names) -> list[str]:
    images = sorted(
        name for name in names if Path(name).suffix.lower() in IMAGE_SUFFIXES
    )
    numbered = [name for name in images if Path(name).name.startswith("frame_")]
    return numbered or images


def video_frames(path: Path, max_frames: int | None) -> list[Image.Image]:
    """One frame per second: the first frame at or after each whole second."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            sys.exit(f"Could not open {path} as a video")
        frames = []
        while max_frames is None or len(frames) < max_frames:
            if not capture.grab():
                break
            if capture.get(cv2.CAP_PROP_POS_MSEC) < 1000 * len(frames):
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return frames


def cropped_pixels(image: Image.Image, size: int) -> np.ndarray:
    """Frame encoder input, as torchvision Resize(size, BICUBIC) then CenterCrop(size)."""
    width, height = image.size
    if width <= height:
        resized = (size, int(size * height / width))
    else:
        resized = (int(size * width / height), size)
    image = image.resize(resized, Image.Resampling.BICUBIC)
    left = round((resized[0] - size) / 2.0)
    top = round((resized[1] - size) / 2.0)
    return planar(image.crop((left, top, left + size, top + size)))


def letterboxed_pixels(image: Image.Image, size: int) -> np.ndarray:
    """ROI input, as LetterboxFrames.preprocess: fit the whole frame, pad with black."""
    scale = size / max(image.size)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    canvas = Image.new("RGB", (size, size))
    canvas.paste(
        image.resize((width, height), Image.Resampling.BILINEAR),
        ((size - width) // 2, (size - height) // 2),
    )
    return planar(canvas)


def planar(image: Image.Image) -> np.ndarray:
    # The models normalize 0-255 RGB values themselves.
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1)


def predict(settings: dict, model_dir: Path, frames: list[Image.Image]) -> dict:
    import onnxruntime as ort

    sessions = {
        name: ort.InferenceSession(
            str(model_dir / f"{name}.onnx"), providers=["CPUExecutionProvider"]
        )
        for name in settings["model_bytes"]
    }
    size = settings["image_size"]
    features = run_images(
        sessions["dinov2"], [cropped_pixels(frame, size) for frame in frames]
    )
    roi_scores = None
    if "roi" in sessions:
        roi_scores = run_images(
            sessions["roi"], [letterboxed_pixels(frame, size) for frame in frames]
        )

    outputs = {}
    for name in settings["sources"]:
        if name == ROI_SOURCE:
            continue
        session = sessions[name]
        values = session.run(None, {"features": features[np.newaxis]})
        output_names = [output.name for output in session.get_outputs()]
        outputs[name] = dict(zip(output_names, values))

    return assemble_predictions(settings, outputs, roi_scores, len(frames))


def assemble_predictions(settings, outputs, roi_scores, frame_count: int) -> dict:
    """Read each label and threshold from the same branch in the release manifest."""
    names = settings["target_names"]
    scores = np.zeros((frame_count, len(names)), dtype=np.float32)
    thresholds = np.zeros(len(names), dtype=np.float32)
    for label, name in enumerate(names):
        source_name = settings["label_sources"][name]
        source = settings["sources"][source_name]
        column = source["target_names"].index(name)
        thresholds[label] = source["thresholds"][column]
        if source_name == ROI_SOURCE:
            scores[:, label] = roi_scores.reshape(-1)
        else:
            scores[:, label] = outputs[source_name]["label_scores"][:, column]

    location = settings["t0_source"]
    presence = settings["t0_presence_source"]
    t0_scores = outputs[location]["t0_scores"].reshape(-1)
    t0_present_score = float(outputs[presence]["t0_present"].reshape(-1)[0])
    t0_index = t0_position(t0_scores, settings["sources"][location]["t0_prediction"])
    return {
        "target_names": names,
        "scores": scores,
        "flags": scores >= thresholds,
        "t0_scores": t0_scores,
        "t0_frame": t0_index + 1,
        "t0_present_score": t0_present_score,
        "t0_present": t0_present_score >= settings["t0_presence_threshold"],
    }


def run_images(session, images: list[np.ndarray]) -> np.ndarray:
    batches = [
        session.run(None, {"images": np.stack(images[start : start + BATCH_SIZE])})[0]
        for start in range(0, len(images), BATCH_SIZE)
    ]
    return np.concatenate(batches)


def t0_position(t0_scores: np.ndarray, mode: str) -> int:
    """select_t0_positions: the most likely frame, or the rounded expected frame."""
    if mode == "expected":
        expected = float(np.sum(t0_scores * np.arange(len(t0_scores))))
        return min(max(round(expected), 0), len(t0_scores) - 1)
    return int(np.argmax(t0_scores))


def print_summary(result: dict) -> None:
    frames = len(result["scores"])
    if result["t0_present"]:
        print(
            f"t0 (acetic acid applied): frame {result['t0_frame']} "
            f"(in recording, probability {result['t0_present_score']:.2f})"
        )
    else:
        print(
            f"t0 (acetic acid applied): not in the recording "
            f"(probability {result['t0_present_score']:.2f})"
        )
    for label, name in enumerate(result["target_names"]):
        flagged = np.flatnonzero(result["flags"][:, label]) + 1
        listed = ", ".join(map(str, flagged[:20])) + (
            ", ..." if len(flagged) > 20 else ""
        )
        print(
            f"{name:12} {len(flagged):4d}/{frames} frames"
            + (f": {listed}" if listed else "")
        )


def write_csv(path: Path, result: dict) -> None:
    """The same columns as the app's results.csv."""
    names = result["target_names"]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["frame"]
            + [column for name in names for column in (f"{name}_score", name)]
            + ["t0_probability", "t0", "t0_recorded_probability", "t0_recorded"]
        )
        for frame, (scores, flags) in enumerate(zip(result["scores"], result["flags"])):
            writer.writerow(
                [frame + 1]
                + [
                    value
                    for score, flag in zip(scores, flags)
                    for value in (f"{score:.6f}", int(flag))
                ]
                + [
                    f"{result['t0_scores'][frame]:.6f}",
                    int(frame + 1 == result["t0_frame"]),
                    f"{result['t0_present_score']:.6f}",
                    int(result["t0_present"]),
                ]
            )


if __name__ == "__main__":
    main()
