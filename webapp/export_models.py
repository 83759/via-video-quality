"""Export a fitted dinov2_final run to ONNX models for the phone web app.

The app runs the final model's fixed sources (FINAL_LABEL_SOURCES in
experiments/dinov2_final/sources.py): each label comes from its source with
that source's validation-tuned threshold (or those given with --thresholds), t0 from the t0 location model, and
whether t0 is in the recording from t0_event. Writes to webapp/models/:

- dinov2.onnx: the frozen pretrained DINOv2 ViT-S/14, the 224 x 224 centre
  square of a frame to its class token.
- roi.onnx, only when ROI comes from roi_branch: the finetuned ROI DINOv2, a
  letterboxed frame to its ROI score, averaged with the score of its mirror
  image as in ROIMethod.predict.
- one temporal model per needed source (quality_tcn, t0_loc, t0_event): the features of a whole video to label scores and t0
  probabilities, and for t0_event also the probability that t0 is present.

Image inputs are float32 RGB values from 0 to 255 in NCHW order; the models
normalize them. Weights are stored as float16 and cast back to float32 when a
model loads, which halves the download; computation stays float32. The
exported chain is compared with PyTorch on one short video before the script
finishes.

Usage, from the repository root:
    python webapp/export_models.py --run results/.../dinov2_final/TIMESTAMP
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import helper, numpy_helper
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import TARGET_NAMES  # noqa: E402
from experiments.dinov2_final.sources import (  # noqa: E402
    final_selection,
    require_no_segmentation,
)
from methods.dinov2_final import T0EventMethod  # noqa: E402
from methods.dinov2_roi import ROIMethod  # noqa: E402
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod  # noqa: E402
from methods.dinov2_tcn.model import (  # noqa: E402
    DINOV2_FEATURE_SIZE,
    DINOV2_IMAGE_SIZE,
    DINOV2_MEAN,
    DINOV2_STD,
)

FRAMES = 120
OPSET = 17
# Initializers with fewer values stay float32; casting them saves little.
MIN_FLOAT16_SIZE = 1024
MAX_DIFFERENCE = 1e-2
CHECK_FRAMES = 12
OUTPUT_DIR = Path(__file__).resolve().parent / "models"

# Checkpoint and input features of each temporal source; "dinov2" is the
# class token of the centre square.
TEMPORAL_SOURCES = {
    "quality_tcn": ("best_quality_tcn.pt", DINOv2TCNMethod, "dinov2"),
    "t0_loc": ("best_t0_loc.pt", DINOv2TCNMethod, "dinov2"),
    "t0_event": ("best_t0_event.pt", T0EventMethod, "dinov2"),
}
ROI_SOURCE = "roi_branch"
PRESENCE_SOURCE = "t0_event"


class ClassTokenExport(nn.Module):
    """DINOv2 class token of a frame, normalizing 0-255 values itself."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(DINOV2_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone((images / 255 - self.mean) / self.std)


class ROIExport(nn.Module):
    """ROI probability of each frame, averaged with its horizontal mirror image."""

    def __init__(self, method: ROIMethod):
        super().__init__()
        self.model = method.model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        scores = (
            self.model(images).sigmoid() + self.model(images.flip(-1)).sigmoid()
        ) / 2
        return scores[:, 0]


class TemporalExport(nn.Module):
    def __init__(self, model: nn.Module, *, presence: bool):
        super().__init__()
        self.model = model
        self.presence = presence

    def forward(self, features: torch.Tensor):
        mask = torch.ones(features.shape[:2], dtype=torch.bool)
        logits = self.model(features, mask)
        outputs = (logits.quality[0].sigmoid(), logits.t0[0].softmax(dim=0))
        if self.presence:
            outputs += (logits.t0_presence[0].sigmoid(),)
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="dinov2_final run directory with its checkpoints",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directory for the exported models (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        help="JSON with per-label 'thresholds' and 't0_presence_threshold' replacing the "
        "run's validation-tuned ones (e.g. the cross-validation fold medians)",
    )
    args = parser.parse_args()

    selection = final_selection(json.loads((args.run / "selection.json").read_text()))
    require_no_segmentation(selection.get("use_cervix", False))
    label_sources = selection["labels"]
    needed = set(label_sources.values()) | {selection["t0"], PRESENCE_SOURCE}
    unsupported = needed - set(TEMPORAL_SOURCES) - {ROI_SOURCE}
    if unsupported:
        raise ValueError(f"The app does not support the sources {sorted(unsupported)}")

    args.output.mkdir(parents=True, exist_ok=True)
    for stale in args.output.glob("*.onnx"):
        stale.unlink()
    torch.manual_seed(0)
    device = torch.device("cpu")

    temporal = {}
    for name in sorted(needed & set(TEMPORAL_SOURCES)):
        filename, method_class, _ = TEMPORAL_SOURCES[name]
        temporal[name] = method_class.from_checkpoint(
            args.run / filename, device=device
        )
    roi = None
    if ROI_SOURCE in needed:
        roi = ROIMethod(device=device)
        roi.load(args.run / "best_roi.pt")
    encoder = DINOv2Encoder()

    images = sample_images(1, DINOV2_IMAGE_SIZE)
    frames = {"images": {0: "frames"}}
    export_model(
        ClassTokenExport(encoder.backbone),
        (images,),
        path=args.output / "dinov2.onnx",
        input_names=["images"],
        output_names=["features"],
        dynamic_axes={**frames, "features": {0: "frames"}},
    )
    if roi is not None:
        export_model(
            ROIExport(roi),
            (images,),
            path=args.output / "roi.onnx",
            input_names=["images"],
            output_names=["roi_scores"],
            dynamic_axes={**frames, "roi_scores": {0: "frames"}},
        )
    for name, method in temporal.items():
        presence = name == PRESENCE_SOURCE
        output_names = ["label_scores", "t0_scores"] + (
            ["t0_present"] if presence else []
        )
        export_model(
            TemporalExport(method.model, presence=presence),
            (torch.randn(1, FRAMES, method.architecture["feature_size"]),),
            path=args.output / f"{name}.onnx",
            input_names=["features"],
            output_names=output_names,
            dynamic_axes={
                "features": {1: "frames"},
                "label_scores": {0: "frames"},
                "t0_scores": {0: "frames"},
            },
        )

    check_against_pytorch(args.output, encoder, roi, temporal)
    if args.thresholds is not None:
        override_thresholds(
            json.loads(args.thresholds.read_text()), label_sources, temporal, roi
        )

    model_names = sorted(path.stem for path in args.output.glob("*.onnx"))
    sources = {
        name: {
            "features": TEMPORAL_SOURCES[name][2],
            "target_names": list(method.target_names),
            "thresholds": np.asarray(method.threshold, dtype=float)
            .reshape(-1)
            .tolist(),
            "t0_prediction": method.t0_prediction,
        }
        for name, method in temporal.items()
    }
    if roi is not None:
        sources[ROI_SOURCE] = {
            "features": "roi",
            "target_names": ["roi"],
            "thresholds": np.asarray(roi.threshold, dtype=float).reshape(-1).tolist(),
        }
    settings = {
        "version": model_version(args.output, model_names),
        "source_run": str(args.run),
        "frames": FRAMES,
        "image_size": DINOV2_IMAGE_SIZE,
        "feature_size": DINOV2_FEATURE_SIZE,
        "target_names": list(TARGET_NAMES),
        "label_sources": label_sources,
        "t0_source": selection["t0"],
        "t0_presence_source": PRESENCE_SOURCE,
        "t0_presence_threshold": float(temporal[PRESENCE_SOURCE].t0_presence_threshold),
        "sources": sources,
        # Lets the app show one progress bar for all downloads.
        "model_bytes": {
            name: (args.output / f"{name}.onnx").stat().st_size for name in model_names
        },
    }
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Wrote models and settings to {args.output}")


def override_thresholds(chosen: dict, label_sources: dict, temporal: dict, roi) -> None:
    """Replace each label's decision threshold in the source the app reads it from."""
    for label, threshold in chosen["thresholds"].items():
        source = label_sources[label]
        if source == ROI_SOURCE:
            roi.threshold = float(threshold)
        else:
            method = temporal[source]
            values = np.asarray(method.threshold, dtype=float).reshape(-1)
            values = np.resize(values, len(method.target_names))
            values[list(method.target_names).index(label)] = threshold
            method.threshold = values.tolist()
    temporal[PRESENCE_SOURCE].t0_presence_threshold = float(
        chosen["t0_presence_threshold"]
    )


def model_version(model_dir: Path, model_names: list[str]) -> str:
    """Short hash of the exported models, so the app can tell when they change."""
    digest = hashlib.sha256()
    for name in model_names:
        digest.update((model_dir / f"{name}.onnx").read_bytes())
    return digest.hexdigest()[:12]


def sample_images(count: int, size: int) -> torch.Tensor:
    """Smooth random images, closer to camera frames than per-pixel noise."""
    coarse = torch.rand(count, 3, 14, 14) * 255
    return F.interpolate(
        coarse, size=(size, size), mode="bilinear", align_corners=False
    )


def normalized(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(DINOV2_STD).view(1, 3, 1, 1)
    return (images / 255 - mean) / std


def export_model(
    module: nn.Module,
    example: tuple,
    *,
    path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict,
) -> None:
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            example,
            str(path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=OPSET,
            dynamo=False,
        )
    store_weights_as_float16(path)
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


@torch.inference_mode()
def check_against_pytorch(
    model_dir: Path, encoder: DINOv2Encoder, roi, temporal: dict
) -> None:
    """Run one short video through the exported models and through PyTorch.

    Features are compared relative to their largest value; scores, which are
    probabilities, are compared directly.
    """
    sessions = {
        path.stem: onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        for path in model_dir.glob("*.onnx")
    }

    def run(name, **inputs):
        return sessions[name].run(
            None, {key: value.numpy() for key, value in inputs.items()}
        )

    squares = sample_images(CHECK_FRAMES, DINOV2_IMAGE_SIZE)
    letterboxed = sample_images(CHECK_FRAMES, DINOV2_IMAGE_SIZE).round()

    features = torch.from_numpy(run("dinov2", images=squares)[0])
    expected_features = encoder(normalized(squares))
    differences = {"dinov2 features (relative)": relative(features, expected_features)}
    for name, method in temporal.items():
        outputs = run(name, features=features.unsqueeze(0))
        expected = method.predict(expected_features)
        differences[f"{name} label_scores"] = np.abs(outputs[0] - expected.scores).max()
        differences[f"{name} t0_scores"] = np.abs(outputs[1] - expected.t0_scores).max()
        if name == PRESENCE_SOURCE:
            differences[f"{name} t0_present"] = abs(
                float(outputs[2]) - expected.t0_present_score
            )
    if roi is not None:
        scores = run("roi", images=letterboxed)[0]
        expected_roi = roi.predict(letterboxed).scores[:, 0]
        differences["roi_scores"] = np.abs(scores - expected_roi).max()

    for name, difference in differences.items():
        print(f"{name}: max difference from PyTorch {difference:.2e}")
        if difference > MAX_DIFFERENCE:
            raise ValueError(f"Exported {name} differ from PyTorch by {difference}")


def relative(values: torch.Tensor, expected: torch.Tensor) -> float:
    return float((values - expected).abs().max() / expected.abs().max())


def store_weights_as_float16(path: Path) -> None:
    """Store large float32 weights as float16 and cast them back when loading."""
    model = onnx.load(str(path))
    graph = model.graph
    casts = []
    kept = []
    for initializer in graph.initializer:
        values = numpy_helper.to_array(initializer)
        if values.dtype != np.float32 or values.size < MIN_FLOAT16_SIZE:
            kept.append(initializer)
            continue

        stored_name = f"{initializer.name}_float16"
        kept.append(numpy_helper.from_array(values.astype(np.float16), stored_name))
        casts.append(
            helper.make_node(
                "Cast",
                [stored_name],
                [initializer.name],
                to=onnx.TensorProto.FLOAT,
            )
        )

    graph.ClearField("initializer")
    graph.initializer.extend(kept)
    nodes = casts + list(graph.node)
    graph.ClearField("node")
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


if __name__ == "__main__":
    main()
