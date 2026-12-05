"""Export a fitted dinov2_tcn_roi run to ONNX models for the phone web app.

Writes three models and their settings to webapp/models/:

- encoder.onnx: frozen DINOv2 ViT-S/14, one square-cropped frame to its class token.
- roi.onnx: finetuned ROI DINOv2, one letterboxed frame to its ROI score,
  averaged with the score of its mirror image as in ROIMethod.predict.
- temporal.onnx: temporal CNN, the features of a whole video to label scores
  and t0 probabilities.

Image inputs are float32 RGB values from 0 to 255 in NCHW order; the models
normalize them. Weights are stored as float16 and cast back to float32 when a
model loads, which halves the download; computation stays float32.
The exported chain is compared with PyTorch on one short video before the
script finishes.

Usage, from the repository root:
    python webapp/export_models.py --run results/.../dinov2_tcn_roi/TIMESTAMP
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from methods.dinov2_roi.model import ROIViT, dinov2_backbone  # noqa: E402
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod  # noqa: E402
from methods.dinov2_tcn.model import DINOV2_MEAN, DINOV2_STD  # noqa: E402


FRAMES = 120
IMAGE_SIZE = 224
OPSET = 17
# Initializers with fewer values stay float32; casting them saves little.
MIN_FLOAT16_SIZE = 1024
MAX_DIFFERENCE = 1e-2
CHECK_FRAMES = 24
OUTPUT_DIR = Path(__file__).resolve().parent / "models"


class EncoderExport(nn.Module):
    def __init__(self, encoder: DINOv2Encoder):
        super().__init__()
        self.backbone = encoder.backbone
        self.register_buffer("mean", torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(DINOV2_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pixels = (images / 255 - self.mean) / self.std
        return self.backbone(pixels)


class ROIExport(nn.Module):
    """ROI probability of each frame, averaged with its horizontal mirror image."""

    def __init__(self, model: ROIViT):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        both = torch.cat([images, images.flip(-1)])
        pixels = (both / 255 - self.model.mean) / self.model.std
        tokens = self.model.backbone.forward_features(pixels)
        class_token = tokens[:, 0]
        patch_mean = tokens[:, self.model.backbone.num_prefix_tokens :].mean(dim=1)
        scores = self.model.head(torch.cat([class_token, patch_mean], dim=1)).sigmoid()
        original, mirrored = scores[:, 0].chunk(2)
        return (original + mirrored) / 2


class TemporalExport(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor):
        mask = torch.ones(features.shape[:2], dtype=torch.bool)
        logits = self.model(features, mask)
        return logits.quality[0].sigmoid(), logits.t0[0].softmax(dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="dinov2_tcn_roi run directory with best_roi.pt and best_dinov2_tcn.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directory for the exported models (default: {OUTPUT_DIR})",
    )
    args = parser.parse_args()

    roi_checkpoint = args.run / "best_roi.pt"
    temporal_checkpoint = args.run / "best_dinov2_tcn.pt"
    for path in (roi_checkpoint, temporal_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    temporal = DINOv2TCNMethod.from_checkpoint(
        temporal_checkpoint,
        device=torch.device("cpu"),
    )
    roi_model, roi_threshold = load_roi(roi_checkpoint)
    encoder = DINOv2Encoder()

    example = sample_images(1)
    export_model(
        EncoderExport(encoder),
        example,
        path=args.output / "encoder.onnx",
        input_names=["images"],
        output_names=["features"],
        dynamic_axes={"images": {0: "frames"}, "features": {0: "frames"}},
    )
    export_model(
        ROIExport(roi_model),
        example,
        path=args.output / "roi.onnx",
        input_names=["images"],
        output_names=["roi_scores"],
        dynamic_axes={"images": {0: "frames"}, "roi_scores": {0: "frames"}},
    )
    export_model(
        TemporalExport(temporal.model),
        torch.randn(1, FRAMES, temporal.feature_size),
        path=args.output / "temporal.onnx",
        input_names=["features"],
        output_names=["label_scores", "t0_scores"],
        dynamic_axes={
            "features": {1: "frames"},
            "label_scores": {0: "frames"},
            "t0_scores": {0: "frames"},
        },
    )
    check_against_pytorch(args.output, encoder, roi_model, temporal)

    settings = {
        "version": model_version(args.output),
        "source_run": str(args.run),
        "frames": FRAMES,
        "image_size": IMAGE_SIZE,
        "feature_size": temporal.feature_size,
        "target_names": list(temporal.target_names),
        "thresholds": temporal.threshold,
        "roi_threshold": roi_threshold,
        # Lets the app show one progress bar for all downloads.
        "model_bytes": {
            name: (args.output / f"{name}.onnx").stat().st_size
            for name in ("encoder", "roi", "temporal")
        },
    }
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Wrote models and settings to {args.output}")


def model_version(model_dir: Path) -> str:
    """Short hash of the exported models, so the app can tell when they change."""
    digest = hashlib.sha256()
    for name in ("encoder", "roi", "temporal"):
        digest.update((model_dir / f"{name}.onnx").read_bytes())
    return digest.hexdigest()[:12]


def load_roi(path: Path) -> tuple[ROIViT, float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"].get("extra_features", 0):
        raise ValueError("The ROI export supports branches without extra inputs only")
    model = ROIViT(dinov2_backbone(pretrained=False), trainable_blocks=0)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, float(np.asarray(checkpoint["threshold"]).reshape(-1)[0])


def sample_images(count: int) -> torch.Tensor:
    """Smooth random images, closer to camera frames than per-pixel noise."""
    coarse = torch.rand(count, 3, 14, 14) * 255
    return nn.functional.interpolate(
        coarse,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )


def normalized(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(DINOV2_STD).view(1, 3, 1, 1)
    return (images / 255 - mean) / std


@torch.inference_mode()
def roi_reference(model: ROIViT, images: torch.Tensor) -> torch.Tensor:
    """The averaging in ROIMethod.predict, written against the unwrapped model."""
    extra = torch.zeros(len(images), 0)
    scores = (model(images, extra).sigmoid() + model(images.flip(-1), extra).sigmoid()) / 2
    return scores[:, 0]


def export_model(
    module: nn.Module,
    example: torch.Tensor,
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
            (example,),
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
    model_dir: Path,
    encoder: DINOv2Encoder,
    roi_model: ROIViT,
    temporal: DINOv2TCNMethod,
) -> None:
    """Run one short video through the exported chain and through PyTorch.

    Features are compared relative to their largest value; scores, which are
    probabilities, are compared directly.
    """
    images = sample_images(CHECK_FRAMES)
    sessions = {
        name: onnxruntime.InferenceSession(
            str(model_dir / f"{name}.onnx"),
            providers=["CPUExecutionProvider"],
        )
        for name in ("encoder", "roi", "temporal")
    }

    features = sessions["encoder"].run(None, {"images": images.numpy()})[0]
    roi_scores = sessions["roi"].run(None, {"images": images.numpy()})[0]
    label_scores, t0_scores = sessions["temporal"].run(
        None,
        {"features": features[np.newaxis]},
    )

    expected_features = encoder(normalized(images))
    expected = temporal.predict(expected_features)
    expected_roi = roi_reference(roi_model, images).numpy()

    scale = float(expected_features.abs().max())
    differences = {
        "features (relative)": np.abs(features - expected_features.numpy()).max() / scale,
        "label_scores": np.abs(label_scores - expected.scores).max(),
        "t0_scores": np.abs(t0_scores - expected.t0_scores).max(),
        "roi_scores": np.abs(roi_scores - expected_roi).max(),
    }
    for name, difference in differences.items():
        print(f"{name}: max difference from PyTorch {difference:.2e}")
        if difference > MAX_DIFFERENCE:
            raise ValueError(f"Exported {name} differ from PyTorch by {difference}")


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
