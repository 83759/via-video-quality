"""Prepare video data and cache the frozen encoder's frame features."""

import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def extract_video_features(
    encoder,
    frames,
    *,
    cache_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoder_name = (
        "DINOv2" if "dinov2" in getattr(encoder, "cache_key", "") else "ResNet"
    )
    fingerprint = _feature_fingerprint(encoder, frames)
    cache_path = Path(cache_dir) / f"{fingerprint}.pt"
    if cache_path.is_file():
        print(f"Loading cached {encoder_name} features: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    encoder.to(device).eval()
    loader = DataLoader(
        frames,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        shuffle=False,
    )
    features = _encode_frames(encoder, loader, device=device, encoder_name=encoder_name)
    _save_feature_cache(features, cache_path)
    return features


def _encode_frames(
    encoder, loader: DataLoader, *, device: torch.device, encoder_name: str = "ResNet"
) -> dict[str, torch.Tensor]:
    grouped = defaultdict(list)

    with (
        torch.inference_mode(),
        tqdm(
            loader,
            desc=f"{encoder_name} features",
            file=sys.stdout,
            mininterval=0.5,
            ncols=100,
        ) as progress,
    ):
        for batch in progress:
            images = batch["image"].to(device)
            features = encoder(images).cpu()
            for case_id, feature in zip(batch["case_id"], features):
                grouped[case_id].append(feature)

    return {case_id: torch.stack(features) for case_id, features in grouped.items()}


def _save_feature_cache(features: dict, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Independent temporary files allow concurrent jobs to build the same cache.
    with tempfile.TemporaryDirectory(dir=cache_path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / cache_path.name
        torch.save(features, temporary_path)
        temporary_path.replace(cache_path)


def _feature_fingerprint(encoder, frames) -> str:
    sources = []
    for sample in frames.samples:
        stat = sample.image_path.stat()
        sources.append((str(sample.image_path), stat.st_size, stat.st_mtime_ns))

    description = {"encoder": encoder.cache_key, "sources": sources}
    serialized = json.dumps(description, sort_keys=True).encode()
    return hashlib.sha256(serialized).hexdigest()
