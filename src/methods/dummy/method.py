"""Demonstrate model-specific preprocessing, batching, and a forward pass."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from data import CervixQualityDataset


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8


def preprocess(image: Image.Image) -> torch.Tensor:
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.array(image, dtype=np.float32, copy=True) / 255.0

    return torch.from_numpy(pixels).permute(2, 0, 1)


def run(dataset_config: dict) -> None:
    torch.manual_seed(42)

    dataset = CervixQualityDataset(
        root=dataset_config["root"],
        annotations_file=dataset_config.get(
            "annotations_file", "annotations_frames.csv"
        ),
        transform=preprocess,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, len(dataset.target_names)),
    )
    model.eval()

    batch = next(iter(loader))

    with torch.inference_mode():
        logits = model(batch["image"])
        loss = nn.BCEWithLogitsLoss()(logits, batch["target"])

    print(f"Annotated frames: {len(dataset)}")
    print(f"Target order: {', '.join(dataset.target_names)}")
    print(f"Image batch: {tuple(batch['image'].shape)}")
    print(f"Target batch: {tuple(batch['target'].shape)}")
    print(f"Model output: {tuple(logits.shape)}")
    print(f"Dummy batch loss, untrained model: {loss.item():.4f}")
