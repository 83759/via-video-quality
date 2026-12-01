"""Frozen image encoder and temporal convolutions with two prediction heads."""

from typing import NamedTuple

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class VideoLogits(NamedTuple):
    quality: torch.Tensor
    t0: torch.Tensor


class ResNet18Encoder(nn.Module):
    feature_size = 512

    def __init__(self, weights: ResNet18_Weights):
        super().__init__()
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity()
        self.requires_grad_(False)
        self.eval()
        self.preprocess = weights.transforms()
        self.cache_key = f"resnet18:{weights.name}:{self.preprocess}"

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.backbone(images)


class TemporalBlock(nn.Module):
    def __init__(
        self, width: int, dilation: int, dropout: float, kernel_size: int = 3
    ):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Temporal kernel size must be a positive odd number")
        self.layers = nn.Sequential(
            nn.Conv1d(
                width,
                width,
                kernel_size=kernel_size,
                # Centered padding keeps one output per input frame.
                padding=dilation * (kernel_size - 1) // 2,
                dilation=dilation,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (features + self.layers(features)) * mask


class TemporalCNN(nn.Module):
    def __init__(
        self,
        *,
        feature_size: int,
        width: int,
        dilations: tuple[int, ...],
        dropout: float,
        num_labels: int,
    ):
        super().__init__()
        self.project = nn.Conv1d(feature_size, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TemporalBlock(width, dilation, dropout) for dilation in dilations]
        )
        self.quality_head = nn.Conv1d(width, num_labels, kernel_size=1)
        self.t0_head = nn.Conv1d(width, 1, kernel_size=1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> VideoLogits:
        # Mask after every block: padded positions must never send information back.
        temporal_mask = mask.unsqueeze(1)
        hidden = self.project(features.transpose(1, 2)) * temporal_mask
        for block in self.blocks:
            hidden = block(hidden, temporal_mask)

        quality = self.quality_head(hidden).transpose(1, 2)
        t0 = self.t0_head(hidden).squeeze(1).masked_fill(~mask, float("-inf"))
        return VideoLogits(quality, t0)
