"""Frozen image encoder and temporal convolutions with two prediction heads."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

PADDING_MODES = ("zeros", "replicate")


def resolve_past_steps(kernel_size: int, past_steps: int | None = None) -> int:
    """Validate TCN kernel geometry and return the number of past taps."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    resolved = (kernel_size - 1) // 2 if past_steps is None else past_steps
    if not 0 <= resolved < kernel_size:
        raise ValueError("past_steps must satisfy 0 <= past_steps < kernel_size")
    return resolved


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
        self,
        width: int,
        dilation: int,
        dropout: float,
        kernel_size: int = 3,
        *,
        past_steps: int | None = None,
        padding_mode: str = "zeros",
    ):
        super().__init__()
        if padding_mode not in PADDING_MODES:
            raise ValueError(f"Unsupported padding_mode: {padding_mode!r}")
        past = resolve_past_steps(kernel_size, past_steps)
        future = kernel_size - 1 - past
        self.left_pad = past * dilation
        self.right_pad = future * dilation
        self.padding = (self.left_pad, self.right_pad)
        self.padding_mode = padding_mode
        self.layers = nn.Sequential(
            nn.Conv1d(
                width,
                width,
                kernel_size=kernel_size,
                dilation=dilation,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.padding_mode == "replicate":
            parts = []
            if self.left_pad > 0:
                parts.append(features[:, :, :1].expand(-1, -1, self.left_pad))
            parts.append(features)
            if self.right_pad > 0:
                parts.append(
                    features.new_zeros(
                        features.shape[0], features.shape[1], self.right_pad
                    )
                )
            padded = torch.cat(parts, dim=2)
        else:
            padded = F.pad(features, self.padding)
        return (features + self.layers(padded)) * mask


class TemporalCNN(nn.Module):
    def __init__(
        self,
        *,
        feature_size: int,
        width: int,
        dilations: tuple[int, ...],
        dropout: float,
        num_labels: int,
        kernel_size: int = 3,
        past_steps: int | None = None,
        padding_mode: str = "zeros",
        use_temporal_diff: bool = False,
    ):
        super().__init__()
        if padding_mode not in PADDING_MODES:
            raise ValueError(f"Unsupported padding_mode: {padding_mode!r}")
        past = resolve_past_steps(kernel_size, past_steps)
        self.use_temporal_diff = bool(use_temporal_diff)
        input_channels = feature_size * 2 if self.use_temporal_diff else feature_size
        self.project = nn.Conv1d(input_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                TemporalBlock(
                    width,
                    dilation,
                    dropout,
                    kernel_size=kernel_size,
                    past_steps=past,
                    padding_mode=padding_mode,
                )
                for dilation in dilations
            ]
        )
        self.quality_head = nn.Conv1d(width, num_labels, kernel_size=1)
        self.t0_head = nn.Conv1d(width, 1, kernel_size=1)

    def encode_sequence(
        self, features: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode padded sequences into masked temporal hidden features (B, C, T)."""
        # Mask after every block: padded positions must never send information back.
        temporal_mask = mask.unsqueeze(1)
        sequence = features.transpose(1, 2) * temporal_mask
        if self.use_temporal_diff:
            diff = torch.zeros_like(sequence)
            if sequence.shape[2] > 1:
                diff[:, :, 1:] = (
                    sequence[:, :, 1:] - sequence[:, :, :-1]
                ) * temporal_mask[:, :, :-1]
            sequence = torch.cat([sequence, diff], dim=1) * temporal_mask
        hidden = self.project(sequence) * temporal_mask
        for block in self.blocks:
            hidden = block(hidden, temporal_mask)
        return hidden

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> VideoLogits:
        hidden = self.encode_sequence(features, mask)
        quality = self.quality_head(hidden).transpose(1, 2)
        t0 = self.t0_head(hidden).squeeze(1).masked_fill(~mask, float("-inf"))
        return VideoLogits(quality, t0)
