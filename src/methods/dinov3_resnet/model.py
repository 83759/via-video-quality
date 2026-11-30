"""Frozen DINOv3 features with a temporal CNN, plus a finetuned frame ResNet.

The temporal branch predicts blurry, reflections, blood, and occlusion from
cached DINOv3 ViT-S/16 features. The frame branch is an ImageNet ResNet-18
whose weights train; it scores ROI and t0 for each frame independently.
"""

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from methods.video_tcn.model import TemporalBlock


DINOV3_MODEL = "vit_small_patch16_dinov3.lvd1689m"
DINOV3_FEATURE_SIZE = 384
ROI_COLUMN = 0  # Columns of the frame network's output.
T0_COLUMN = 1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3Encoder(nn.Module):
    """Frozen DINOv3 ViT-Small encoder returning the CLS token."""

    feature_size = DINOV3_FEATURE_SIZE

    def __init__(self):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            DINOV3_MODEL,
            pretrained=True,
            num_classes=0,
            global_pool="token",
        )
        self.requires_grad_(False)
        self.eval()

        data_config = timm.data.resolve_model_data_config(self.backbone)
        self.preprocess = timm.data.create_transform(**data_config, is_training=False)
        # Identifies cached features; it changes with the preprocessing.
        self.cache_key = f"dinov3_vits16:token:{sorted(data_config.items())}"

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.backbone(images)


class TemporalQualityCNN(nn.Module):
    def __init__(
        self,
        *,
        feature_size: int,
        width: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        dropout: float,
        num_labels: int,
    ):
        super().__init__()
        self.project = nn.Conv1d(feature_size, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                TemporalBlock(width, dilation, dropout, kernel_size=kernel_size)
                for dilation in dilations
            ]
        )
        self.head = nn.Conv1d(width, num_labels, kernel_size=1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Mask after every block: padded positions must never send information back.
        temporal_mask = mask.unsqueeze(1)
        hidden = self.project(features.transpose(1, 2)) * temporal_mask
        for block in self.blocks:
            hidden = block(hidden, temporal_mask)
        return self.head(hidden).transpose(1, 2)


class FrameImages(nn.Module):
    """Resize whole frames into uint8 tensors that can be cached.

    The full frame is kept, without cropping its borders. The identity forward
    lets the shared feature cache store these resized frames.
    """

    cache_key = "resnet18-frames:uint8:resize224x224"

    def __init__(self):
        super().__init__()
        self.preprocess = transforms.Compose(
            [transforms.Resize((224, 224)), transforms.PILToTensor()]
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images


class FrameROIT0Net(nn.Module):
    """ResNet-18 producing an ROI logit and a t0 logit for every uint8 frame."""

    def __init__(self, *, pretrained: bool):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        # Batches hold frames of only a few videos, so their statistics would
        # differ from those used at inference. Normalization stays pretrained.
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pixels = (images.float() / 255 - self.mean) / self.std
        return self.backbone(pixels)
