"""DINOv2 image encoder and temporal CNN with two prediction heads.

The encoder wraps a DINOv2 ViT-Small backbone. Unlike the frozen ResNet-18
used in video_tcn, it is finetunable: the experiment supplies separate
learning rates for the backbone and the temporal head via parameter groups.

Feature size is 384 (ViT-S/14 CLS token dimension).
"""

from typing import NamedTuple

import torch
from torch import nn
from torchvision import transforms

# Re-use the temporal building blocks from video_tcn; they are architecture-
# agnostic and only depend on a fixed feature width.
from methods.video_tcn.model import TemporalBlock


DINOV2_MEAN = (0.485, 0.456, 0.406)
DINOV2_STD = (0.229, 0.224, 0.225)
DINOV2_IMAGE_SIZE = 224
DINOV2_FEATURE_SIZE = 384  # ViT-S/14 CLS token


class VideoLogits(NamedTuple):
    quality: torch.Tensor
    t0: torch.Tensor


class DINOv2Encoder(nn.Module):
    """DINOv2 ViT-Small encoder.  Finetunable by default.

    Call ``freeze()`` to lock the backbone weights for a first warm-up phase,
    and ``unfreeze()`` to re-enable gradient flow for full finetuning.
    """

    feature_size = DINOV2_FEATURE_SIZE

    def __init__(self):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            img_size=DINOV2_IMAGE_SIZE,
            dynamic_img_size=True,
        )
        self.requires_grad_(False)
        self.eval()
        self.preprocess = transforms.Compose(
            [
                transforms.Resize(
                    DINOV2_IMAGE_SIZE,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(DINOV2_IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
            ]
        )
        # cache_key identifies this encoder in the feature cache; it must
        # change whenever the preprocessing pipeline changes.
        self.cache_key = f"dinov2_vits14:224:{DINOV2_MEAN}:{DINOV2_STD}"

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.backbone(images)


class DINOv2TemporalCNN(nn.Module):
    """Temporal CNN that accepts DINOv2 features and produces two heads.

    Identical structure to video_tcn's TemporalCNN, but parameterised
    with the DINOv2 feature size so the two architectures remain independent.
    """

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
        temporal_mask = mask.unsqueeze(1)
        hidden = self.project(features.transpose(1, 2)) * temporal_mask
        for block in self.blocks:
            hidden = block(hidden, temporal_mask)

        quality = self.quality_head(hidden).transpose(1, 2)
        t0 = self.t0_head(hidden).squeeze(1).masked_fill(~mask, float("-inf"))
        return VideoLogits(quality, t0)
