"""DINOv2 image encoder and temporal CNN with two prediction heads.

The encoder wraps a frozen pretrained DINOv2 ViT-Small backbone. The current
experiments cache its features and train only the temporal head.

Feature size is 384 (ViT-S/14 CLS token dimension).
"""

import torch
from torch import nn
from torchvision import transforms

from methods.video_tcn.model import TemporalCNN
from methods.video_tcn.model import VideoLogits as VideoLogits

DINOV2_MEAN = (0.485, 0.456, 0.406)
DINOV2_STD = (0.229, 0.224, 0.225)
DINOV2_IMAGE_SIZE = 224
DINOV2_FEATURE_SIZE = 384  # ViT-S/14 CLS token


class DINOv2Encoder(nn.Module):
    """Frozen DINOv2 ViT-Small encoder for inference and feature caching."""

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


class DINOv2TemporalCNN(TemporalCNN):
    """Temporal CNN for DINOv2 feature sequences."""
