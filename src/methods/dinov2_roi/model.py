"""ROI-only DINOv2 ViT-S/14 classifier with a chosen number of trainable blocks."""

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as F

DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LetterboxFrames(nn.Module):
    """Fit whole frames into a square uint8 image for caching, padding with black.

    Frames come in portrait and landscape sizes; letterboxing keeps every
    border and the aspect ratio. The identity forward lets the shared feature
    cache store these images.
    """

    cache_key = f"frames:uint8:letterbox{IMAGE_SIZE}"

    @staticmethod
    def preprocess(image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB")
        scale = IMAGE_SIZE / max(image.size)
        width = max(1, round(image.width * scale))
        height = max(1, round(image.height * scale))
        resized = image.resize((width, height), Image.Resampling.BILINEAR)

        canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
        canvas.paste(resized, ((IMAGE_SIZE - width) // 2, (IMAGE_SIZE - height) // 2))
        return F.pil_to_tensor(canvas)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images


def dinov2_backbone(*, pretrained: bool = True) -> nn.Module:
    import timm

    return timm.create_model(
        DINOV2_MODEL,
        pretrained=pretrained,
        num_classes=0,
        img_size=IMAGE_SIZE,
    )


class ROIViT(nn.Module):
    """DINOv2 with only its last trainable_blocks blocks and the head training.

    The head reads the class token, the mean patch token, and extra_features
    precomputed values per frame.
    """

    def __init__(
        self, backbone: nn.Module, *, trainable_blocks: int, extra_features: int = 0
    ):
        super().__init__()
        if not 0 <= trainable_blocks <= len(backbone.blocks):
            raise ValueError("trainable_blocks exceeds the backbone depth")
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        if trainable_blocks:
            for block in self.backbone.blocks[-trainable_blocks:]:
                block.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)

        width = 2 * backbone.embed_dim + extra_features
        self.head = nn.Sequential(
            nn.Linear(width, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(
        self, images: torch.Tensor, extra: torch.Tensor | None = None
    ) -> torch.Tensor:
        pixels = (images.float() / 255 - self.mean) / self.std
        tokens = self.backbone.forward_features(pixels)
        class_token = tokens[:, 0]
        patch_mean = tokens[:, self.backbone.num_prefix_tokens :].mean(dim=1)
        parts = (
            [class_token, patch_mean]
            if extra is None
            else [class_token, patch_mean, extra]
        )
        return self.head(torch.cat(parts, dim=1))
