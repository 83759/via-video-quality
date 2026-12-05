"""Image-space Data Augmentation for ROI and feature-space augmentation for TCNs."""

from functools import partial

import torch

from methods.dinov2_final.pipeline import pad_sequential_videos
from methods.video_tcn.data import pad_videos


ROI_AUGMENTATION_SPECS = {
    "standard": {
        "hflip_p": 0.5,
        "vflip_p": 0.5,
        "affine_degrees": 15,
        "affine_translate": (0.05, 0.05),
        "affine_scale": (0.9, 1.1),
        "affine_shear": 0,
        "color_jitter": (0.3, 0.3, 0.3, 0.03),
        "autocontrast_p": 0.0,
        "blur_p": 0.0,
        "erasing_p": 0.0,
    },
    "rich": {
        "hflip_p": 0.5,
        "vflip_p": 0.5,
        "affine_degrees": 20,
        "affine_translate": (0.08, 0.08),
        "affine_scale": (0.85, 1.15),
        "affine_shear": 5,
        "color_jitter": (0.35, 0.35, 0.3, 0.04),
        "autocontrast_p": 0.25,
        "blur_p": 0.0,
        "erasing_p": 0.0,
    },
}


class ChunkedBatchAugment:
    """Apply a torchvision v2 transform per frame (group_size=1) or sub-batch."""

    supports_batch = True

    def __init__(self, transform, *, group_size: int = 1):
        self.transform = transform
        self.group_size = max(1, int(group_size))

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim == 3:
            return self.transform(images)
        return torch.cat(
            [self.transform(chunk) for chunk in images.split(self.group_size)],
            dim=0,
        )


def build_roi_augmentation(preset: str = "rich", *, group_size: int = 1):
    """Build label-preserving whole-frame augmentations for ROI ViT training."""
    if preset not in ROI_AUGMENTATION_SPECS:
        raise ValueError(f"Unsupported ROI augmentation preset: {preset!r}")
    from torchvision.transforms import v2

    spec = ROI_AUGMENTATION_SPECS[preset]
    brightness, contrast, saturation, hue = spec["color_jitter"]
    transforms = [
        v2.RandomHorizontalFlip(p=spec["hflip_p"]),
        v2.RandomVerticalFlip(p=spec["vflip_p"]),
        v2.RandomAffine(
            degrees=spec["affine_degrees"],
            translate=spec["affine_translate"],
            scale=spec["affine_scale"],
            shear=spec["affine_shear"] or None,
        ),
        v2.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        ),
    ]
    if spec["autocontrast_p"] > 0:
        transforms.append(v2.RandomAutocontrast(p=spec["autocontrast_p"]))
    if spec["blur_p"] > 0:
        transforms.append(
            v2.RandomApply(
                [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
                p=spec["blur_p"],
            )
        )
    if spec["erasing_p"] > 0:
        transforms.append(
            v2.RandomErasing(
                p=spec["erasing_p"],
                scale=(0.02, 0.08),
                ratio=(0.3, 3.3),
                value=0,
            )
        )
    return ChunkedBatchAugment(v2.Compose(transforms), group_size=group_size)


def sequence_collate_fn(
    *,
    noise_std: float = 0.0,
    frame_dropout: float = 0.0,
    shift_max: int = 0,
    has_roi_masks: bool = False,
):
    """Return a batch collator applying feature/sequence augmentation for TCNs."""
    return partial(
        augment_sequence_batch,
        noise_std=noise_std,
        frame_dropout=frame_dropout,
        shift_max=shift_max,
        has_roi_masks=has_roi_masks,
    )


def augment_sequence_batch(
    videos: list[dict],
    *,
    noise_std: float = 0.0,
    frame_dropout: float = 0.0,
    shift_max: int = 0,
    has_roi_masks: bool = False,
) -> dict:
    """Apply label-preserving temporal prefix shifts, noise, and frame dropout."""
    augmented = [
        _augment_video(
            video,
            noise_std=noise_std,
            frame_dropout=frame_dropout,
            shift_max=shift_max,
        )
        for video in videos
    ]
    return (
        pad_sequential_videos(augmented)
        if has_roi_masks
        else pad_videos(augmented)
    )


def _augment_video(
    video: dict,
    *,
    noise_std: float,
    frame_dropout: float,
    shift_max: int,
) -> dict:
    features = video["features"].clone()
    target = video["target"].clone()
    t0 = int(video["t0"])
    roi_mask = (
        video["roi_visible_mask"].clone()
        if "roi_visible_mask" in video
        else None
    )

    if shift_max > 0 and t0 >= 0:
        shift = int(torch.randint(0, shift_max + 1, (1,)).item())
        if shift > 0:
            step_std = (
                (features[1:] - features[:-1]).std(dim=0, unbiased=False) * 0.25
                if len(features) > 1
                else features.new_zeros(features.shape[1])
            )
            prefix_noise = (
                torch.randn(shift, features.shape[1], dtype=features.dtype) * step_std
            )
            features = torch.cat(
                [features[:1].expand(shift, -1) + prefix_noise, features], dim=0
            )
            target = torch.cat([target[:1].expand(shift, -1), target], dim=0)
            if roi_mask is not None:
                roi_mask = torch.cat([roi_mask[:1].expand(shift), roi_mask], dim=0)
            t0 += shift

    if noise_std > 0:
        channel_std = (
            features.std(dim=0, unbiased=False).clamp(min=1e-4)
            if len(features) > 1
            else features.new_ones(features.shape[1])
        )
        features = features + torch.randn_like(features) * (noise_std * channel_std)

    if frame_dropout > 0 and len(features) > 1:
        drop = torch.rand(len(features)) < frame_dropout
        if 0 <= t0 < len(features):
            drop[t0] = False
        if not drop.all():
            features[drop] = 0.0

    updated = {**video, "features": features, "target": target, "t0": t0}
    if roi_mask is not None:
        updated["roi_visible_mask"] = roi_mask
    return updated
