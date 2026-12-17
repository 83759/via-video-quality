"""Temporal augmentation shared by the event experiments."""

import torch


def shift_event(video: dict, *, shift_max: int) -> dict:
    """Prepend steady frames to a visible event and shift every aligned label."""
    t0 = int(video["t0"])
    if t0 < 0 or shift_max <= 0:
        return video
    shift = int(torch.randint(0, shift_max + 1, (1,)).item())
    if not shift:
        return video

    features = video["features"]
    target = video["target"]
    if len(features) > 1:
        steps = features[1:] - features[:-1]
        step_std = steps.std(dim=0, unbiased=False) * 0.25
    else:
        step_std = features.new_zeros(features.shape[1])
    noise = torch.randn(shift, features.shape[1], dtype=features.dtype) * step_std
    prefix = features[:1].expand(shift, -1) + noise
    shifted = {
        **video,
        "features": torch.cat([prefix, features]),
        "target": torch.cat([target[:1].expand(shift, -1), target]),
        "t0": t0 + shift,
    }
    if "roi_visible_mask" in video:
        mask = video["roi_visible_mask"]
        shifted["roi_visible_mask"] = torch.cat([mask[:1].expand(shift), mask])
    return shifted
