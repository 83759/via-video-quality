"""CNN construction shared by fitting, checkpoint evaluation and saliency."""

import torch

from methods.cnn import CNNMethod

IMAGE_SIZE = (224, 224)
DROPOUT = 0.5
PREDICTION_THRESHOLD = 0.5


def build_method(
    device=None,
    *,
    image_size=IMAGE_SIZE,
    dropout=DROPOUT,
    threshold=PREDICTION_THRESHOLD,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return CNNMethod(
        image_size=image_size,
        threshold=threshold,
        dropout=dropout,
        device=device,
    )
