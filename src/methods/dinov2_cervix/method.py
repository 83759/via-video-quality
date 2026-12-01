"""dinov2_tcn training and prediction over cervix-focused frame features."""

from methods.dinov2_cervix.model import FEATURE_SIZE, CervixTemporalCNN
from methods.dinov2_tcn import DINOv2TCNMethod


class DINOv2CervixMethod(DINOv2TCNMethod):
    model_class = CervixTemporalCNN
    feature_size = FEATURE_SIZE
