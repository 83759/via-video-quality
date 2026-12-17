"""Train and predict frame quality and event position using DINOv2 features."""

from methods.dinov2_tcn.model import DINOV2_FEATURE_SIZE, DINOv2TemporalCNN
from methods.video_tcn.method import VideoTCNMethod


class DINOv2TCNMethod(VideoTCNMethod):
    model_class = DINOv2TemporalCNN
    feature_size = DINOV2_FEATURE_SIZE
    encoder_name = "dinov2_vits14"
