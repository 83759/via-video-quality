"""Train and predict with a CNN specialized for each quality label."""

from data import TARGET_NAMES
from methods.branched_cnn.model import BranchedCNN
from methods.torch_method import TorchMethod


class BranchedCNNMethod(TorchMethod):
    def __init__(self, *, image_size, threshold, dropout, device):
        super().__init__(
            BranchedCNN(target_names=TARGET_NAMES, dropout=dropout),
            target_names=TARGET_NAMES,
            image_size=image_size,
            threshold=threshold,
            device=device,
        )
