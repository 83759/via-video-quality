"""CNN with a separate convolutional branch for each output."""

from .method import BranchedCNNMethod
from .model import BranchedCNN

__all__ = ["BranchedCNNMethod", "BranchedCNN"]
