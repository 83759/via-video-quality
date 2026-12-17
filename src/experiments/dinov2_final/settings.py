"""Candidate grids and shared training settings for the final model and its CV folds."""

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class QualityCandidate:
    width: int
    kernel_size: int
    lr: float
    dropout: float
    noise_std: float
    frame_dropout: float


@dataclass(frozen=True)
class ROICandidate:
    preset: str
    trainable_blocks: int


@dataclass(frozen=True)
class T0LocCandidate:
    width: int
    kernel_size: int
    past_steps: int
    lr: float
    dropout: float
    quality_weight: float
    t0_weight: float
    t0_l1_weight: float


@dataclass(frozen=True)
class T0Candidate(T0LocCandidate):
    t0_presence_weight: float
    shift_max: int


# Order defines the one-based candidate IDs in the CV reports.
QUALITY_BASELINE = QualityCandidate(
    width=64,
    kernel_size=3,
    lr=1e-3,
    dropout=0.3,
    noise_std=0.0,
    frame_dropout=0.0,
)
QUALITY_REGULARIZED = replace(QUALITY_BASELINE, lr=5e-4, dropout=0.5)
QUALITY_CANDIDATES = (
    QUALITY_BASELINE,
    replace(QUALITY_BASELINE, noise_std=0.02, frame_dropout=0.05),
    QUALITY_REGULARIZED,
    replace(QUALITY_REGULARIZED, noise_std=0.02, frame_dropout=0.05),
)

ROI_CANDIDATES = (
    ROICandidate("standard", trainable_blocks=4),
    ROICandidate("rich", trainable_blocks=4),
)

LOCATION_BASELINE = T0LocCandidate(
    width=64,
    kernel_size=5,
    past_steps=2,
    lr=1e-3,
    dropout=0.3,
    quality_weight=0.25,
    t0_weight=1.0,
    t0_l1_weight=0.5,
)
T0_LOC_CANDIDATES = (
    LOCATION_BASELINE,
    replace(LOCATION_BASELINE, quality_weight=0.0),
)

EVENT_BASELINE = T0Candidate(
    width=64,
    kernel_size=5,
    past_steps=2,
    lr=1e-3,
    dropout=0.3,
    quality_weight=0.25,
    t0_weight=1.0,
    t0_l1_weight=0.5,
    t0_presence_weight=0.5,
    shift_max=4,
)
T0_CANDIDATES = (
    EVENT_BASELINE,
    replace(EVENT_BASELINE, t0_presence_weight=0.3),
)

DILATIONS = (1, 2, 4, 8, 16, 32, 64)
TEMPORAL_WEIGHT_DECAY = 1e-4
VIDEO_BATCH_SIZE = 8
T0_BASELINE_WEIGHT = 0.3

ROI_BACKBONE_LR = 1e-5
ROI_HEAD_LR = 1e-3
ROI_WEIGHT_DECAY = 0.05
FRAME_BATCH_SIZE = 64

MAX_TEMPORAL_EPOCHS = 35
MAX_ROI_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 8
ROI_EARLY_STOPPING_PATIENCE = 6
CLASS_WEIGHT_POWER = 0.5
INITIAL_THRESHOLD = 0.5
CACHE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
TRAIN_RATIO = 0.8
SEED = 42
TIMING_COLD_VIDEOS = 5

FEATURE_CACHE = Path("results/features/dinov2")
IMAGE_CACHE = Path("results/features/letterbox_frames")
EXAMS_FILE = "annotations_exams.csv"
