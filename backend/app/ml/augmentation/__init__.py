"""SignBridge AI Data Augmentation Package."""

from backend.app.ml.augmentation.config import SpatialAugmentationConfig
from backend.app.ml.augmentation.dataset_wrapper import AugmentedLandmarkDataset
from backend.app.ml.augmentation.spatial import (
    LEFT_HAND_SLICE,
    RIGHT_HAND_SLICE,
    POSE_SLICE,
    INDICATORS_SLICE,
    IDX_M_LEFT,
    IDX_M_RIGHT,
    IDX_M_POSE,
    IDX_M_NORM,
    SpatialJitterAugmenter,
)

from backend.app.ml.augmentation.temporal import (
    TemporalAugmentationConfig,
    TemporalSpeedScaleAugmenter,
    compute_resample_indices,
)

__all__ = [
    "SpatialAugmentationConfig",
    "SpatialJitterAugmenter",
    "TemporalAugmentationConfig",
    "TemporalSpeedScaleAugmenter",
    "compute_resample_indices",
    "AugmentedLandmarkDataset",
    "LEFT_HAND_SLICE",
    "RIGHT_HAND_SLICE",
    "POSE_SLICE",
    "INDICATORS_SLICE",
    "IDX_M_LEFT",
    "IDX_M_RIGHT",
    "IDX_M_POSE",
    "IDX_M_NORM",
]
