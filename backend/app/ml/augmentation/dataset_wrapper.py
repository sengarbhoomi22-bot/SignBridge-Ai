"""Dataset wrapper for training-only on-the-fly data augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

try:
    from torch.utils.data import Dataset
except ImportError:
    class Dataset:  # type: ignore
        def __len__(self) -> int:
            raise NotImplementedError
        def __getitem__(self, idx: int) -> Any:
            raise NotImplementedError

from backend.app.ml.augmentation.spatial import SpatialJitterAugmenter
from backend.app.ml.dataset import ISLLandmarkDataset


class AugmentedLandmarkDataset(Dataset):
    """Wraps an ISLLandmarkDataset to dynamically apply data augmentation on training samples.

    Guarantees:
    - Original dataset .npz archives and cached arrays are never modified.
    - Validation and test splits are strictly never augmented (identity passthrough).
    - Hard check ensures split containing 'test' refuses augmentation and raises RuntimeError.
    - Per-sample seed derivation ensures deterministic, reproducible augmentation across workers.
    - Supports set_epoch(epoch) for epoch-varying stochastic perturbations.
    """

    def __init__(
        self,
        base_dataset: ISLLandmarkDataset,
        augmenter: Optional[SpatialJitterAugmenter] = None,
        is_training: bool = True,
        base_seed: int = 42,
    ) -> None:
        self.base_dataset = base_dataset
        self.augmenter = augmenter if augmenter is not None else SpatialJitterAugmenter()
        self.is_training = is_training
        self.base_seed = base_seed
        self.epoch = 0

        # Belt-and-suspenders guard: Never allow augmentation on test split
        split_name = Path(self.base_dataset.split_dir).name.lower()
        if "test" in split_name:
            if self.is_training:
                raise RuntimeError(
                    f"CRITICAL SAFETY VIOLATION: AugmentedLandmarkDataset instantiated with is_training=True "
                    f"on test partition: {self.base_dataset.split_dir}"
                )

    def set_epoch(self, epoch: int) -> None:
        """Sets the current training epoch to vary stochastic perturbations across epochs."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.base_dataset)

    def get_labels(self) -> List[str]:
        return self.base_dataset.get_labels()

    @property
    def label_encoder(self) -> Any:
        return self.base_dataset.label_encoder

    @label_encoder.setter
    def label_encoder(self, encoder: Any) -> None:
        self.base_dataset.label_encoder = encoder

    @property
    def samples(self) -> List[Dict[str, Any]]:
        return self.base_dataset.samples

    @property
    def split_dir(self) -> Path:
        return self.base_dataset.split_dir

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Fetches sample from base dataset and applies augmentation if in training mode."""
        item = self.base_dataset[idx]

        # Validation, test, or disabled augmentation: return untouched copy
        if not self.is_training or not self.augmenter.config.enabled:
            return {
                "features": np.copy(item["features"]),
                "presence_mask": np.copy(item["presence_mask"]) if item.get("presence_mask") is not None else None,
                "label_id": item["label_id"],
                "label_str": item["label_str"],
                "clip_id": item["clip_id"],
                "metadata": item["metadata"],
            }

        # Deterministic per-sample seed derivation: reproducible across multiple worker processes
        sample_seed = (self.base_seed + idx * 7919 + self.epoch * 104729) % (2**31 - 1)

        features = item["features"]
        presence_mask = item.get("presence_mask")

        aug_features, aug_mask = self.augmenter(
            features=features,
            presence_mask=presence_mask,
            seed=sample_seed,
        )

        return {
            "features": aug_features,
            "presence_mask": aug_mask,
            "label_id": item["label_id"],
            "label_str": item["label_str"],
            "clip_id": item["clip_id"],
            "metadata": item["metadata"],
        }
