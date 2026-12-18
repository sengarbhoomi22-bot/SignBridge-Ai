"""Temporal speed scaling augmentation for 229D landmark feature sequences."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np


def _validate_positive_finite_float(value: Any, name: str) -> float:
    """Validate that value is a real (non-bool), finite, strictly positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite positive float. Got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (not NaN or Inf). Got {value!r}")
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive. Got {value!r}")
    return val


@dataclass
class TemporalAugmentationConfig:
    """Hyperparameters and safety boundaries for temporal speed scaling.

    Speed-factor convention:
        - speed_factor > 1.0: faster signing (fewer sampled frames, T_new < T).
        - speed_factor < 1.0: slower signing (more sampled frames, T_new > T).
        - speed_factor == 1.0: unchanged original sequence.

    Attributes:
        enabled: Whether temporal speed scaling augmentation is active. Default False.
        min_speed_factor: Minimum allowed speed multiplier (e.g., 0.90 = 10% slower).
        max_speed_factor: Maximum allowed speed multiplier (e.g., 1.10 = 10% faster).
        min_frames: Minimum sequence length enforced after resampling (default 10).
        seed: Optional default random seed for reproducible speed sampling.
    """

    enabled: bool = False
    min_speed_factor: float = 0.90
    max_speed_factor: float = 1.10
    min_frames: int = 10
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate safety constraints on configuration parameters."""
        self.min_speed_factor = _validate_positive_finite_float(
            self.min_speed_factor, "min_speed_factor"
        )
        self.max_speed_factor = _validate_positive_finite_float(
            self.max_speed_factor, "max_speed_factor"
        )
        if self.min_speed_factor > self.max_speed_factor:
            raise ValueError(
                f"min_speed_factor ({self.min_speed_factor}) cannot exceed "
                f"max_speed_factor ({self.max_speed_factor})."
            )
        if isinstance(self.min_frames, bool) or not isinstance(self.min_frames, (int, np.integer)):
            raise ValueError(f"min_frames must be an integer >= 10. Got {self.min_frames!r}")
        self.min_frames = int(self.min_frames)
        if self.min_frames < 10:
            raise ValueError(
                f"min_frames must be >= 10 to match project sequence requirements. Got {self.min_frames}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TemporalAugmentationConfig:
        """Instantiate configuration from dictionary."""
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def save(self, filepath: Union[str, Path]) -> None:
        """Save configuration to JSON file."""
        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> TemporalAugmentationConfig:
        """Load configuration from JSON file."""
        target_path = Path(filepath)
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def compute_resample_indices(
    num_frames: int,
    speed_factor: float,
    min_frames: int = 10,
) -> np.ndarray:
    """Compute monotonic nearest-neighbour frame indices for temporal speed scaling.

    Convention:
        target_len = max(min_frames, int(round(num_frames / speed_factor)))

    Guarantees:
        - Strictly non-decreasing chronological indices (no reversal, no shuffling).
        - First frame (index 0) and final frame (index num_frames - 1) are always preserved.
        - Indices stay within [0, num_frames - 1].
        - If num_frames < min_frames, returns identity indices unchanged.
    """
    if isinstance(num_frames, bool) or not isinstance(num_frames, (int, np.integer)) or num_frames <= 0:
        raise ValueError(f"num_frames must be a positive integer. Got {num_frames!r}")
    t_len = int(num_frames)
    sf = _validate_positive_finite_float(speed_factor, "speed_factor")
    if isinstance(min_frames, bool) or not isinstance(min_frames, (int, np.integer)) or int(min_frames) < 10:
        raise ValueError(f"min_frames must be an integer >= 10. Got {min_frames!r}")
    min_len = int(min_frames)

    # Safety passthrough: never inflate already-short sequences
    if t_len < min_len or sf == 1.0:
        return np.arange(t_len, dtype=np.int64)

    target_len = max(min_len, int(round(t_len / sf)))
    if target_len == t_len:
        return np.arange(t_len, dtype=np.int64)

    indices = np.rint(np.linspace(0, t_len - 1, target_len)).astype(np.int64)
    indices[0] = 0
    indices[-1] = t_len - 1
    return np.clip(indices, 0, t_len - 1)


class TemporalSpeedScaleAugmenter:
    """Applies conservative nearest-neighbour temporal speed scaling to (T, 229) sequences.

    Guarantees:
    - Whole-frame nearest-neighbour selection only (zero landmark interpolation).
    - Preserves original chronological order, first frame, and final frame.
    - Preserves exact 229D feature layout and all 4 presence/validity indicators per frame.
    - Never fabricates coordinates for missing or normalization-invalid frames.
    - Never modifies source arrays in-place.
    - Never introduces NaN or infinite values.
    """

    def __init__(self, config: Optional[TemporalAugmentationConfig] = None) -> None:
        self.config = config if config is not None else TemporalAugmentationConfig()

    def sample_speed_factor(self, seed: Optional[int] = None) -> float:
        """Deterministically sample a speed factor from [min_speed_factor, max_speed_factor]."""
        rng = np.random.default_rng(seed if seed is not None else self.config.seed)
        if self.config.min_speed_factor == self.config.max_speed_factor:
            return float(self.config.min_speed_factor)
        return float(rng.uniform(self.config.min_speed_factor, self.config.max_speed_factor))

    def augment(
        self,
        features: np.ndarray,
        presence_mask: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
        speed_factor: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Resamples a 2D sequence of landmark features (T, 229) in time.

        Args:
            features: NumPy array of shape (T, 229).
            presence_mask: Optional NumPy array of shape (T, 4).
            seed: Optional integer seed for deterministic speed sampling.
            speed_factor: Optional explicit speed factor (must be finite and > 0).

        Returns:
            Tuple of (resampled_features, resampled_presence_mask).
        """
        if speed_factor is not None:
            sf = _validate_positive_finite_float(speed_factor, "speed_factor")
        else:
            sf = None

        if features.ndim != 2 or features.shape[1] != 229:
            raise ValueError(f"Expected features shape (T, 229). Got {features.shape}")

        if presence_mask is not None and (
            presence_mask.ndim != 2 or presence_mask.shape[0] != features.shape[0]
        ):
            raise ValueError(
                f"Expected presence_mask length {features.shape[0]}, got shape {presence_mask.shape}"
            )

        if not self.config.enabled:
            return (
                np.copy(features),
                np.copy(presence_mask) if presence_mask is not None else None,
            )

        if not np.isfinite(features).all():
            raise RuntimeError("Fatal: input features contain non-finite values!")

        if sf is None:
            sf = self.sample_speed_factor(seed=seed)

        indices = compute_resample_indices(
            num_frames=features.shape[0],
            speed_factor=sf,
            min_frames=self.config.min_frames,
        )

        # Whole-frame copy — zero interpolation, zero indicator drift, source untouched
        out_features = np.copy(features[indices])
        out_mask = np.copy(presence_mask[indices]) if presence_mask is not None else None

        if not np.isfinite(out_features).all():
            raise RuntimeError("Fatal: non-finite values found after temporal resampling!")

        return out_features, out_mask

    def __call__(
        self,
        features: np.ndarray,
        presence_mask: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
        speed_factor: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        return self.augment(
            features=features,
            presence_mask=presence_mask,
            seed=seed,
            speed_factor=speed_factor,
        )
