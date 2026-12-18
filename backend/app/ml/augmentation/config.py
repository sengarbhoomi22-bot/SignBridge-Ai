"""Configuration for spatial landmark data augmentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union


@dataclass
class SpatialAugmentationConfig:
    """Hyperparameters and safety boundaries for spatial coordinate jitter.

    Attributes:
        enabled: Whether spatial jitter augmentation is active. Default False.
        sigma: Standard deviation of Gaussian coordinate jitter in normalized units.
               Default: 0.005. Maximum permitted for Experiment 4A: 0.01.
        clip_sigma: Multiplier for maximum noise perturbation clipping (e.g. 3.0 -> +/-3*sigma).
        seed: Random seed for reproducible noise generation.
    """
    enabled: bool = False
    sigma: float = 0.005
    clip_sigma: float = 3.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate safety constraints on configuration parameters."""
        if self.sigma < 0.0:
            raise ValueError(f"Jitter sigma cannot be negative. Got {self.sigma}")
        if self.clip_sigma <= 0.0:
            raise ValueError(f"clip_sigma must be positive. Got {self.clip_sigma}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SpatialAugmentationConfig:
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
    def load(cls, filepath: Union[str, Path]) -> SpatialAugmentationConfig:
        """Load configuration from JSON file."""
        target_path = Path(filepath)
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
