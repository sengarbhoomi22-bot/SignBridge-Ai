"""Spatial coordinate jitter augmentation for 229D landmark feature sequences."""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

from backend.app.ml.augmentation.config import SpatialAugmentationConfig


# Exact feature boundaries for Candidate B (229-dimensional representation)
LEFT_HAND_SLICE = slice(0, 63)
RIGHT_HAND_SLICE = slice(63, 126)
POSE_SLICE = slice(126, 225)
INDICATORS_SLICE = slice(225, 229)

IDX_M_LEFT = 225
IDX_M_RIGHT = 226
IDX_M_POSE = 227
IDX_M_NORM = 228


class SpatialJitterAugmenter:
    """Applies controlled, landmark-safe Gaussian coordinate jitter to 229D feature vectors.

    Guarantees:
    - Zero data fabrication: If an articulator presence flag is 0.0, its coordinate slice
      remains strictly untouched.
    - Presence indicators (225:229) are never modified.
    - Normalization-invalid frames (m_norm == 0.0) are completely bypassed.
    - Original source arrays are never modified in-place.
    - Noise is bounded by [-clip_sigma * sigma, clip_sigma * sigma].
    - Output dimensions and sequence length are strictly preserved.
    """

    def __init__(self, config: Optional[SpatialAugmentationConfig] = None) -> None:
        self.config = config if config is not None else SpatialAugmentationConfig()

    def augment(
        self,
        features: np.ndarray,
        presence_mask: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Augments a 2D sequence of landmark features (T, 229).

        Args:
            features: NumPy array of shape (T, 229).
            presence_mask: Optional NumPy array of shape (T, 4).
            seed: Optional integer seed for deterministic perturbation.

        Returns:
            Tuple of (augmented_features, augmented_presence_mask).
        """
        if not self.config.enabled or self.config.sigma <= 0.0:
            # Identity passthrough (non-mutating copy)
            return np.copy(features), np.copy(presence_mask) if presence_mask is not None else None

        if features.ndim != 2 or features.shape[1] != 229:
            raise ValueError(
                f"Expected features shape (T, 229). Got {features.shape}"
            )

        rng = np.random.default_rng(seed if seed is not None else self.config.seed)
        out_features = np.copy(features)
        t_len = features.shape[0]
        sigma = self.config.sigma
        clip_bound = self.config.clip_sigma * sigma

        # Generate candidate noise blocks
        noise_left = np.clip(rng.normal(0.0, sigma, size=(t_len, 63)), -clip_bound, clip_bound).astype(np.float32)
        noise_right = np.clip(rng.normal(0.0, sigma, size=(t_len, 63)), -clip_bound, clip_bound).astype(np.float32)
        noise_pose = np.clip(rng.normal(0.0, sigma, size=(t_len, 99)), -clip_bound, clip_bound).astype(np.float32)

        for t in range(t_len):
            m_norm = features[t, IDX_M_NORM]
            # Safety rule: If normalization validity is 0, frame is completely unchanged
            if m_norm <= 0.0:
                continue

            # Safety rule: Left hand jitter applied ONLY if left hand is present
            m_left = features[t, IDX_M_LEFT]
            if m_left > 0.0:
                out_features[t, LEFT_HAND_SLICE] += noise_left[t]

            # Safety rule: Right hand jitter applied ONLY if right hand is present
            m_right = features[t, IDX_M_RIGHT]
            if m_right > 0.0:
                out_features[t, RIGHT_HAND_SLICE] += noise_right[t]

            # Safety rule: Pose jitter applied ONLY if pose is present
            m_pose = features[t, IDX_M_POSE]
            if m_pose > 0.0:
                out_features[t, POSE_SLICE] += noise_pose[t]

        # Integrity checks
        # Indicators must be bit-for-bit identical to source
        if not np.array_equal(out_features[:, INDICATORS_SLICE], features[:, INDICATORS_SLICE]):
            raise RuntimeError("Fatal: presence indicators were modified during augmentation!")

        if not np.isfinite(out_features).all():
            raise RuntimeError("Fatal: non-finite values generated during spatial augmentation!")

        out_mask = np.copy(presence_mask) if presence_mask is not None else None
        return out_features, out_mask

    def __call__(
        self,
        features: np.ndarray,
        presence_mask: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        return self.augment(features, presence_mask, seed=seed)
