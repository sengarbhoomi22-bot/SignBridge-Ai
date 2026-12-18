"""Comprehensive Safety and Correctness Tests for Temporal Speed Scaling Augmentation.

Covers:
- Identity at speed factor 1.0
- Faster speed (> 1.0) produces shorter sequence
- Slower speed (< 1.0) produces longer sequence
- First frame and final frame preservation
- Strictly non-decreasing chronological order (no reversal, no shuffling)
- Output shape (T', 229) and exact alignment with presence_mask (T', 4)
- Exact preservation of all four indicators and missing left/right/pose/norm-invalid frames
- Zero landmark interpolation (every output frame equals an exact input frame)
- No NaN or Inf values introduced
- Original source tensors remain unmodified
- Short sequences respect min_frames constraint
- Invalid speed factors, reversed ranges, NaN/Inf, booleans, and invalid min_frames rejected
- Deterministic per-sample/per-epoch seeding and variation across epochs
- Disabled mode preserves original input
- Validation samples remain unaugmented
- Test split directory cannot be enabled for augmentation (including nested paths)
- Variable-length batches remain compatible with SequenceBatchCollator
- Independent selection of spatial vs temporal augmentation
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from backend.app.ml.augmentation import (
    AugmentedLandmarkDataset,
    IDX_M_LEFT,
    IDX_M_NORM,
    IDX_M_POSE,
    IDX_M_RIGHT,
    INDICATORS_SLICE,
    LEFT_HAND_SLICE,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    SpatialAugmentationConfig,
    SpatialJitterAugmenter,
    TemporalAugmentationConfig,
    TemporalSpeedScaleAugmenter,
    compute_resample_indices,
)
from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.training.config import TrainingConfig


def _make_sequence(t_len: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic (T, 229) sequence where each frame is uniquely identifiable."""
    feat = np.zeros((t_len, 229), dtype=np.float32)
    mask = np.zeros((t_len, 4), dtype=np.float32)

    for t in range(t_len):
        # Simulate varied presence states (including missing hands, pose, and invalid norm)
        m_left = 0.0 if (t % 5 == 0) else 1.0
        m_right = 0.0 if (t % 7 == 0) else 1.0
        m_pose = 0.0 if (t % 11 == 0) else 1.0
        m_norm = 0.0 if (t % 13 == 0) else 1.0

        # Unique frame value encodes time index clearly (avoiding zero-is-missing fallacy)
        if m_left > 0.0:
            feat[t, LEFT_HAND_SLICE] = (t + 1) * 0.01
        if m_right > 0.0:
            feat[t, RIGHT_HAND_SLICE] = (t + 1) * -0.02
        if m_pose > 0.0:
            feat[t, POSE_SLICE] = (t + 1) * 0.03

        # Deliberately include a valid 0.0 coordinate on a present hand to guard assumptions
        if m_left > 0.0 and t == 1:
            feat[t, 0] = 0.0

        # Non-zero fallback coordinates on a norm-invalid frame must stay verbatim
        if m_norm == 0.0:
            feat[t, POSE_SLICE] = 0.42

        indicators = np.array([m_left, m_right, m_pose, m_norm], dtype=np.float32)
        feat[t, INDICATORS_SLICE] = indicators
        mask[t] = indicators

    return feat, mask


def _make_enabled_augmenter(
    min_speed: float = 0.90,
    max_speed: float = 1.10,
    min_frames: int = 10,
    seed: int = 42,
) -> TemporalSpeedScaleAugmenter:
    cfg = TemporalAugmentationConfig(
        enabled=True,
        min_speed_factor=min_speed,
        max_speed_factor=max_speed,
        min_frames=min_frames,
        seed=seed,
    )
    return TemporalSpeedScaleAugmenter(config=cfg)


def _match_source_frame_indices(src: np.ndarray, out: np.ndarray) -> list[int]:
    """Map each output frame to its exact bit-for-bit matching source frame index."""
    matched: list[int] = []
    for row in out:
        hits = [i for i in range(len(src)) if np.array_equal(row, src[i])]
        assert hits, "Output frame did not exactly match any source frame (interpolation detected!)"
        matched.append(hits[0])
    return matched


class _MockSplitDataset:
    def __init__(self, split_dir: str, num_samples: int = 5, seq_len: int = 50) -> None:
        self.split_dir = Path(split_dir)
        self.samples = [{"clip_id": f"clip_{i}"} for i in range(num_samples)]
        self.label_encoder = None
        self._items = []
        for i in range(num_samples):
            feat, mask = _make_sequence(t_len=seq_len + i * 3)
            self._items.append(
                {
                    "features": feat,
                    "presence_mask": mask,
                    "label_id": i,
                    "label_str": f"label_{i}",
                    "clip_id": f"clip_{i}",
                    "metadata": {"signer_id": "1"},
                }
            )

    def __len__(self) -> int:
        return len(self._items)

    def get_labels(self) -> list[str]:
        return [it["label_str"] for it in self._items]

    def __getitem__(self, idx: int) -> dict:
        return self._items[idx]


# 1. Identity at speed factor 1.0
def test_speed_factor_one_preserves_original_exactly() -> None:
    feat, mask = _make_sequence(60)
    aug = _make_enabled_augmenter()

    out_f, out_m = aug(feat, mask, speed_factor=1.0)
    assert out_f.shape == feat.shape
    assert np.array_equal(out_f, feat)
    assert np.array_equal(out_m, mask)
    assert out_f is not feat


# 2. Faster speed (> 1.0) produces shorter sequence
def test_faster_speed_produces_expected_shorter_sequence() -> None:
    feat, mask = _make_sequence(89)
    aug = _make_enabled_augmenter()

    out_f, out_m = aug(feat, mask, speed_factor=1.10)
    expected_len = int(round(89 / 1.10))  # 81
    assert out_f.shape == (expected_len, 229)
    assert out_m.shape == (expected_len, 4)
    assert out_f.shape[0] < feat.shape[0]


# 3. Slower speed (< 1.0) produces longer sequence
def test_slower_speed_produces_expected_longer_sequence() -> None:
    feat, mask = _make_sequence(89)
    aug = _make_enabled_augmenter()

    out_f, out_m = aug(feat, mask, speed_factor=0.90)
    expected_len = int(round(89 / 0.90))  # 99
    assert out_f.shape == (expected_len, 229)
    assert out_m.shape == (expected_len, 4)
    assert out_f.shape[0] > feat.shape[0]


# 4 & 5. First and final frames are preserved
@pytest.mark.parametrize("speed_factor", [0.90, 0.95, 1.00, 1.05, 1.10])
def test_first_and_final_frames_preserved(speed_factor: float) -> None:
    feat, mask = _make_sequence(73)
    aug = _make_enabled_augmenter()

    out_f, out_m = aug(feat, mask, speed_factor=speed_factor)
    assert np.array_equal(out_f[0], feat[0])
    assert np.array_equal(out_f[-1], feat[-1])
    assert np.array_equal(out_m[0], mask[0])
    assert np.array_equal(out_m[-1], mask[-1])


# 6, 7 & 8. Chronological order preserved (no reversal, no shuffling)
@pytest.mark.parametrize("speed_factor", [0.90, 0.93, 1.00, 1.07, 1.10])
def test_chronological_order_no_reversal_no_shuffling(speed_factor: float) -> None:
    idx = compute_resample_indices(num_frames=80, speed_factor=speed_factor, min_frames=10)
    assert idx[0] == 0
    assert idx[-1] == 79
    assert np.all(np.diff(idx) >= 0), "Indices are not monotonically non-decreasing!"
    assert np.all((idx >= 0) & (idx < 80))

    feat, mask = _make_sequence(80)
    aug = _make_enabled_augmenter()
    out_f, _ = aug(feat, mask, speed_factor=speed_factor)
    matched = _match_source_frame_indices(feat, out_f)
    assert matched == idx.tolist()
    assert all(matched[i] <= matched[i + 1] for i in range(len(matched) - 1))


# 9. Output shape remains (T', 229)
def test_output_shape_remains_229d() -> None:
    aug = _make_enabled_augmenter()
    for t_len in [10, 30, 50, 89, 160]:
        feat, mask = _make_sequence(t_len)
        for sf in [0.90, 1.00, 1.10]:
            out_f, out_m = aug(feat, mask, speed_factor=sf)
            assert out_f.ndim == 2 and out_f.shape[1] == 229
            assert out_m.ndim == 2 and out_m.shape == (out_f.shape[0], 4)


# 10. All four indicators preserved exactly & aligned
def test_all_four_indicators_preserved_and_aligned() -> None:
    feat, mask = _make_sequence(65)
    aug = _make_enabled_augmenter()

    for sf in [0.90, 1.05, 1.10]:
        out_f, out_m = aug(feat, mask, speed_factor=sf)
        assert np.array_equal(out_f[:, INDICATORS_SLICE], out_m)
        # Every indicator value must remain strictly binary (0.0 or 1.0)
        assert set(np.unique(out_f[:, INDICATORS_SLICE])).issubset({0.0, 1.0})


# 11, 12, 13, 14 & 15. Missing articulators, norm-invalid frames & zero interpolation
def test_missing_articulators_norm_invalid_and_no_interpolation() -> None:
    feat, mask = _make_sequence(65)
    aug = _make_enabled_augmenter()

    for sf in [0.90, 0.94, 1.06, 1.10]:
        out_f, _ = aug(feat, mask, speed_factor=sf)
        idx = compute_resample_indices(65, sf, min_frames=10)
        # Bit-for-bit frame copy proves zero interpolation and exact preservation
        assert np.array_equal(out_f, feat[idx])

        for t in range(out_f.shape[0]):
            if out_f[t, IDX_M_LEFT] == 0.0:
                assert np.all(out_f[t, LEFT_HAND_SLICE] == 0.0)
            if out_f[t, IDX_M_RIGHT] == 0.0:
                assert np.all(out_f[t, RIGHT_HAND_SLICE] == 0.0)
            if out_f[t, IDX_M_POSE] == 0.0 and out_f[t, IDX_M_NORM] > 0.0:
                assert np.all(out_f[t, POSE_SLICE] == 0.0)
            if out_f[t, IDX_M_NORM] == 0.0:
                assert np.array_equal(out_f[t], feat[idx[t]])


# 16. No NaN or Inf introduced
def test_no_nan_or_inf_introduced() -> None:
    feat, mask = _make_sequence(70)
    aug = _make_enabled_augmenter()
    for seed in range(25):
        out_f, out_m = aug(feat, mask, seed=seed)
        assert np.isfinite(out_f).all()
        assert np.isfinite(out_m).all()


# 17. Original source tensors remain unchanged
def test_original_source_tensors_unchanged() -> None:
    feat, mask = _make_sequence(55)
    feat_orig = np.copy(feat)
    mask_orig = np.copy(mask)
    aug = _make_enabled_augmenter()

    out_f, out_m = aug(feat, mask, speed_factor=0.90)
    out_f[0, 0] = 999.0
    out_m[0, 0] = 999.0

    assert np.array_equal(feat, feat_orig)
    assert np.array_equal(mask, mask_orig)


# 18. Short sequences respect minimum-length constraint
def test_short_sequences_respect_min_length() -> None:
    aug = _make_enabled_augmenter(min_frames=10)

    # T == 10 with faster speed 1.10 -> round(10/1.10)=9, must clamp to 10
    feat10, mask10 = _make_sequence(10)
    out_f10, out_m10 = aug(feat10, mask10, speed_factor=1.10)
    assert out_f10.shape == (10, 229)
    assert out_m10.shape == (10, 4)

    # T == 5 (< min_frames=10): passthrough without artificial inflation
    feat5, mask5 = _make_sequence(5)
    out_f5, out_m5 = aug(feat5, mask5, speed_factor=0.90)
    assert np.array_equal(out_f5, feat5)
    assert np.array_equal(out_m5, mask5)


# 19, 20 & 21. Invalid speed factors, ranges, NaN/Inf, booleans, and min_frames rejected
@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_speed_factor": 0.0, "max_speed_factor": 1.10},
        {"min_speed_factor": -0.90, "max_speed_factor": 1.10},
        {"min_speed_factor": 1.10, "max_speed_factor": 0.90},
        {"min_speed_factor": math.nan, "max_speed_factor": 1.10},
        {"min_speed_factor": 0.90, "max_speed_factor": math.inf},
        {"min_speed_factor": -math.inf, "max_speed_factor": 1.10},
        {"min_speed_factor": True, "max_speed_factor": 1.10},
        {"min_frames": 9},
        {"min_frames": 0},
        {"min_frames": -5},
        {"min_frames": True},
        {"min_frames": 10.5},
    ],
)
def test_invalid_temporal_config_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TemporalAugmentationConfig(**kwargs)


@pytest.mark.parametrize("bad_sf", [0.0, -1.0, math.nan, math.inf, -math.inf, True])
def test_invalid_explicit_speed_factor_rejected(bad_sf: object) -> None:
    feat, mask = _make_sequence(40)
    aug = _make_enabled_augmenter()
    with pytest.raises(ValueError):
        aug(feat, mask, speed_factor=bad_sf)  # type: ignore[arg-type]


# 22 & 23. Deterministic seeding and epoch variation
def test_deterministic_seeding_and_epoch_variation() -> None:
    mock_train = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train")
    wrapped = AugmentedLandmarkDataset(
        base_dataset=mock_train,  # type: ignore[arg-type]
        augmenter=SpatialJitterAugmenter(SpatialAugmentationConfig(enabled=False)),
        temporal_augmenter=_make_enabled_augmenter(),
        is_training=True,
        base_seed=42,
    )

    wrapped.set_epoch(1)
    a1 = wrapped[2]["features"]
    a2 = wrapped[2]["features"]
    assert np.array_equal(a1, a2)

    # Confirm independence from call order (calling idx 0 then idx 2 matches calling idx 2 directly)
    _ = wrapped[0]
    _ = wrapped[4]
    a3 = wrapped[2]["features"]
    assert np.array_equal(a1, a3)

    # Across epochs, sampled lengths/frames vary for at least one epoch pair
    shapes = set()
    for ep in range(1, 15):
        wrapped.set_epoch(ep)
        shapes.add(wrapped[2]["features"].shape[0])
    assert len(shapes) > 1, f"Expected varying sequence lengths across epochs, got {shapes}"


# 24. Disabled mode preserves original input
def test_disabled_mode_preserves_original_input() -> None:
    feat, mask = _make_sequence(55)
    aug = TemporalSpeedScaleAugmenter(TemporalAugmentationConfig(enabled=False))

    out_f, out_m = aug(feat, mask, speed_factor=0.90)
    assert np.array_equal(out_f, feat)
    assert np.array_equal(out_m, mask)

    default_cfg = TrainingConfig()
    assert default_cfg.temporal_augmentation_enabled is False
    assert default_cfg.augmentation_enabled is False


# 25. Validation samples remain unaugmented
def test_validation_samples_remain_unaugmented() -> None:
    mock_val = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/validation")
    wrapped_val = AugmentedLandmarkDataset(
        base_dataset=mock_val,  # type: ignore[arg-type]
        augmenter=SpatialJitterAugmenter(SpatialAugmentationConfig(enabled=False)),
        temporal_augmenter=_make_enabled_augmenter(),
        is_training=False,
        base_seed=42,
    )
    for i in range(len(mock_val)):
        raw = mock_val[i]
        out = wrapped_val[i]
        assert np.array_equal(raw["features"], out["features"])
        assert np.array_equal(raw["presence_mask"], out["presence_mask"])


# 26. Test split cannot be enabled for augmentation (including nested paths)
@pytest.mark.parametrize(
    "test_path",
    [
        "data/processed/isl_csltr_tensors_v2/test",
        "data/processed/isl_csltr_tensors_v2/test/subdir",
    ],
)
def test_test_split_guard_blocks_training_mode(test_path: str) -> None:
    mock_test = _MockSplitDataset(test_path)
    with pytest.raises(RuntimeError, match="CRITICAL SAFETY VIOLATION"):
        AugmentedLandmarkDataset(
            base_dataset=mock_test,  # type: ignore[arg-type]
            temporal_augmenter=_make_enabled_augmenter(),
            is_training=True,
        )

    wrapped_eval = AugmentedLandmarkDataset(
        base_dataset=mock_test,  # type: ignore[arg-type]
        temporal_augmenter=_make_enabled_augmenter(),
        is_training=False,
    )
    assert np.array_equal(mock_test[0]["features"], wrapped_eval[0]["features"])


# 27. Variable-length batches compatible with existing SequenceBatchCollator
def test_variable_length_collator_compatibility() -> None:
    mock_train = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=4, seq_len=145)
    wrapped = AugmentedLandmarkDataset(
        base_dataset=mock_train,  # type: ignore[arg-type]
        temporal_augmenter=_make_enabled_augmenter(min_speed=0.90, max_speed=1.10),
        is_training=True,
        base_seed=42,
    )
    wrapped.set_epoch(3)
    items = [wrapped[i] for i in range(4)]

    collator = SequenceBatchCollator(feature_dim=229)
    batch = collator(items)

    feats = batch["features"].numpy() if hasattr(batch["features"], "numpy") else batch["features"]
    lengths = batch["lengths"].numpy() if hasattr(batch["lengths"], "numpy") else batch["lengths"]
    pad_mask = batch["padding_mask"].numpy() if hasattr(batch["padding_mask"], "numpy") else batch["padding_mask"]

    max_len = max(it["features"].shape[0] for it in items)
    assert feats.shape == (4, max_len, 229)
    assert np.isfinite(feats).all()
    for i, l in enumerate(lengths):
        assert l == items[i]["features"].shape[0]
        assert np.all(pad_mask[i, :l] == 1.0)
        assert np.all(pad_mask[i, l:] == 0.0)
        assert np.all(feats[i, l:, :] == 0.0)


# Extra: Config serialization roundtrip & independence from spatial augmentation
def test_config_roundtrip_and_spatial_independence(tmp_path: Path) -> None:
    cfg = TemporalAugmentationConfig(
        enabled=True, min_speed_factor=0.90, max_speed_factor=1.10, min_frames=10, seed=42
    )
    p = tmp_path / "temporal_cfg.json"
    cfg.save(p)
    loaded = TemporalAugmentationConfig.load(p)
    assert loaded == cfg

    # Temporal-only wrapper leaves exact frame values intact (no spatial jitter leaked in)
    mock_train = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=2, seq_len=60)
    wrapped_t_only = AugmentedLandmarkDataset(
        base_dataset=mock_train,  # type: ignore[arg-type]
        augmenter=SpatialJitterAugmenter(SpatialAugmentationConfig(enabled=False, sigma=0.01)),
        temporal_augmenter=TemporalSpeedScaleAugmenter(cfg),
        is_training=True,
        base_seed=42,
    )
    wrapped_t_only.set_epoch(1)
    raw_feat = mock_train[0]["features"]
    out_feat = wrapped_t_only[0]["features"]
    _match_source_frame_indices(raw_feat, out_feat)
