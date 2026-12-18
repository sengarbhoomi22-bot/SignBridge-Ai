"""Comprehensive Safety and Correctness Tests for Landmark Data Augmentation.

Verifies all 20 requirements:
1. Missing left-hand coordinates remain unchanged.
2. Missing right-hand coordinates remain unchanged.
3. Missing pose coordinates remain unchanged.
4. Presence indicators remain unchanged.
5. Normalization-invalid frames remain unchanged.
6. Valid coordinates can receive perturbations.
7. Jitter stays within the configured clipping bound.
8. Output dimension remains 229.
9. Sequence length remains unchanged.
10. No NaN values are introduced.
11. No infinite values are introduced.
12. Original source tensors are not modified.
13. Same seed produces reproducible output.
14. Different seeds can produce different output.
15. Augmentation-disabled mode preserves the original input.
16. Validation samples are not augmented.
17. Test samples are not augmented.
18. Padding values remain unchanged.
19. Augmentation works with variable-length sequences.
20. Invalid sigma values are rejected.
"""

from __future__ import annotations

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
)
from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.dataset import ISLLandmarkDataset


def _create_synthetic_sequence(
    t_len: int = 25,
    m_left: float = 1.0,
    m_right: float = 1.0,
    m_pose: float = 1.0,
    m_norm: float = 1.0,
) -> np.ndarray:
    """Helper creating a valid synthetic (T, 229) feature array."""
    feat = np.zeros((t_len, 229), dtype=np.float32)
    # Fill coordinates with recognizable non-zero numbers
    feat[:, LEFT_HAND_SLICE] = 0.5 * m_left
    feat[:, RIGHT_HAND_SLICE] = 0.7 * m_right
    feat[:, POSE_SLICE] = 0.3 * m_pose

    # Set presence flags
    feat[:, IDX_M_LEFT] = m_left
    feat[:, IDX_M_RIGHT] = m_right
    feat[:, IDX_M_POSE] = m_pose
    feat[:, IDX_M_NORM] = m_norm
    return feat


# -----------------------------------------------------------------------------
# 1. Missing Left Hand
# -----------------------------------------------------------------------------
def test_missing_left_hand_coords_unchanged() -> None:
    seq = _create_synthetic_sequence(t_len=20, m_left=0.0, m_right=1.0, m_pose=1.0, m_norm=1.0)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)

    # Missing left hand coordinates (all zeros) must remain bit-for-bit identical
    assert np.array_equal(aug_seq[:, LEFT_HAND_SLICE], seq[:, LEFT_HAND_SLICE])
    assert np.all(aug_seq[:, LEFT_HAND_SLICE] == 0.0)


# -----------------------------------------------------------------------------
# 2. Missing Right Hand
# -----------------------------------------------------------------------------
def test_missing_right_hand_coords_unchanged() -> None:
    seq = _create_synthetic_sequence(t_len=20, m_left=1.0, m_right=0.0, m_pose=1.0, m_norm=1.0)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)

    # Missing right hand coordinates must remain bit-for-bit identical
    assert np.array_equal(aug_seq[:, RIGHT_HAND_SLICE], seq[:, RIGHT_HAND_SLICE])
    assert np.all(aug_seq[:, RIGHT_HAND_SLICE] == 0.0)


# -----------------------------------------------------------------------------
# 3. Missing Pose
# -----------------------------------------------------------------------------
def test_missing_pose_coords_unchanged() -> None:
    seq = _create_synthetic_sequence(t_len=20, m_left=1.0, m_right=1.0, m_pose=0.0, m_norm=1.0)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)

    # Missing pose coordinates must remain bit-for-bit identical
    assert np.array_equal(aug_seq[:, POSE_SLICE], seq[:, POSE_SLICE])
    assert np.all(aug_seq[:, POSE_SLICE] == 0.0)


# -----------------------------------------------------------------------------
# 4. Presence Indicators Unchanged
# -----------------------------------------------------------------------------
def test_presence_indicators_never_modified() -> None:
    seq = _create_synthetic_sequence(t_len=30, m_left=1.0, m_right=0.0, m_pose=1.0, m_norm=1.0)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)

    # All 4 indicators [m_left, m_right, m_pose, m_norm] must match source exactly
    assert np.array_equal(aug_seq[:, INDICATORS_SLICE], seq[:, INDICATORS_SLICE])


# -----------------------------------------------------------------------------
# 5. Normalization-Invalid Frames Unchanged
# -----------------------------------------------------------------------------
def test_normalization_invalid_frames_unchanged() -> None:
    # m_norm = 0.0 means torso anchor could not be computed
    seq = _create_synthetic_sequence(t_len=20, m_left=1.0, m_right=1.0, m_pose=1.0, m_norm=0.0)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)

    # Entire frame must remain unchanged when normalization is invalid
    assert np.array_equal(aug_seq, seq)


# -----------------------------------------------------------------------------
# 6. Valid Coordinates Receive Perturbations
# -----------------------------------------------------------------------------
def test_valid_coordinates_receive_perturbations() -> None:
    seq = _create_synthetic_sequence(t_len=20, m_left=1.0, m_right=1.0, m_pose=1.0, m_norm=1.0)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)

    # Valid coordinates must differ from the original
    assert not np.array_equal(aug_seq[:, LEFT_HAND_SLICE], seq[:, LEFT_HAND_SLICE])
    assert not np.array_equal(aug_seq[:, RIGHT_HAND_SLICE], seq[:, RIGHT_HAND_SLICE])
    assert not np.array_equal(aug_seq[:, POSE_SLICE], seq[:, POSE_SLICE])


# -----------------------------------------------------------------------------
# 7. Jitter Within Configured Clipping Bound
# -----------------------------------------------------------------------------
def test_jitter_within_configured_clipping_bound() -> None:
    seq = _create_synthetic_sequence(t_len=100, m_left=1.0, m_right=1.0, m_pose=1.0, m_norm=1.0)
    sigma = 0.01
    clip_sigma = 3.0
    bound = clip_sigma * sigma

    cfg = SpatialAugmentationConfig(enabled=True, sigma=sigma, clip_sigma=clip_sigma, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)

    diff = np.abs(aug_seq[:, :225] - seq[:, :225])
    max_delta = np.max(diff)
    assert max_delta <= bound + 1e-6, f"Jitter {max_delta} exceeded clipping bound {bound}"


# -----------------------------------------------------------------------------
# 8. Output Dimension Remains 229
# -----------------------------------------------------------------------------
def test_output_dimension_remains_229() -> None:
    seq = _create_synthetic_sequence(t_len=15)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    aug_seq, _ = augmenter(seq)
    assert aug_seq.shape[1] == 229


# -----------------------------------------------------------------------------
# 9. Sequence Length Remains Unchanged
# -----------------------------------------------------------------------------
def test_sequence_length_remains_unchanged() -> None:
    for t_len in [10, 25, 45, 80]:
        seq = _create_synthetic_sequence(t_len=t_len)
        cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
        augmenter = SpatialJitterAugmenter(config=cfg)

        aug_seq, _ = augmenter(seq)
        assert aug_seq.shape[0] == t_len


# -----------------------------------------------------------------------------
# 10. No NaN Values Introduced
# -----------------------------------------------------------------------------
def test_no_nan_values_introduced() -> None:
    for seed in range(20):
        seq = _create_synthetic_sequence(t_len=30)
        cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=seed)
        augmenter = SpatialJitterAugmenter(config=cfg)

        aug_seq, _ = augmenter(seq)
        assert not np.isnan(aug_seq).any()


# -----------------------------------------------------------------------------
# 11. No Infinite Values Introduced
# -----------------------------------------------------------------------------
def test_no_infinite_values_introduced() -> None:
    for seed in range(20):
        seq = _create_synthetic_sequence(t_len=30)
        cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=seed)
        augmenter = SpatialJitterAugmenter(config=cfg)

        aug_seq, _ = augmenter(seq)
        assert not np.isinf(aug_seq).any()


# -----------------------------------------------------------------------------
# 12. Original Source Tensors Not Modified In-Place
# -----------------------------------------------------------------------------
def test_original_source_tensors_not_modified() -> None:
    seq = _create_synthetic_sequence(t_len=20)
    seq_copy = np.copy(seq)

    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    _ = augmenter(seq)

    # Original seq array must be completely unaltered
    assert np.array_equal(seq, seq_copy)


# -----------------------------------------------------------------------------
# 13. Same Seed Produces Reproducible Output
# -----------------------------------------------------------------------------
def test_same_seed_produces_reproducible_output() -> None:
    seq = _create_synthetic_sequence(t_len=25)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=123)
    augmenter = SpatialJitterAugmenter(config=cfg)

    out1, _ = augmenter(seq, seed=123)
    out2, _ = augmenter(seq, seed=123)

    assert np.array_equal(out1, out2)


# -----------------------------------------------------------------------------
# 14. Different Seeds Produce Different Output
# -----------------------------------------------------------------------------
def test_different_seeds_produce_different_output() -> None:
    seq = _create_synthetic_sequence(t_len=25)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01)
    augmenter = SpatialJitterAugmenter(config=cfg)

    out1, _ = augmenter(seq, seed=42)
    out2, _ = augmenter(seq, seed=99)

    assert not np.array_equal(out1, out2)


# -----------------------------------------------------------------------------
# 15. Augmentation-Disabled Mode Preserves Original Input
# -----------------------------------------------------------------------------
def test_augmentation_disabled_mode_preserves_original_input() -> None:
    seq = _create_synthetic_sequence(t_len=25)
    cfg = SpatialAugmentationConfig(enabled=False, sigma=0.01)
    augmenter = SpatialJitterAugmenter(config=cfg)

    out, _ = augmenter(seq)
    assert np.array_equal(out, seq)


# -----------------------------------------------------------------------------
# 16. Validation Samples Are Not Augmented
# -----------------------------------------------------------------------------
def test_validation_samples_not_augmented() -> None:
    class MockDataset:
        def __init__(self) -> None:
            self.split_dir = Path("data/processed/isl_csltr_tensors_v2/validation")
            self.samples = [{"clip_id": "val_1"}]
            self.label_encoder = None
        def __len__(self) -> int:
            return 1
        def get_labels(self) -> list[str]:
            return ["val_label"]
        def __getitem__(self, idx: int) -> dict:
            return {
                "features": _create_synthetic_sequence(t_len=20),
                "presence_mask": np.ones((20, 4), dtype=np.float32),
                "label_id": 0,
                "label_str": "val_label",
                "clip_id": "val_1",
                "metadata": {},
            }

    mock_val = MockDataset()
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01)
    augmenter = SpatialJitterAugmenter(config=cfg)

    wrapped_val = AugmentedLandmarkDataset(
        base_dataset=mock_val,  # type: ignore
        augmenter=augmenter,
        is_training=False,  # Validation mode
    )

    item_raw = mock_val[0]
    item_wrapped = wrapped_val[0]

    # Validation item must be strictly identical to raw item
    assert np.array_equal(item_raw["features"], item_wrapped["features"])


# -----------------------------------------------------------------------------
# 17. Test Samples Are Not Augmented
# -----------------------------------------------------------------------------
def test_test_samples_not_augmented_and_guarded() -> None:
    class MockTestDataset:
        def __init__(self) -> None:
            self.split_dir = Path("data/processed/isl_csltr_tensors_v2/test")
            self.samples = [{"clip_id": "test_1"}]
            self.label_encoder = None
        def __len__(self) -> int:
            return 1
        def get_labels(self) -> list[str]:
            return ["test_label"]
        def __getitem__(self, idx: int) -> dict:
            return {
                "features": _create_synthetic_sequence(t_len=20),
                "presence_mask": np.ones((20, 4), dtype=np.float32),
                "label_id": 0,
                "label_str": "test_label",
                "clip_id": "test_1",
                "metadata": {},
            }

    mock_test = MockTestDataset()
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01)
    augmenter = SpatialJitterAugmenter(config=cfg)

    # Attempting to wrap test dataset with is_training=True MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="CRITICAL SAFETY VIOLATION"):
        AugmentedLandmarkDataset(
            base_dataset=mock_test,  # type: ignore
            augmenter=augmenter,
            is_training=True,
        )

    # With is_training=False, it succeeds but preserves inputs identically
    wrapped_test = AugmentedLandmarkDataset(
        base_dataset=mock_test,  # type: ignore
        augmenter=augmenter,
        is_training=False,
    )
    assert np.array_equal(mock_test[0]["features"], wrapped_test[0]["features"])


# -----------------------------------------------------------------------------
# 18. Padding Values Remain Unchanged After Collation
# -----------------------------------------------------------------------------
def test_padding_values_remain_unchanged_after_collation() -> None:
    collator = SequenceBatchCollator(feature_dim=229)
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    seq1 = _create_synthetic_sequence(t_len=12)
    seq2 = _create_synthetic_sequence(t_len=25)

    aug1, m1 = augmenter(seq1)
    aug2, m2 = augmenter(seq2)

    batch = collator([
        {"features": aug1, "presence_mask": m1, "label_id": 0, "label_str": "a"},
        {"features": aug2, "presence_mask": m2, "label_id": 1, "label_str": "b"},
    ])

    padded_feat = batch["features"]
    pad_mask = batch["padding_mask"]

    # In sample 0, padded frames [12:25] must be strictly 0.0
    padded_np = padded_feat.numpy() if hasattr(padded_feat, "numpy") else padded_feat
    mask_np = pad_mask.numpy() if hasattr(pad_mask, "numpy") else pad_mask

    assert np.all(padded_np[0, 12:, :] == 0.0)
    assert np.all(mask_np[0, 12:] == 0.0)
    assert np.all(mask_np[0, :12] == 1.0)


# -----------------------------------------------------------------------------
# 19. Augmentation Works With Variable-Length Sequences
# -----------------------------------------------------------------------------
def test_augmentation_variable_length_sequences() -> None:
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01, seed=42)
    augmenter = SpatialJitterAugmenter(config=cfg)

    for length in [10, 17, 33, 58, 112]:
        seq = _create_synthetic_sequence(t_len=length)
        aug_seq, _ = augmenter(seq)
        assert aug_seq.shape == (length, 229)
        assert np.isfinite(aug_seq).all()


# -----------------------------------------------------------------------------
# 20. Invalid Sigma Values Are Rejected
# -----------------------------------------------------------------------------
def test_invalid_sigma_values_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        SpatialAugmentationConfig(sigma=-0.01)

    with pytest.raises(ValueError, match="clip_sigma must be positive"):
        SpatialAugmentationConfig(clip_sigma=0.0)


# -----------------------------------------------------------------------------
# 21. Epoch Variation Changes Deterministic Perturbations
# -----------------------------------------------------------------------------
def test_epoch_variation_changes_perturbations() -> None:
    class MockTrainDataset:
        def __init__(self) -> None:
            self.split_dir = Path("data/processed/isl_csltr_tensors_v2/train")
            self.samples = [{"clip_id": "train_1"}]
            self.label_encoder = None
        def __len__(self) -> int:
            return 1
        def get_labels(self) -> list[str]:
            return ["train_label"]
        def __getitem__(self, idx: int) -> dict:
            return {
                "features": _create_synthetic_sequence(t_len=20),
                "presence_mask": np.ones((20, 4), dtype=np.float32),
                "label_id": 0,
                "label_str": "train_label",
                "clip_id": "train_1",
                "metadata": {},
            }

    mock_train = MockTrainDataset()
    cfg = SpatialAugmentationConfig(enabled=True, sigma=0.01)
    augmenter = SpatialJitterAugmenter(config=cfg)

    wrapped_train = AugmentedLandmarkDataset(
        base_dataset=mock_train,  # type: ignore
        augmenter=augmenter,
        is_training=True,
        base_seed=42,
    )

    wrapped_train.set_epoch(1)
    item_epoch1 = wrapped_train[0]["features"]

    wrapped_train.set_epoch(2)
    item_epoch2 = wrapped_train[0]["features"]

    # Different epochs must yield different valid augmentations
    assert not np.array_equal(item_epoch1, item_epoch2)

    # Returning to epoch 1 must yield bit-for-bit identical augmentation (reproducibility)
    wrapped_train.set_epoch(1)
    item_epoch1_repeat = wrapped_train[0]["features"]
    assert np.array_equal(item_epoch1, item_epoch1_repeat)
