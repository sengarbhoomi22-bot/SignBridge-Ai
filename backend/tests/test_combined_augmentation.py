"""Focused tests for combined spatial jitter and temporal speed scaling.

Confirms Experiment 4C can enable both transforms together without changing
spatial-only, temporal-only, or fully disabled behavior.
"""

from __future__ import annotations

import math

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
)
from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.training.config import TrainingConfig
from backend.tests.test_temporal_augmentation import _MockSplitDataset, _make_sequence


def _wrap(
    base: _MockSplitDataset,
    *,
    spatial: bool,
    temporal: bool,
    is_training: bool = True,
    base_seed: int = 42,
    sigma: float = 0.01,
    min_speed: float = 0.90,
    max_speed: float = 1.10,
) -> AugmentedLandmarkDataset:
    return AugmentedLandmarkDataset(
        base_dataset=base,  # type: ignore[arg-type]
        augmenter=SpatialJitterAugmenter(
            SpatialAugmentationConfig(enabled=spatial, sigma=sigma, clip_sigma=3.0, seed=base_seed)
        ),
        temporal_augmenter=TemporalSpeedScaleAugmenter(
            TemporalAugmentationConfig(
                enabled=temporal,
                min_speed_factor=min_speed,
                max_speed_factor=max_speed,
                min_frames=10,
                seed=base_seed,
            )
        ),
        is_training=is_training,
        base_seed=base_seed,
    )


def _match_indices(src: np.ndarray, out: np.ndarray) -> list[int]:
    matched: list[int] = []
    for row in out:
        hits = [i for i in range(len(src)) if np.array_equal(row, src[i])]
        assert hits, "Temporal-only frame was not an exact source frame."
        matched.append(hits[0])
    return matched


def test_defaults_remain_disabled() -> None:
    cfg = TrainingConfig()
    assert cfg.augmentation_enabled is False
    assert cfg.temporal_augmentation_enabled is False
    assert cfg.augmentation_sigma == 0.005
    assert cfg.augmentation_clip_sigma == 3.0
    assert cfg.temporal_min_speed_factor == 0.90
    assert cfg.temporal_max_speed_factor == 1.10


def test_both_augmentations_are_applied_together() -> None:
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=3, seq_len=80)
    both = _wrap(mock, spatial=True, temporal=True)
    spatial_only = _wrap(mock, spatial=True, temporal=False)
    temporal_only = _wrap(mock, spatial=False, temporal=True)

    saw_length_change = False
    for epoch in range(1, 25):
        both.set_epoch(epoch)
        spatial_only.set_epoch(epoch)
        temporal_only.set_epoch(epoch)
        raw = mock[1]["features"]
        raw_mask = mock[1]["presence_mask"]
        combined = both[1]
        spatial = spatial_only[1]
        temporal = temporal_only[1]

        assert spatial["features"].shape == raw.shape
        assert combined["features"].shape[1] == 229
        assert combined["features"].shape[0] == temporal["features"].shape[0]
        assert combined["presence_mask"].shape == (combined["features"].shape[0], 4)
        assert np.array_equal(combined["features"][:, INDICATORS_SLICE], temporal["features"][:, INDICATORS_SLICE])
        assert np.array_equal(combined["features"][:, INDICATORS_SLICE], combined["presence_mask"])

        indices = _match_indices(raw, temporal["features"])
        assert indices[0] == 0 and indices[-1] == raw.shape[0] - 1
        assert all(indices[i] <= indices[i + 1] for i in range(len(indices) - 1))

        resampled = raw[indices]
        delta = np.abs(combined["features"] - resampled)
        assert float(delta.max()) <= 0.03 + 1e-5
        assert not np.array_equal(combined["features"], resampled)
        assert not np.array_equal(combined["features"], temporal["features"])
        assert not np.array_equal(spatial["features"], raw)
        assert np.array_equal(spatial["features"][:, INDICATORS_SLICE], raw[:, INDICATORS_SLICE])
        assert np.array_equal(temporal["features"], raw[indices])
        assert np.array_equal(temporal["presence_mask"], raw_mask[indices])

        for t, src_i in enumerate(indices):
            frame = combined["features"][t]
            source = raw[src_i]
            assert np.array_equal(frame[INDICATORS_SLICE], source[INDICATORS_SLICE])
            if frame[IDX_M_LEFT] == 0.0:
                assert np.all(frame[LEFT_HAND_SLICE] == 0.0)
            if frame[IDX_M_RIGHT] == 0.0:
                assert np.all(frame[RIGHT_HAND_SLICE] == 0.0)
            if frame[IDX_M_POSE] == 0.0 and frame[IDX_M_NORM] > 0.0:
                assert np.all(frame[POSE_SLICE] == 0.0)
            if frame[IDX_M_NORM] == 0.0:
                assert np.array_equal(frame, source)
        if combined["features"].shape[0] != raw.shape[0]:
            saw_length_change = True
            break

    assert saw_length_change, "Expected temporal resampling to change length for some epoch."


def test_spatial_only_keeps_length_and_indicators() -> None:
    feat, mask = _make_sequence(40)
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=1, seq_len=40)
    mock._items[0]["features"] = feat
    mock._items[0]["presence_mask"] = mask
    wrapped = _wrap(mock, spatial=True, temporal=False)
    wrapped.set_epoch(3)
    out = wrapped[0]
    assert out["features"].shape == feat.shape
    assert np.array_equal(out["features"][:, INDICATORS_SLICE], feat[:, INDICATORS_SLICE])
    assert np.array_equal(out["presence_mask"], mask)
    assert not np.array_equal(out["features"], feat)
    assert float(np.max(np.abs(out["features"] - feat))) <= 0.03 + 1e-5


def test_temporal_only_copies_exact_frames() -> None:
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=1, seq_len=70)
    wrapped = _wrap(mock, spatial=False, temporal=True)
    wrapped.set_epoch(4)
    raw = mock[0]["features"]
    out = wrapped[0]["features"]
    indices = _match_indices(raw, out)
    assert np.array_equal(out, raw[indices])
    assert out.shape[1] == 229


def test_both_disabled_preserves_input() -> None:
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=2, seq_len=30)
    wrapped = _wrap(mock, spatial=False, temporal=False)
    wrapped.set_epoch(6)
    for i in range(len(mock)):
        raw = mock[i]
        out = wrapped[i]
        assert np.array_equal(out["features"], raw["features"])
        assert np.array_equal(out["presence_mask"], raw["presence_mask"])
        assert out["features"] is not raw["features"]


def test_validation_receives_no_augmentation() -> None:
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/validation", num_samples=3, seq_len=55)
    wrapped = _wrap(mock, spatial=True, temporal=True, is_training=False)
    wrapped.set_epoch(2)
    for i in range(len(mock)):
        assert np.array_equal(wrapped[i]["features"], mock[i]["features"])
        assert np.array_equal(wrapped[i]["presence_mask"], mock[i]["presence_mask"])


@pytest.mark.parametrize(
    "test_path",
    [
        "data/processed/isl_csltr_tensors_v2/test",
        "data/processed/isl_csltr_tensors_v2/test/subdir",
    ],
)
def test_test_split_refuses_combined_training_mode(test_path: str) -> None:
    mock = _MockSplitDataset(test_path, num_samples=1, seq_len=20)
    with pytest.raises(RuntimeError, match="CRITICAL SAFETY VIOLATION"):
        _wrap(mock, spatial=True, temporal=True, is_training=True)
    eval_wrapped = _wrap(mock, spatial=True, temporal=True, is_training=False)
    assert np.array_equal(eval_wrapped[0]["features"], mock[0]["features"])


def test_determinism_and_independent_streams() -> None:
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=4, seq_len=64)
    both = _wrap(mock, spatial=True, temporal=True, base_seed=42)
    temporal_only = _wrap(mock, spatial=False, temporal=True, base_seed=42)
    both.set_epoch(5)
    temporal_only.set_epoch(5)

    first = both[2]["features"]
    _ = both[0]
    second = both[2]["features"]
    assert np.array_equal(first, second)

    both.set_epoch(8)
    third = both[2]["features"]
    both.set_epoch(5)
    assert np.array_equal(both[2]["features"], first)
    assert not np.array_equal(third, first)

    # Temporal index stream ignores spatial RNG consumption.
    both.set_epoch(5)
    temporal_only.set_epoch(5)
    raw = mock[2]["features"]
    indices_from_temporal = _match_indices(raw, temporal_only[2]["features"])
    combined = both[2]["features"]
    assert combined.shape[0] == len(indices_from_temporal)
    assert np.array_equal(combined[:, INDICATORS_SLICE], raw[indices_from_temporal][:, INDICATORS_SLICE])


def test_source_tensors_are_not_mutated() -> None:
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=1, seq_len=48)
    original = np.copy(mock[0]["features"])
    original_mask = np.copy(mock[0]["presence_mask"])
    wrapped = _wrap(mock, spatial=True, temporal=True)
    wrapped.set_epoch(2)
    out = wrapped[0]
    out["features"][0, 0] = 999.0
    out["presence_mask"][0, 0] = 999.0
    assert np.array_equal(mock[0]["features"], original)
    assert np.array_equal(mock[0]["presence_mask"], original_mask)


def test_short_sequences_are_not_inflated_while_spatial_still_applies() -> None:
    feat, mask = _make_sequence(8)
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=1, seq_len=8)
    mock._items[0]["features"] = feat
    mock._items[0]["presence_mask"] = mask
    wrapped = _wrap(mock, spatial=True, temporal=True)
    wrapped.set_epoch(1)
    out = wrapped[0]
    assert out["features"].shape == (8, 229)
    assert np.array_equal(out["features"][:, INDICATORS_SLICE], feat[:, INDICATORS_SLICE])
    assert not np.array_equal(out["features"], feat)


def test_variable_length_batch_stays_valid() -> None:
    mock = _MockSplitDataset("data/processed/isl_csltr_tensors_v2/train", num_samples=4, seq_len=36)
    wrapped = _wrap(mock, spatial=True, temporal=True)
    wrapped.set_epoch(3)
    items = [wrapped[i] for i in range(4)]
    batch = SequenceBatchCollator(feature_dim=229)(items)
    feats = batch["features"].numpy()
    lengths = batch["lengths"].numpy()
    pad = batch["padding_mask"].numpy()
    max_len = max(item["features"].shape[0] for item in items)
    assert feats.shape == (4, max_len, 229)
    assert np.isfinite(feats).all()
    for i, length in enumerate(lengths):
        assert length == items[i]["features"].shape[0]
        assert np.all(pad[i, :length] == 1.0)
        assert np.all(feats[i, length:] == 0.0)


@pytest.mark.parametrize(
    "builder",
    [
        lambda: SpatialAugmentationConfig(sigma=-0.01),
        lambda: SpatialAugmentationConfig(clip_sigma=0.0),
        lambda: TemporalAugmentationConfig(min_speed_factor=math.nan, max_speed_factor=1.1),
        lambda: TemporalAugmentationConfig(min_speed_factor=1.2, max_speed_factor=0.9),
        lambda: TemporalAugmentationConfig(min_frames=9),
        lambda: TemporalAugmentationConfig(min_speed_factor=True, max_speed_factor=1.1),
    ],
)
def test_invalid_combined_configuration_rejected(builder) -> None:
    with pytest.raises(ValueError):
        builder()
