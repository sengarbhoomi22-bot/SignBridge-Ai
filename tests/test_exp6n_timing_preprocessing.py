"""Synthetic-only tests for the isolated Experiment 6N timing prototype."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp6n_timing_aware_preprocessing as exp6n  # noqa: E402


def _encode_and_decode(
    directory: Path,
    name: str,
    pts_values: Sequence[Optional[int]],
    expected_count: Optional[int] = None,
) -> exp6n.DecodeResult:
    assert not directory.resolve().is_relative_to(PROJECT_ROOT)
    video_path = directory / (name + ".mkv")
    exp6n.encode_synthetic_video(video_path, pts_values)
    return exp6n.decode_video(
        video_path,
        trusted_expected_frame_count=expected_count,
        expected_count_source="synthetic test fixture" if expected_count is not None else None,
        frame_callback=lambda _index, _image: None,
    )


def test_cfr_pts_and_frame_marker_alignment(tmp_path: Path) -> None:
    pts_values = [0, 40, 80, 120, 160]
    markers: list[int] = []
    path = tmp_path / "cfr.mkv"
    assert not tmp_path.resolve().is_relative_to(PROJECT_ROOT)
    exp6n.encode_synthetic_video(path, pts_values)
    result = exp6n.decode_video(
        path,
        trusted_expected_frame_count=len(pts_values),
        expected_count_source="synthetic fixture",
        frame_callback=lambda _index, image: markers.append(int(image[0, 0, 0])),
    )

    assert result.timing["decode_completion_status"] == "complete_verified"
    assert [frame.pts for frame in result.frames] == pts_values
    assert markers == [1, 2, 3, 4, 5]
    assert result.processed_decoder_output_indices == [0, 1, 2, 3, 4]
    assert result.timing["pts_time_base_and_order_validation"][
        "timestamps_strictly_increasing"
    ] is True
    assert result.timing["timing_eligible_for_features"] is True
    assert result.timing["source_frame_index_status"] == "unavailable"
    assert result.timing["source_fps"]["provenance"] == "pyav_stream_average_rate"
    assert result.timing["source_frame_count"]["raw_value"] == 0
    assert result.timing["source_frame_count"]["value"] is None
    assert all(frame.source_frame_index is None for frame in result.frames)


def test_vfr_and_irregular_intervals_are_preserved(tmp_path: Path) -> None:
    vfr_pts = [0, 40, 120, 160, 300, 340, 500, 700]
    vfr = _encode_and_decode(tmp_path, "vfr", vfr_pts, len(vfr_pts))
    vfr_validation = vfr.timing["pts_time_base_and_order_validation"]

    assert [frame.pts for frame in vfr.frames] == vfr_pts
    assert vfr_validation["irregular_intervals_detected"] is True
    assert vfr_validation["intervals_seconds_exact"] == [
        {"numerator": 1, "denominator": 25},
        {"numerator": 2, "denominator": 25},
        {"numerator": 1, "denominator": 25},
        {"numerator": 7, "denominator": 50},
        {"numerator": 1, "denominator": 25},
        {"numerator": 4, "denominator": 25},
        {"numerator": 1, "denominator": 5},
    ]

    irregular_pts = [0, 40, 80, 240, 280, 560]
    irregular = _encode_and_decode(
        tmp_path, "irregular", irregular_pts, len(irregular_pts)
    )
    assert [frame.pts for frame in irregular.frames] == irregular_pts
    assert irregular.timing["pts_time_base_and_order_validation"][
        "irregular_intervals_detected"
    ] is True


def test_duplicate_pts_are_preserved_and_marked_invalid_for_rates(
    tmp_path: Path,
) -> None:
    pts_values = [0, 40, 40, 80, 120]
    result = _encode_and_decode(tmp_path, "duplicate", pts_values, len(pts_values))
    validation = result.timing["pts_time_base_and_order_validation"]

    assert [frame.pts for frame in result.frames] == pts_values
    assert validation["duplicate_timestamp_output_indices"] == [2]
    assert validation["timestamps_strictly_increasing"] is False
    assert result.timing["timing_eligible_for_features"] is False
    assert result.timing["default_handling"] == "retain_warning_timing_ineligible"


def test_missing_pts_adapter_records_null_without_reconstruction() -> None:
    time_base = Fraction(1, 1000)
    frames = [
        exp6n.FrameTiming(0, 0, time_base, "valid", "valid", Fraction(0, 1)),
        exp6n.FrameTiming(1, None, time_base, "missing", "valid", None),
        exp6n.FrameTiming(2, 80, time_base, "valid", "valid", Fraction(2, 25)),
    ]

    result = exp6n.validate_frame_timings(frames)

    assert result["pts_status"] == "partial"
    assert result["timestamp_status"] == "partial"
    assert result["missing_pts_output_indices"] == [1]
    assert result["timestamps_strictly_increasing"] is None
    assert frames[1].timestamp is None


def test_sparse_pts_arrays_do_not_fill_missing_values() -> None:
    frames = [
        exp6n.FrameTiming(
            0, 0, Fraction(1, 1000), "valid", "valid", Fraction(0, 1)
        ),
        exp6n.FrameTiming(1, None, Fraction(1, 1000), "missing", "valid", None),
        exp6n.FrameTiming(
            2, 80, Fraction(1, 1000), "valid", "valid", Fraction(2, 25)
        ),
    ]
    result = exp6n.DecodeResult(
        metadata={"metadata_schema_version": 2, "timing": {}},
        frames=frames,
        processed_decoder_output_indices=[0, 1, 2],
        frame_errors=[],
        frame_markers=[],
    )

    arrays = exp6n.timing_archive_arrays(result)

    assert arrays["source_pts"].tolist() == [0, 80]
    assert arrays["source_pts_decoder_indices"].tolist() == [0, 2]
    assert arrays["source_timestamps_seconds"].tolist() == [0.0, 0.08]
    assert arrays["source_timestamp_decoder_indices"].tolist() == [0, 2]


def test_missing_pts_media_fixture_is_not_claimed_if_muxer_rejects_it(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "missing_pts.mkv"
    pts_values = [0, 40, None, 120, 160]
    try:
        exp6n.encode_synthetic_video(video_path, pts_values)
    except RuntimeError as exc:
        pytest.skip(
            "NOT TESTED at decoder level: synthetic muxer rejected missing PTS: "
            + str(exc)
        )

    result = exp6n.decode_video(
        video_path,
        trusted_expected_frame_count=len(pts_values),
        expected_count_source="synthetic fixture",
    )
    validation = result.timing["pts_time_base_and_order_validation"]
    assert result.timing["decode_completion_status"] == "complete_verified"
    assert validation["missing_pts_output_indices"] == [2]
    assert result.frames[2].timestamp is None


def test_decreasing_pts_are_detected_by_validator() -> None:
    time_base = Fraction(1, 1000)
    frames = [
        exp6n.FrameTiming(0, 80, time_base, "valid", "valid", Fraction(2, 25)),
        exp6n.FrameTiming(1, 40, time_base, "valid", "valid", Fraction(1, 25)),
    ]
    result = exp6n.validate_frame_timings(frames)

    assert result["decreasing_timestamp_output_indices"] == [1]
    assert result["timestamps_strictly_increasing"] is False


def test_decreasing_pts_media_fixture_is_not_claimed_if_muxer_rejects_it(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "decreasing_pts.mkv"
    pts_values = [0, 80, 40, 120, 160]
    try:
        exp6n.encode_synthetic_video(video_path, pts_values)
    except RuntimeError as exc:
        pytest.skip(
            "NOT TESTED at decoder level: synthetic muxer rejected decreasing PTS: "
            + str(exc)
        )

    result = exp6n.decode_video(
        video_path,
        trusted_expected_frame_count=len(pts_values),
        expected_count_source="synthetic fixture",
    )
    validation = result.timing["pts_time_base_and_order_validation"]
    assert result.timing["decode_completion_status"] == "complete_verified"
    assert validation["decreasing_timestamp_output_indices"]
    assert validation["timestamps_strictly_increasing"] is False


def test_invalid_time_base_is_not_converted() -> None:
    frame = exp6n.FrameTiming(
        decoder_output_index=0,
        pts=10,
        time_base=None,
        pts_status="valid",
        time_base_status="invalid",
        timestamp=None,
    )

    result = exp6n.validate_frame_timings([frame])

    assert result["invalid_time_base_output_indices"] == [0]
    assert result["timestamp_status"] == "invalid"
    assert frame.timestamp is None


def test_truncated_video_is_never_marked_complete(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    truncated = tmp_path / "truncated.mkv"
    pts_values = list(range(0, 400, 40))
    exp6n.encode_synthetic_video(source, pts_values)
    source_bytes = source.read_bytes()
    truncated.write_bytes(source_bytes[: max(1, int(len(source_bytes) * 0.6))])

    result = exp6n.decode_video(
        truncated,
        trusted_expected_frame_count=len(pts_values),
        expected_count_source="original synthetic fixture definition",
    )

    assert 0 < result.timing["decoded_frame_count"] < len(pts_values)
    assert result.timing["decode_completion_status"] == "known_partial"
    assert result.timing["default_handling"] == "quarantine"
    assert result.timing["timing_eligible_for_features"] is False


def test_untrusted_or_missing_count_never_proves_completion(tmp_path: Path) -> None:
    result = _encode_and_decode(tmp_path, "unknown_count", [0, 40, 80])

    assert result.timing["decode_iterator_status"] == "exhausted"
    assert result.timing["decode_completion_status"] == "completion_unverified"
    assert result.timing["default_handling"] == "review_only"
    assert result.timing["timing_eligible_for_features"] is False


def test_invalid_container_is_reported_as_rejected(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.mkv"
    invalid_path.write_bytes(b"not-a-video-container")

    result = exp6n.decode_video(invalid_path)

    assert result.timing["decode_iterator_status"] == "open_failed"
    assert result.timing["decode_completion_status"] == "open_failed"
    assert result.timing["default_handling"] == "reject"
    assert result.timing["decode_errors"]
    assert str(invalid_path) not in result.timing["decode_errors"][0]["message"]


def test_trusted_frame_count_mismatch_is_quarantined(tmp_path: Path) -> None:
    pts_values = [0, 40, 80]
    path = tmp_path / "count_mismatch.mkv"
    exp6n.encode_synthetic_video(path, pts_values)
    result = exp6n.decode_video(
        path,
        trusted_expected_frame_count=4,
        expected_count_source="deliberately mismatched test expectation",
    )

    assert result.timing["decoded_frame_count"] == 3
    assert result.timing["decode_completion_status"] == "known_partial"
    assert result.timing["default_handling"] == "quarantine"


def test_callback_failure_is_visible_and_quarantined(tmp_path: Path) -> None:
    path = tmp_path / "callback_failure.mkv"
    exp6n.encode_synthetic_video(path, [0, 40, 80])

    def fail_middle_frame(index: int, _image: np.ndarray) -> None:
        if index == 1:
            raise RuntimeError("synthetic conversion failure")

    result = exp6n.decode_video(
        path,
        trusted_expected_frame_count=3,
        expected_count_source="synthetic fixture",
        frame_callback=fail_middle_frame,
    )

    assert result.timing["decoded_frame_count"] == 3
    assert result.timing["processed_frame_count"] == 2
    assert result.timing["processing_status"] == "partial"
    assert result.frame_errors[0]["decoder_output_index"] == 1
    assert result.timing["default_handling"] == "quarantine"
    assert result.timing["timing_eligible_for_features"] is False


def test_new_timing_archive_round_trips_sparse_arrays_and_229d(
    tmp_path: Path,
) -> None:
    result = _encode_and_decode(tmp_path, "archive", [0, 40, 80], 3)
    features = np.zeros((3, exp6n.FEATURE_DIMENSION), dtype=np.float32)
    mask = np.zeros((3, exp6n.PRESENCE_DIMENSION), dtype=np.float32)
    output = tmp_path / "timing.npz"

    exp6n.write_feature_archive(
        output,
        features,
        result,
        presence_mask=mask,
        legacy_metadata={"fps_declared": 25.0},
    )
    loaded = exp6n.read_feature_archive(output)

    assert loaded["features"].shape == (3, 229)
    assert loaded["presence_mask"].shape == (3, 4)
    assert loaded["timing_available"] is True
    assert loaded["metadata"]["metadata_schema_version"] == 2
    assert loaded["metadata"]["timing"]["processed_frame_count"] == 3
    assert loaded["optional_arrays"]["source_pts"].tolist() == [0, 40, 80]
    assert loaded["optional_arrays"]["source_pts_decoder_indices"].tolist() == [
        0,
        1,
        2,
    ]
    assert loaded["optional_arrays"][
        "processed_decoder_output_indices"
    ].tolist() == [0, 1, 2]


def test_legacy_metadata_without_timing_fields_remains_readable(
    tmp_path: Path,
) -> None:
    features = np.ones((2, 229), dtype=np.float32)
    mask = np.zeros((2, 4), dtype=np.float32)
    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(
        legacy,
        features=features,
        presence_mask=mask,
        metadata=json.dumps(
            {"fps_declared": 25.0, "frames_extracted": 2}
        ),
    )

    loaded = exp6n.read_feature_archive(legacy)

    assert loaded["features"].shape == (2, 229)
    assert loaded["metadata"]["fps_declared"] == 25.0
    assert loaded["timing_available"] is False
    assert loaded["optional_arrays"] == {}


def test_archive_rejects_458d_features(tmp_path: Path) -> None:
    result = _encode_and_decode(tmp_path, "wrong_dimension", [0, 40], 2)
    features = np.zeros((2, 458), dtype=np.float32)

    with pytest.raises(ValueError, match="shape \\(T, 229\\)"):
        exp6n.write_feature_archive(tmp_path / "wrong.npz", features, result)
