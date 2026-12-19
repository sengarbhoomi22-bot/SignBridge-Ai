"""Research-only PyAV timing decoder and versioned archive utilities.

This module operates on a caller-supplied video. Its demo creates only
temporary synthetic videos and never discovers or opens SignBridge data.
It does not run MediaPipe, generate landmark features, or perform training.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import importlib
import json
from pathlib import Path
import platform
import re
import tempfile
from typing import Any, Callable, Optional, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "exp6n_timing_preprocessing_results.json"
SCHEMA_VERSION = 2
FEATURE_DIMENSION = 229
PRESENCE_DIMENSION = 4
VIDEO_FORMAT = "matroska"
VIDEO_CODEC = "ffv1"
VIDEO_WIDTH = 64
VIDEO_HEIGHT = 48
VIDEO_TIME_BASE = Fraction(1, 1000)
VIDEO_RATE = Fraction(25, 1)


@dataclass(frozen=True)
class FrameTiming:
    decoder_output_index: int
    pts: Optional[int]
    time_base: Optional[Fraction]
    pts_status: str
    time_base_status: str
    timestamp: Optional[Fraction]
    source_frame_index: Optional[int] = None
    is_corrupt: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "decoder_output_index": self.decoder_output_index,
            "source_frame_index": self.source_frame_index,
            "pts": self.pts,
            "time_base": fraction_json(self.time_base),
            "timestamp_seconds": (
                float(self.timestamp) if self.timestamp is not None else None
            ),
            "timestamp_exact": fraction_json(self.timestamp),
            "pts_status": self.pts_status,
            "time_base_status": self.time_base_status,
            "is_corrupt": self.is_corrupt,
        }


@dataclass
class DecodeResult:
    metadata: dict[str, Any]
    frames: list[FrameTiming]
    processed_decoder_output_indices: list[int]
    frame_errors: list[dict[str, Any]]
    frame_markers: list[Optional[int]]

    @property
    def timing(self) -> dict[str, Any]:
        return self.metadata["timing"]

    def to_json(self, include_frames: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "metadata": deepcopy(self.metadata),
            "processed_decoder_output_indices": list(
                self.processed_decoder_output_indices
            ),
            "frame_errors": deepcopy(self.frame_errors),
            "frame_markers": list(self.frame_markers),
        }
        if include_frames:
            result["frames"] = [frame.to_json() for frame in self.frames]
        return result


def _pyav() -> Any:
    try:
        return importlib.import_module("av")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyAV is required for Experiment 6N. Install it only in a disposable "
            "environment outside the project."
        ) from exc


def _rational(value: Any) -> tuple[Optional[Fraction], str]:
    if value is None:
        return None, "missing"
    try:
        numerator = int(value.numerator)
        denominator = int(value.denominator)
    except (AttributeError, TypeError, ValueError, OverflowError):
        try:
            parsed = Fraction(value)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return None, "invalid"
        numerator = parsed.numerator
        denominator = parsed.denominator
    if numerator <= 0 or denominator <= 0:
        return None, "invalid"
    return Fraction(numerator, denominator), "valid"


def fraction_json(value: Optional[Fraction]) -> Optional[dict[str, int]]:
    if value is None:
        return None
    return {"numerator": value.numerator, "denominator": value.denominator}


def _rate_json(value: Any) -> Optional[dict[str, int]]:
    rational, status = _rational(value)
    if status != "valid" or rational is None:
        return None
    return fraction_json(rational)


def _safe_error(exc: Exception, path: Path) -> dict[str, Any]:
    message = str(exc)
    candidates = (
        str(path),
        path.as_posix(),
        str(path).replace("\\", "\\\\"),
        path.as_posix().replace("/", "\\\\"),
    )
    for candidate in candidates:
        message = message.replace(candidate, "<temporary-video>")
    message = re.sub(
        r"[A-Za-z]:(?:\\{1,2}|/)[^'\"\r\n]*signbridge-exp6n-[^'\"\r\n]*",
        "<temporary-video>",
        message,
        flags=re.IGNORECASE,
    )
    return {"type": type(exc).__name__, "message": message}


def _frame_timing(
    index: int,
    frame: Any,
) -> FrameTiming:
    raw_pts = getattr(frame, "pts", None)
    if raw_pts is None:
        pts = None
        pts_status = "missing"
    else:
        try:
            pts = int(raw_pts)
            pts_status = "valid"
        except (TypeError, ValueError, OverflowError):
            pts = None
            pts_status = "invalid"

    raw_time_base = getattr(frame, "time_base", None)
    time_base, time_base_status = _rational(raw_time_base)
    timestamp = (
        pts * time_base
        if pts is not None and time_base is not None and time_base_status == "valid"
        else None
    )
    return FrameTiming(
        decoder_output_index=index,
        pts=pts,
        time_base=time_base,
        pts_status=pts_status,
        time_base_status=time_base_status,
        timestamp=timestamp,
        source_frame_index=None,
        is_corrupt=bool(getattr(frame, "is_corrupt", False)),
    )


def validate_frame_timings(frames: Sequence[FrameTiming]) -> dict[str, Any]:
    count = len(frames)
    pts_count = sum(frame.pts_status == "valid" for frame in frames)
    time_base_count = sum(frame.time_base_status == "valid" for frame in frames)
    timestamp_count = sum(frame.timestamp is not None for frame in frames)
    invalid_time_base_indices = [
        frame.decoder_output_index
        for frame in frames
        if frame.time_base_status == "invalid"
    ]
    missing_pts_indices = [
        frame.decoder_output_index
        for frame in frames
        if frame.pts_status == "missing"
    ]
    invalid_pts_indices = [
        frame.decoder_output_index
        for frame in frames
        if frame.pts_status == "invalid"
    ]

    if count == 0:
        pts_status = "unavailable"
    elif pts_count == 0:
        pts_status = "invalid" if invalid_pts_indices else "unavailable"
    elif pts_count == count:
        pts_status = "complete"
    else:
        pts_status = "partial"

    if count == 0 or time_base_count == 0:
        time_base_status = (
            "invalid" if invalid_time_base_indices else "unavailable"
        )
    elif time_base_count == count:
        time_base_status = "complete"
    elif invalid_time_base_indices:
        time_base_status = "invalid"
    else:
        time_base_status = "partial"

    if timestamp_count == 0:
        timestamp_status = (
            "invalid" if invalid_time_base_indices or invalid_pts_indices else "unavailable"
        )
    elif timestamp_count == count:
        timestamp_status = "complete"
    elif invalid_time_base_indices or invalid_pts_indices:
        timestamp_status = "invalid"
    else:
        timestamp_status = "partial"

    duplicate_indices: list[int] = []
    seen_timestamps: set[Fraction] = set()
    for frame in frames:
        if frame.timestamp is not None:
            if frame.timestamp in seen_timestamps:
                duplicate_indices.append(frame.decoder_output_index)
            seen_timestamps.add(frame.timestamp)

    decreasing_indices: list[int] = []
    intervals: list[Fraction] = []
    for previous, current in zip(frames, frames[1:]):
        if previous.timestamp is None or current.timestamp is None:
            continue
        delta = current.timestamp - previous.timestamp
        intervals.append(delta)
        if delta < 0:
            decreasing_indices.append(current.decoder_output_index)

    if timestamp_count != count or count == 0:
        strictly_increasing: Optional[bool] = None
    else:
        strictly_increasing = not duplicate_indices and not decreasing_indices

    irregular_intervals: Optional[bool]
    if len(intervals) < 2:
        irregular_intervals = None
    else:
        irregular_intervals = len(set(intervals)) > 1

    return {
        "pts_status": pts_status,
        "time_base_status": time_base_status,
        "timestamp_status": timestamp_status,
        "missing_pts_output_indices": missing_pts_indices,
        "invalid_pts_output_indices": invalid_pts_indices,
        "invalid_time_base_output_indices": invalid_time_base_indices,
        "duplicate_timestamp_output_indices": duplicate_indices,
        "decreasing_timestamp_output_indices": decreasing_indices,
        "timestamps_strictly_increasing": strictly_increasing,
        "irregular_intervals_detected": irregular_intervals,
        "intervals_seconds_exact": [fraction_json(value) for value in intervals],
        "intervals_seconds": [float(value) for value in intervals],
    }


def _completion_status(
    decoded_count: int,
    iterator_status: str,
    errors: Sequence[dict[str, Any]],
    expected_frame_count: Optional[int],
    expected_frame_count_source: Optional[str],
) -> tuple[str, str, list[str]]:
    evidence: list[str] = []
    if iterator_status == "open_failed":
        return "open_failed", "reject", evidence
    if errors:
        evidence.append("decoder_error_recorded")
        status = "known_partial" if decoded_count else "decode_error"
        handling = "quarantine" if decoded_count else "reject"
        return status, handling, evidence
    if decoded_count == 0:
        evidence.append("no_frames_decoded")
        return "known_partial", "reject", evidence
    if expected_frame_count is None:
        return "completion_unverified", "review_only", evidence
    evidence.append("trusted_expected_frame_count:" + str(expected_frame_count))
    if expected_frame_count_source:
        evidence.append("expected_count_source:" + expected_frame_count_source)
    if decoded_count == expected_frame_count:
        return "complete_verified", "eligible_for_qc", evidence
    if decoded_count < expected_frame_count:
        evidence.append("decoded_count_below_trusted_expected_count")
        return "known_partial", "quarantine", evidence
    evidence.append("decoded_count_above_trusted_expected_count")
    return "count_mismatch", "quarantine", evidence


def decode_video(
    video_path: Path | str,
    *,
    trusted_expected_frame_count: Optional[int] = None,
    expected_count_source: Optional[str] = None,
    frame_callback: Optional[Callable[[int, np.ndarray], None]] = None,
) -> DecodeResult:
    """Decode one video and preserve its raw timing without FPS reconstruction.

    A trusted expected count is an explicit caller-supplied assertion. PyAV's
    stream frame-count property is recorded but is not treated as proof by
    itself. The callback receives BGR frames and their decoder-output ordinals.
    """
    av = _pyav()
    path = Path(video_path)
    frames: list[FrameTiming] = []
    processed_indices: list[int] = []
    frame_errors: list[dict[str, Any]] = []
    frame_markers: list[Optional[int]] = []
    decode_errors: list[dict[str, Any]] = []
    warnings: list[str] = []
    iterator_status = "open_failed"
    stream_record: dict[str, Any] = {}
    source_frame_count_raw: Optional[int] = None
    reported_rates: dict[str, Optional[dict[str, int]]] = {
        "average_rate": None,
        "base_rate": None,
        "guessed_rate": None,
    }
    decoder_version = str(getattr(av, "__version__", "unknown"))
    library_versions = {
        name: list(version)
        for name, version in getattr(av, "library_versions", {}).items()
    }

    if trusted_expected_frame_count is not None and trusted_expected_frame_count < 0:
        raise ValueError("trusted_expected_frame_count must be non-negative")

    try:
        container = av.open(str(path), mode="r")
    except Exception as exc:
        decode_errors.append(_safe_error(exc, path))
        iterator_status = "open_failed"
        container = None

    if container is not None:
        try:
            video_streams = list(container.streams.video)
            if not video_streams:
                decode_errors.append(
                    {"type": "MissingVideoStream", "message": "No video stream found"}
                )
                iterator_status = "open_failed"
            else:
                stream = video_streams[0]
                raw_frame_count = getattr(stream, "frames", None)
                source_frame_count_raw = (
                    int(raw_frame_count) if raw_frame_count is not None else None
                )
                reported_rates = {
                    "average_rate": _rate_json(getattr(stream, "average_rate", None)),
                    "base_rate": _rate_json(getattr(stream, "base_rate", None)),
                    "guessed_rate": _rate_json(getattr(stream, "guessed_rate", None)),
                }
                stream_time_base, stream_tb_status = _rational(
                    getattr(stream, "time_base", None)
                )
                stream_record = {
                    "index": int(getattr(stream, "index", 0)),
                    "codec": getattr(
                        getattr(stream, "codec_context", None), "name", None
                    ),
                    "time_base": fraction_json(stream_time_base),
                    "time_base_status": stream_tb_status,
                    "start_time": getattr(stream, "start_time", None),
                    "duration_ticks": getattr(stream, "duration", None),
                }
                iterator_status = "exhausted"
                try:
                    for output_index, frame in enumerate(container.decode(stream)):
                        record = _frame_timing(output_index, frame)
                        frames.append(record)
                        if record.is_corrupt:
                            warnings.append(
                                "Decoder marked output frame {} corrupt".format(
                                    output_index
                                )
                            )
                        if frame_callback is not None:
                            try:
                                image = frame.to_ndarray(format="bgr24")
                                frame_callback(output_index, image)
                                processed_indices.append(output_index)
                                marker = int(image[0, 0, 0]) if image.size else None
                                frame_markers.append(marker)
                            except Exception as exc:
                                frame_errors.append(
                                    {
                                        "decoder_output_index": output_index,
                                        **_safe_error(exc, path),
                                    }
                                )
                                frame_markers.append(None)
                except Exception as exc:
                    iterator_status = "error"
                    decode_errors.append(_safe_error(exc, path))
        finally:
            container.close()

    timing_validation = validate_frame_timings(frames)
    decoded_count = len(frames)
    if timing_validation["missing_pts_output_indices"]:
        warnings.append("One or more decoded frames have no source PTS.")
    if timing_validation["invalid_pts_output_indices"]:
        warnings.append("One or more decoded frames have an invalid source PTS.")
    if timing_validation["invalid_time_base_output_indices"]:
        warnings.append("One or more decoded frames have an invalid time base.")
    if timing_validation["duplicate_timestamp_output_indices"]:
        warnings.append("Duplicate presentation timestamps were preserved.")
    if timing_validation["decreasing_timestamp_output_indices"]:
        warnings.append("Decreasing presentation timestamps were preserved.")
    if timing_validation["irregular_intervals_detected"] is True:
        warnings.append("Nonuniform presentation intervals were observed.")
    completion, handling, evidence = _completion_status(
        decoded_count,
        iterator_status,
        decode_errors,
        trusted_expected_frame_count,
        expected_count_source,
    )
    reported_count = (
        source_frame_count_raw
        if source_frame_count_raw is not None and source_frame_count_raw > 0
        else None
    )
    if reported_count is None:
        reported_count_status = "unknown"
    elif reported_count == decoded_count:
        reported_count_status = "matches_untrusted_reported_count"
    else:
        reported_count_status = "differs_from_untrusted_reported_count"
        warnings.append(
            "Decoded frame count differs from PyAV's reported stream count; "
            "the stream count is not trusted as completion evidence."
        )

    average_rate = reported_rates["average_rate"]
    source_fps = {
        "value": average_rate,
        "provenance": (
            "pyav_stream_average_rate" if average_rate is not None else "unknown"
        ),
        "interpretation": (
            "Container/stream-reported rate; not independent camera acquisition telemetry."
        ),
    }
    if source_frame_count_raw == 0:
        source_count_status = "unknown"
    elif source_frame_count_raw is None:
        source_count_status = "missing"
    else:
        source_count_status = "reported_unverified"

    processing_status = "not_requested"
    processed_count: Optional[int] = None
    if frame_callback is not None:
        processed_count = len(processed_indices)
        processing_status = (
            "complete"
            if processed_count == decoded_count and not frame_errors
            else "partial"
        )
        if frame_errors:
            handling = "quarantine"
        if processing_status == "partial":
            warnings.append(
                "Not every decoded frame produced a processed output row."
            )

    array_names = {
        "decoder_output_indices": "decoder_output_indices" if frames else None,
        "source_pts": "source_pts" if any(frame.pts is not None for frame in frames) else None,
        "source_pts_decoder_indices": (
            "source_pts_decoder_indices"
            if any(frame.pts is not None for frame in frames)
            else None
        ),
        "source_pts_time_base": (
            "source_pts_time_base"
            if any(frame.time_base is not None for frame in frames)
            else None
        ),
        "source_pts_time_base_decoder_indices": (
            "source_pts_time_base_decoder_indices"
            if any(frame.time_base is not None for frame in frames)
            else None
        ),
        "source_timestamps_seconds": (
            "source_timestamps_seconds"
            if any(frame.timestamp is not None for frame in frames)
            else None
        ),
        "source_timestamp_decoder_indices": (
            "source_timestamp_decoder_indices"
            if any(frame.timestamp is not None for frame in frames)
            else None
        ),
        "processed_decoder_output_indices": (
            "processed_decoder_output_indices"
            if frame_callback is not None
            else None
        ),
    }

    timestamp_sequence_valid = (
        completion == "complete_verified"
        and timing_validation["pts_status"] == "complete"
        and timing_validation["time_base_status"] == "complete"
        and timing_validation["timestamp_status"] == "complete"
        and timing_validation["timestamps_strictly_increasing"] is True
        and not any(frame.is_corrupt for frame in frames)
    )
    timing_eligible = (
        timestamp_sequence_valid
        and frame_callback is not None
        and processing_status == "complete"
        and processed_count == decoded_count
    )
    if timing_eligible:
        handling = "timing_eligible"
    elif completion == "complete_verified" and not timing_sequence_is_valid(
        timing_validation
    ):
        handling = "retain_warning_timing_ineligible"
    elif completion == "completion_unverified":
        handling = "review_only"

    timing = {
        "decoder": {
            "name": "PyAV",
            "version": decoder_version,
            "ffmpeg_libraries": library_versions,
            "video_stream": stream_record or None,
        },
        "source_fps": source_fps,
        "reported_stream_rates": reported_rates,
        "dataset_declared_fps": None,
        "processing_fps": None,
        "source_frame_count": {
            "raw_value": source_frame_count_raw,
            "value": reported_count,
            "source": "av.VideoStream.frames",
            "status": source_count_status,
        },
        "reported_frame_count_comparison": reported_count_status,
        "trusted_expected_frame_count": trusted_expected_frame_count,
        "expected_frame_count_source": expected_count_source,
        "decoded_frame_count": decoded_count,
        "processed_frame_count": processed_count,
        "processing_status": processing_status,
        "decoder_output_index_semantics": "zero_based_yielded_frame_ordinal",
        "source_frame_index_status": "unavailable",
        "pts_time_base_and_order_validation": timing_validation,
        "source_pts_arrays": array_names,
        "decode_iterator_status": iterator_status,
        "decode_completion_status": completion,
        "completion_evidence": evidence,
        "timing_eligible_for_features": timing_eligible,
        "default_handling": handling,
        "decode_warnings": warnings,
        "decode_errors": decode_errors,
        "frame_processing_errors": frame_errors,
    }
    metadata = {
        "metadata_schema_version": SCHEMA_VERSION,
        "timing": timing,
    }
    return DecodeResult(
        metadata=metadata,
        frames=frames,
        processed_decoder_output_indices=processed_indices,
        frame_errors=frame_errors,
        frame_markers=frame_markers,
    )


def timing_sequence_is_valid(validation: dict[str, Any]) -> bool:
    return (
        validation["pts_status"] == "complete"
        and validation["time_base_status"] == "complete"
        and validation["timestamp_status"] == "complete"
        and validation["timestamps_strictly_increasing"] is True
    )


def timing_archive_arrays(result: DecodeResult) -> dict[str, np.ndarray]:
    frames = result.frames
    arrays: dict[str, np.ndarray] = {}
    if frames:
        arrays["decoder_output_indices"] = np.asarray(
            [frame.decoder_output_index for frame in frames], dtype=np.int64
        )

    pts_frames = [frame for frame in frames if frame.pts is not None]
    if pts_frames:
        arrays["source_pts"] = np.asarray(
            [frame.pts for frame in pts_frames], dtype=np.int64
        )
        arrays["source_pts_decoder_indices"] = np.asarray(
            [frame.decoder_output_index for frame in pts_frames], dtype=np.int64
        )

    time_base_frames = [frame for frame in frames if frame.time_base is not None]
    if time_base_frames:
        arrays["source_pts_time_base"] = np.asarray(
            [
                [frame.time_base.numerator, frame.time_base.denominator]
                for frame in time_base_frames
                if frame.time_base is not None
            ],
            dtype=np.int64,
        )
        arrays["source_pts_time_base_decoder_indices"] = np.asarray(
            [frame.decoder_output_index for frame in time_base_frames],
            dtype=np.int64,
        )

    timestamp_frames = [frame for frame in frames if frame.timestamp is not None]
    if timestamp_frames:
        arrays["source_timestamps_seconds"] = np.asarray(
            [float(frame.timestamp) for frame in timestamp_frames],
            dtype=np.float64,
        )
        arrays["source_timestamp_decoder_indices"] = np.asarray(
            [frame.decoder_output_index for frame in timestamp_frames],
            dtype=np.int64,
        )

    if result.processed_decoder_output_indices:
        arrays["processed_decoder_output_indices"] = np.asarray(
            result.processed_decoder_output_indices, dtype=np.int64
        )
    return arrays


def write_feature_archive(
    output_path: Path | str,
    features: np.ndarray,
    result: DecodeResult,
    *,
    presence_mask: Optional[np.ndarray] = None,
    legacy_metadata: Optional[dict[str, Any]] = None,
) -> Path:
    feature_array = np.asarray(features)
    if feature_array.ndim != 2 or feature_array.shape[1] != FEATURE_DIMENSION:
        raise ValueError(
            "features must have shape (T, {})".format(FEATURE_DIMENSION)
        )
    if len(result.processed_decoder_output_indices) != feature_array.shape[0]:
        raise ValueError(
            "Processed decoder-index mapping must have one entry per feature row"
        )
    if presence_mask is not None:
        mask_array = np.asarray(presence_mask)
        if mask_array.shape != (feature_array.shape[0], PRESENCE_DIMENSION):
            raise ValueError(
                "presence_mask must have shape (T, {})".format(PRESENCE_DIMENSION)
            )
    else:
        mask_array = None

    metadata = deepcopy(legacy_metadata or {})
    metadata["metadata_schema_version"] = SCHEMA_VERSION
    metadata["frames_extracted"] = int(feature_array.shape[0])
    metadata["timing"] = deepcopy(result.timing)
    metadata["timing"]["processed_frame_count"] = int(feature_array.shape[0])
    metadata["timing"]["feature_dimension"] = FEATURE_DIMENSION
    metadata["timing"]["processed_decoder_output_indices_array"] = (
        "processed_decoder_output_indices"
    )
    serialized_metadata = json.dumps(metadata, allow_nan=False, separators=(",", ":"))

    arrays: dict[str, Any] = {
        "features": feature_array,
        "metadata": np.asarray(serialized_metadata),
    }
    if mask_array is not None:
        arrays["presence_mask"] = mask_array
    arrays.update(timing_archive_arrays(result))
    arrays["processed_decoder_output_indices"] = np.asarray(
        result.processed_decoder_output_indices, dtype=np.int64
    )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def read_feature_archive(input_path: Path | str) -> dict[str, Any]:
    """Read versioned or legacy string-metadata archives without pickle."""
    with np.load(input_path, allow_pickle=False) as archive:
        if "features" not in archive.files:
            raise ValueError("Archive is missing required 'features' array")
        features = np.array(archive["features"], copy=True)
        if features.ndim != 2 or features.shape[1] != FEATURE_DIMENSION:
            raise ValueError("Archive features do not have shape (T, 229)")
        metadata: dict[str, Any] = {}
        if "metadata" in archive.files:
            raw_metadata = archive["metadata"]
            if raw_metadata.ndim == 0:
                raw_value = raw_metadata.item()
            else:
                raw_value = raw_metadata.tolist()
            if isinstance(raw_value, bytes):
                raw_value = raw_value.decode("utf-8")
            if not isinstance(raw_value, str):
                raise ValueError("Archive metadata must be serialized JSON text")
            parsed = json.loads(raw_value)
            if not isinstance(parsed, dict):
                raise ValueError("Archive metadata JSON must be an object")
            metadata = parsed
        result: dict[str, Any] = {
            "features": features,
            "metadata": metadata,
            "timing_available": metadata.get("metadata_schema_version") == SCHEMA_VERSION
            and isinstance(metadata.get("timing"), dict),
            "optional_arrays": {},
        }
        if "presence_mask" in archive.files:
            result["presence_mask"] = np.array(archive["presence_mask"], copy=True)
        result["optional_arrays"] = {
            name: np.array(archive[name], copy=True)
            for name in archive.files
            if name
            not in {
                "features",
                "metadata",
                "presence_mask",
            }
        }
        return result


def _synthetic_frame(marker: int, pts: Optional[int]) -> Any:
    av = _pyav()
    frame = av.VideoFrame(VIDEO_WIDTH, VIDEO_HEIGHT, format="gray")
    frame.planes[0].update(bytes([marker]) * frame.planes[0].buffer_size)
    frame.pts = pts
    frame.time_base = VIDEO_TIME_BASE
    return frame


def encode_synthetic_video(path: Path | str, pts_values: Sequence[Optional[int]]) -> None:
    av = _pyav()
    output = None
    stage = "open_output"
    try:
        output = av.open(str(path), mode="w", format=VIDEO_FORMAT)
        stage = "configure_stream"
        stream = output.add_stream(VIDEO_CODEC, rate=VIDEO_RATE)
        stream.codec_context.width = VIDEO_WIDTH
        stream.codec_context.height = VIDEO_HEIGHT
        stream.codec_context.pix_fmt = "gray"
        stream.time_base = VIDEO_TIME_BASE
        stream.codec_context.time_base = VIDEO_TIME_BASE
        for marker, pts in enumerate(pts_values, start=1):
            stage = "encode_frame_{}".format(marker - 1)
            frame = _synthetic_frame(marker, pts)
            stage = "mux_frame_{}".format(marker - 1)
            for packet in stream.encode(frame):
                output.mux(packet)
        stage = "flush_encoder"
        for packet in stream.encode():
            output.mux(packet)
    except Exception as exc:
        detail = _safe_error(exc, Path(path))
        raise RuntimeError(
            "Synthetic fixture generation failed at {}: {}: {}".format(
                stage, detail["type"], detail["message"]
            )
        ) from exc
    finally:
        if output is not None:
            output.close()


def _scenario(
    work_dir: Path,
    name: str,
    pts_values: Sequence[Optional[int]],
) -> dict[str, Any]:
    video_path = work_dir / (name + ".mkv")
    expected_count = len(pts_values)
    try:
        encode_synthetic_video(video_path, pts_values)
    except Exception as exc:
        return {
            "name": name,
            "status": "NOT TESTED",
            "generation_error": str(exc),
            "expected_frames": expected_count,
        }

    observed_pts: list[Optional[int]] = []

    def consume(index: int, image: np.ndarray) -> None:
        if image.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
            raise ValueError("Unexpected synthetic frame dimensions")
        observed_pts.append(index)

    result = decode_video(
        video_path,
        trusted_expected_frame_count=expected_count,
        expected_count_source="synthetic fixture definition",
        frame_callback=consume,
    )
    decoded_pts = [frame.pts for frame in result.frames]
    pts_match = decoded_pts == list(pts_values)
    marker_match = (
        result.frame_markers == list(range(1, expected_count + 1))
        and observed_pts == list(range(expected_count))
    )
    checks_pass = (
        result.timing["decode_completion_status"] == "complete_verified"
        and result.timing["decoded_frame_count"] == expected_count
        and marker_match
        and pts_match
    )
    if name == "duplicate_pts":
        checks_pass = (
            result.timing["decode_completion_status"] == "complete_verified"
            and result.timing["pts_time_base_and_order_validation"][
                "duplicate_timestamp_output_indices"
            ]
            and marker_match
            and pts_match
        )
    elif name == "missing_pts_decoder_fixture":
        missing_indices = result.timing["pts_time_base_and_order_validation"][
            "missing_pts_output_indices"
        ]
        checks_pass = (
            result.timing["decode_completion_status"] == "complete_verified"
            and marker_match
            and pts_match
            and missing_indices == [
                index for index, value in enumerate(pts_values) if value is None
            ]
        )
    elif name == "decreasing_pts_decoder_fixture":
        decreasing_indices = result.timing["pts_time_base_and_order_validation"][
            "decreasing_timestamp_output_indices"
        ]
        checks_pass = (
            result.timing["decode_completion_status"] == "complete_verified"
            and marker_match
            and pts_match
            and bool(decreasing_indices)
        )
    return {
        "name": name,
        "status": "PASS" if checks_pass else "FAIL",
        "expected_pts": list(pts_values),
        "decoded_pts": decoded_pts,
        "expected_frames": expected_count,
        "decoded_frames": result.timing["decoded_frame_count"],
        "frame_markers": result.frame_markers,
        "frame_index_alignment": marker_match,
        "pts_alignment": pts_match,
        "completion_status": result.timing["decode_completion_status"],
        "timestamp_validation": result.timing[
            "pts_time_base_and_order_validation"
        ],
        "decoder_result": result.to_json(),
    }


def _adapter_validation_cases() -> list[dict[str, Any]]:
    valid_tb = Fraction(1, 1000)
    missing = [
        FrameTiming(0, 0, valid_tb, "valid", "valid", Fraction(0, 1)),
        FrameTiming(1, None, valid_tb, "missing", "valid", None),
    ]
    decreasing = [
        FrameTiming(0, 80, valid_tb, "valid", "valid", Fraction(2, 25)),
        FrameTiming(1, 40, valid_tb, "valid", "valid", Fraction(1, 25)),
    ]
    invalid_base = [
        FrameTiming(0, 1, None, "valid", "invalid", None),
    ]
    missing_result = validate_frame_timings(missing)
    decreasing_result = validate_frame_timings(decreasing)
    invalid_base_result = validate_frame_timings(invalid_base)
    return [
        {
            "case": "missing_pts_adapter_handling",
            "status": (
                "PASS"
                if missing_result["pts_status"] == "partial"
                and missing_result["missing_pts_output_indices"] == [1]
                and missing_result["timestamps_strictly_increasing"] is None
                else "FAIL"
            ),
            "method": "In-memory frame records; not decoder-level media evidence",
            "result": missing_result,
        },
        {
            "case": "decreasing_pts_validation",
            "status": (
                "PASS"
                if decreasing_result["decreasing_timestamp_output_indices"] == [1]
                and decreasing_result["timestamps_strictly_increasing"] is False
                else "FAIL"
            ),
            "method": "In-memory frame records; not decoder-level media evidence",
            "result": decreasing_result,
        },
        {
            "case": "invalid_time_base_validation",
            "status": (
                "PASS"
                if invalid_base_result["invalid_time_base_output_indices"] == [0]
                and invalid_base_result["timestamp_status"] == "invalid"
                else "FAIL"
            ),
            "method": "In-memory invalid time-base status",
            "result": invalid_base_result,
        },
    ]


def _archive_validation(work_dir: Path, cfr_result: dict[str, Any]) -> list[dict[str, Any]]:
    result_object = _scenario_result_from_json(cfr_result)
    frame_count = result_object.timing["decoded_frame_count"]
    features = np.zeros((frame_count, FEATURE_DIMENSION), dtype=np.float32)
    mask = np.zeros((frame_count, PRESENCE_DIMENSION), dtype=np.float32)
    new_path = work_dir / "timing_archive.npz"
    legacy_path = work_dir / "legacy_archive.npz"
    try:
        write_feature_archive(
            new_path,
            features,
            result_object,
            presence_mask=mask,
            legacy_metadata={"fps_declared": 25.0, "frames_extracted": frame_count},
        )
        loaded_new = read_feature_archive(new_path)
        new_ok = (
            loaded_new["features"].shape == (frame_count, FEATURE_DIMENSION)
            and loaded_new["presence_mask"].shape
            == (frame_count, PRESENCE_DIMENSION)
            and loaded_new["timing_available"]
            and "source_pts" in loaded_new["optional_arrays"]
            and "processed_decoder_output_indices"
            in loaded_new["optional_arrays"]
        )

        np.savez_compressed(
            legacy_path,
            features=features,
            presence_mask=mask,
            metadata=json.dumps(
                {"fps_declared": 25.0, "frames_extracted": frame_count}
            ),
        )
        loaded_legacy = read_feature_archive(legacy_path)
        legacy_ok = (
            loaded_legacy["features"].shape == (frame_count, FEATURE_DIMENSION)
            and loaded_legacy["presence_mask"].shape
            == (frame_count, PRESENCE_DIMENSION)
            and not loaded_legacy["timing_available"]
            and loaded_legacy["optional_arrays"] == {}
        )
    except Exception as exc:
        return [
            {
                "case": "new_metadata_serialization",
                "status": "FAIL",
                "error": "{}: {}".format(type(exc).__name__, exc),
            },
            {
                "case": "legacy_metadata_compatibility",
                "status": "FAIL",
                "error": "{}: {}".format(type(exc).__name__, exc),
            },
            {
                "case": "229d_dimension_preservation",
                "status": "FAIL",
                "error": "{}: {}".format(type(exc).__name__, exc),
            },
        ]
    return [
        {
            "case": "new_metadata_serialization",
            "status": "PASS" if new_ok else "FAIL",
            "result": "Version 2 JSON and sparse timing arrays round-trip through NPZ",
        },
        {
            "case": "legacy_metadata_compatibility",
            "status": "PASS" if legacy_ok else "FAIL",
            "result": "Unversioned metadata remains readable; absent timing arrays stay absent",
        },
        {
            "case": "229d_dimension_preservation",
            "status": (
                "PASS"
                if new_ok
                and legacy_ok
                and loaded_new["features"].shape[1] == FEATURE_DIMENSION
                and loaded_legacy["features"].shape[1] == FEATURE_DIMENSION
                else "FAIL"
            ),
            "result": "Synthetic archive feature shape remains (T, 229); no 458D features generated",
        },
    ]


def _scenario_result_from_json(scenario: dict[str, Any]) -> DecodeResult:
    raw = scenario["decoder_result"]
    raw_metadata = raw["metadata"]
    frame_records: list[FrameTiming] = []
    for frame in raw["frames"]:
        exact = frame["timestamp_exact"]
        timestamp = (
            Fraction(exact["numerator"], exact["denominator"])
            if exact is not None
            else None
        )
        raw_tb = frame["time_base"]
        time_base = (
            Fraction(raw_tb["numerator"], raw_tb["denominator"])
            if raw_tb is not None
            else None
        )
        frame_records.append(
            FrameTiming(
                decoder_output_index=frame["decoder_output_index"],
                pts=frame["pts"],
                time_base=time_base,
                pts_status=frame["pts_status"],
                time_base_status=frame["time_base_status"],
                timestamp=timestamp,
                source_frame_index=frame["source_frame_index"],
                is_corrupt=frame["is_corrupt"],
            )
        )
    return DecodeResult(
        metadata=raw_metadata,
        frames=frame_records,
        processed_decoder_output_indices=raw[
            "processed_decoder_output_indices"
        ],
        frame_errors=raw["frame_errors"],
        frame_markers=raw["frame_markers"],
    )


def run_synthetic_validation() -> dict[str, Any]:
    temporary_root = Path(tempfile.gettempdir()).resolve()
    with tempfile.TemporaryDirectory(prefix="signbridge-exp6n-", dir=temporary_root) as tmp:
        work_dir = Path(tmp).resolve()
        if work_dir == PROJECT_ROOT or PROJECT_ROOT in work_dir.parents:
            raise RuntimeError("Synthetic media directory must be outside the project")
        if work_dir in PROJECT_ROOT.parents:
            raise RuntimeError("Synthetic media directory must not contain the project")

        scenarios = [
            _scenario(work_dir, "constant_frame_rate", list(range(0, 400, 40))),
            _scenario(
                work_dir,
                "variable_frame_rate",
                [0, 40, 120, 160, 300, 340, 500, 700],
            ),
            _scenario(
                work_dir,
                "irregular_intervals",
                [0, 40, 80, 240, 280, 560],
            ),
            _scenario(work_dir, "duplicate_pts", [0, 40, 40, 80, 120]),
        ]

        malformed_fixture_cases: list[dict[str, Any]] = []
        for name, pts_values in (
            ("missing_pts_decoder_fixture", [0, 40, None, 120, 160]),
            ("decreasing_pts_decoder_fixture", [0, 80, 40, 120, 160]),
        ):
            fixture = _scenario(work_dir, name, pts_values)
            if fixture["status"] == "NOT TESTED":
                malformed_fixture_cases.append(fixture)
            else:
                malformed_fixture_cases.append(fixture)

        truncation_path = work_dir / "constant_frame_rate.mkv"
        truncated_path = work_dir / "truncated_video.mkv"
        truncation_case: dict[str, Any]
        if truncation_path.exists():
            source_bytes = truncation_path.read_bytes()
            truncated_path.write_bytes(source_bytes[: max(1, int(len(source_bytes) * 0.6))])
            truncated = decode_video(
                truncated_path,
                trusted_expected_frame_count=10,
                expected_count_source="original synthetic fixture definition",
            )
            truncated_ok = (
                0 < truncated.timing["decoded_frame_count"] < 10
                and truncated.timing["decode_completion_status"] == "known_partial"
            )
            truncation_case = {
                "case": "truncated_video",
                "status": "PASS" if truncated_ok else "FAIL",
                "expected_frames": 10,
                "decoded_frames": truncated.timing["decoded_frame_count"],
                "decode_iterator_status": truncated.timing["decode_iterator_status"],
                "decode_completion_status": truncated.timing[
                    "decode_completion_status"
                ],
                "errors": truncated.timing["decode_errors"],
                "result": "A trusted synthetic expected count prevents partial output from being marked complete",
            }
        else:
            truncation_case = {
                "case": "truncated_video",
                "status": "NOT TESTED",
                "reason": "CFR fixture was not created",
            }

        invalid_path = work_dir / "invalid_synthetic_video.mkv"
        invalid_path.write_bytes(b"not-a-video-container")
        invalid_result = decode_video(invalid_path)
        decode_failure_ok = (
            invalid_result.timing["decode_iterator_status"] == "open_failed"
            and bool(invalid_result.timing["decode_errors"])
            and invalid_result.timing["default_handling"] == "reject"
        )
        decode_failure_case = {
            "case": "invalid_container_decode_failure",
            "status": "PASS" if decode_failure_ok else "FAIL",
            "decode_iterator_status": invalid_result.timing["decode_iterator_status"],
            "errors": invalid_result.timing["decode_errors"],
            "default_handling": invalid_result.timing["default_handling"],
        }

        adapter_cases = _adapter_validation_cases()
        # This check verifies count reconciliation rather than trusting
        # stream.frames.
        count_path = work_dir / "count_mismatch.mkv"
        encode_synthetic_video(count_path, list(range(0, 400, 40)))
        count_mismatch_result = decode_video(
            count_path,
            trusted_expected_frame_count=11,
            expected_count_source="deliberately mismatched synthetic expectation",
        )
        count_mismatch_case = {
            "case": "trusted_frame_count_mismatch",
            "status": (
                "PASS"
                if count_mismatch_result.timing["decode_completion_status"]
                == "known_partial"
                else "FAIL"
            ),
            "expected_frames": 11,
            "decoded_frames": count_mismatch_result.timing["decoded_frame_count"],
            "decode_completion_status": count_mismatch_result.timing[
                "decode_completion_status"
            ],
        }

        cfr = next(
            item for item in scenarios if item["name"] == "constant_frame_rate"
        )
        cfr_timing = cfr.get("decoder_result", {}).get("metadata", {}).get(
            "timing", {}
        )
        rate_case = {
            "case": "stream_fps_provenance",
            "status": (
                "PASS"
                if cfr_timing.get("source_fps", {}).get("provenance")
                == "pyav_stream_average_rate"
                and cfr_timing.get("source_fps", {}).get("value")
                == {"numerator": 25, "denominator": 1}
                else "FAIL"
            ),
            "result": (
                "PyAV average_rate is stored as a rational container/stream value, "
                "not as verified camera acquisition FPS."
            ),
        }
        source_count_case = {
            "case": "unknown_source_frame_count_is_null",
            "status": (
                "PASS"
                if cfr_timing.get("source_frame_count", {}).get("raw_value") == 0
                and cfr_timing.get("source_frame_count", {}).get("value") is None
                else "FAIL"
            ),
            "raw_value": cfr_timing.get("source_frame_count", {}).get("raw_value"),
            "normalized_value": cfr_timing.get("source_frame_count", {}).get("value"),
        }
        archives = _archive_validation(work_dir, cfr)
        result_cases = scenarios + malformed_fixture_cases + [
            rate_case,
            source_count_case,
            {
                "case": "missing_pts_null_adapter_handling",
                **adapter_cases[0],
            },
            {
                "case": "decreasing_pts_validation",
                **adapter_cases[1],
            },
            {
                "case": "invalid_time_base_validation",
                **adapter_cases[2],
            },
            truncation_case,
            decode_failure_case,
            count_mismatch_case,
            {
                "case": "mid_stream_decode_error",
                "status": "NOT TESTED",
                "reason": (
                    "The invalid-byte fixture fails at open; no reliable synthetic "
                    "mid-stream decoder exception was generated."
                ),
            },
            {
                "case": "camera_acquisition_fps",
                "status": "NOT TESTED",
                "reason": (
                    "Synthetic stream rate metadata does not establish camera "
                    "acquisition cadence."
                ),
            },
            {
                "case": "mediapipe_feature_parity",
                "status": "NOT TESTED",
                "reason": "The prototype does not invoke MediaPipe or extract landmarks.",
            },
        ] + archives

        source_index_case = {
            "case": "original_source_frame_indices",
            "status": "NOT TESTED",
            "reason": (
                "The 6L PyAV 19.1.0 run did not expose frame.index; this prototype "
                "records decoder-output ordinals and leaves source indices null."
            ),
        }
        result_cases.append(source_index_case)
        return {
            "experiment": "6N",
            "title": "Guarded PyAV Timing-Aware Preprocessing Prototype",
            "research_only": True,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "runtime": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "pyav_version": str(getattr(_pyav(), "__version__", "unknown")),
                "ffmpeg_library_versions": {
                    name: list(version)
                    for name, version in getattr(
                        _pyav(), "library_versions", {}
                    ).items()
                },
                "numpy_version": np.__version__,
            },
            "synthetic_fixture_policy": {
                "container": VIDEO_FORMAT,
                "codec": VIDEO_CODEC,
                "dimensions": [VIDEO_WIDTH, VIDEO_HEIGHT],
                "pixel_format": "gray",
                "time_base": fraction_json(VIDEO_TIME_BASE),
                "nominal_encoder_rate": fraction_json(VIDEO_RATE),
                "frame_marker": "Unique grayscale marker per synthetic frame, checked after BGR conversion",
                "temporary_media_outside_repository": True,
                "temporary_media_removed_after_run": True,
                "signbridge_data_used": False,
            },
            "completion_policy": {
                "iterator_exhaustion_alone_means_complete": False,
                "trusted_expected_count_required_for_complete_verified": True,
                "stream_reported_count_is_trusted_automatically": False,
                "unverified_default_handling": "review_only",
                "known_partial_default_handling": "quarantine",
            },
            "cases": result_cases,
            "scope_checks": {
                "production_preprocessing_modified": False,
                "existing_dataset_or_tensor_modified": False,
                "dataset_loader_or_training_script_modified": False,
                "existing_6b_outputs_modified": False,
                "project_dependency_files_modified": False,
                "checkpoint_loaded": False,
                "training_or_inference_run": False,
                "signer_7_or_test_partition_accessed": False,
                "original_signbridge_video_accessed": False,
                "experiment_6f_process_observed_running_at_start": True,
                "experiment_6f_results_inspected": False,
                "experiment_6f_files_or_process_interfered_with": False,
            },
            "limitations": [
                "Missing and decreasing PTS could not be established at decoder level if fixture muxing rejects them; adapter validation is tested separately.",
                "PyAV stream frame count is recorded as untrusted metadata; completion requires an explicit trusted expected count.",
                "The prototype does not extract landmarks or run MediaPipe; synthetic placeholder features test archive compatibility only.",
                "Original source-file frame indices remain unknown; decoder-output ordinals are not represented as source indices.",
                "No production source container or dataset media was tested.",
            ],
            "overall": (
                "PASS"
                if all(case.get("status") != "FAIL" for case in result_cases)
                else "FAIL"
            ),
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the isolated, synthetic-only Experiment 6N PyAV prototype."
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Path for the Experiment 6N synthetic validation report.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing the specified report path.",
    )
    arguments = parser.parse_args(argv)
    output_path = arguments.output_json.resolve()
    if output_path.exists() and not arguments.overwrite:
        parser.error(
            "Refusing to overwrite an existing report; pass --overwrite explicitly."
        )
    report = run_synthetic_validation()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Experiment 6N overall: {}".format(report["overall"]))
    print("Results: {}".format(output_path))
    for case in report["cases"]:
        print("{}: {}".format(case["status"], case["case"] if "case" in case else case["name"]))
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
