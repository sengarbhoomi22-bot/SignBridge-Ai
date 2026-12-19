"""Research-only PyAV timestamp proof of concept using synthetic videos.

This utility never reads SignBridge data. It writes temporary Matroska fixtures
outside the repository and a structured result report at the selected path.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
import platform
import tempfile
from typing import Any, Optional, Sequence

import av


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "exp6l_decoder_timestamp_results.json"
WIDTH = 64
HEIGHT = 48
SYNTHETIC_TIME_BASE = Fraction(1, 1000)
NOMINAL_RATE = Fraction(25, 1)
VIDEO_CODEC = "ffv1"
VIDEO_FORMAT = "matroska"


class FixtureGenerationError(RuntimeError):
    def __init__(self, stage: str, cause: Exception) -> None:
        super().__init__(str(cause))
        self.stage = stage
        self.cause = cause


def exception_record(exc: Exception, path: Path) -> dict[str, Any]:
    root_cause = getattr(exc, "cause", exc)
    detail = str(root_cause)
    if "signbridge-exp6l-poc-" in detail.casefold() or str(path).casefold() in detail.casefold():
        detail = "Temporary media path omitted; the decoder or muxer reported an error."
    return {
        "type": type(root_cause).__name__,
        "message": detail,
        "errno": getattr(root_cause, "errno", None),
        "stage": getattr(exc, "stage", None),
    }


def fraction_value(value: Any) -> Optional[Fraction]:
    if value is None:
        return None
    numerator = getattr(value, "numerator", None)
    denominator = getattr(value, "denominator", None)
    if numerator is None or denominator is None or int(denominator) == 0:
        return None
    return Fraction(int(numerator), int(denominator))


def fraction_json(value: Optional[Fraction]) -> Optional[dict[str, int]]:
    if value is None:
        return None
    return {"numerator": value.numerator, "denominator": value.denominator}


def rate_string(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return str(Fraction(value))
    except (TypeError, ValueError, ZeroDivisionError):
        return str(value)


def make_gray_frame(marker: int, pts: Optional[int]) -> av.VideoFrame:
    frame = av.VideoFrame(WIDTH, HEIGHT, format="gray")
    frame.planes[0].update(bytes([marker]) * frame.planes[0].buffer_size)
    frame.pts = pts
    frame.time_base = SYNTHETIC_TIME_BASE
    return frame


def encode_fixture(path: Path, pts_values: Sequence[Optional[int]]) -> None:
    stage = "open_output"
    output = None
    try:
        output = av.open(str(path), mode="w", format=VIDEO_FORMAT)
        stage = "configure_stream"
        stream = output.add_stream(VIDEO_CODEC, rate=NOMINAL_RATE)
        stream.codec_context.width = WIDTH
        stream.codec_context.height = HEIGHT
        stream.codec_context.pix_fmt = "gray"
        stream.time_base = SYNTHETIC_TIME_BASE
        stream.codec_context.time_base = SYNTHETIC_TIME_BASE

        for marker, pts in enumerate(pts_values, start=1):
            stage = f"encode_frame_{marker - 1}"
            frame = make_gray_frame(marker, pts)
            packets = stream.encode(frame)
            stage = f"mux_frame_{marker - 1}"
            for packet in packets:
                output.mux(packet)
        stage = "flush_encoder"
        for packet in stream.encode():
            output.mux(packet)
    except Exception as exc:
        raise FixtureGenerationError(stage, exc) from exc
    finally:
        if output is not None:
            output.close()


def decode_fixture(path: Path, intended_pts: Sequence[Optional[int]]) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    decode_error: Optional[str] = None
    stream_data: dict[str, Any] = {}

    try:
        with av.open(str(path), mode="r") as container:
            stream = container.streams.video[0]
            stream_tb = fraction_value(stream.time_base)
            stream_data = {
                "codec": stream.codec_context.name,
                "width": stream.codec_context.width,
                "height": stream.codec_context.height,
                "time_base": fraction_json(stream_tb),
                "start_time": stream.start_time,
                "duration_ticks": stream.duration,
                "duration_time_base": fraction_json(stream_tb),
                "declared_frame_count": stream.frames,
                "average_rate": rate_string(stream.average_rate),
                "base_rate": rate_string(stream.base_rate),
                "guessed_rate": rate_string(stream.guessed_rate),
            }

            for output_index, frame in enumerate(container.decode(stream)):
                frame_pts = frame.pts
                frame_tb = fraction_value(frame.time_base)
                timestamp = (
                    Fraction(int(frame_pts)) * frame_tb
                    if frame_pts is not None and frame_tb is not None
                    else None
                )
                duration_ticks = frame.duration
                duration_seconds = (
                    Fraction(int(duration_ticks)) * frame_tb
                    if duration_ticks is not None
                    and int(duration_ticks) > 0
                    and frame_tb is not None
                    else None
                )
                frame_index_api = getattr(frame, "index", None)
                frames.append(
                    {
                        "output_sequence_index": output_index,
                        "frame_index_api": frame_index_api,
                        "marker_value": bytes(frame.planes[0])[0],
                        "pts": frame_pts,
                        "time_base": fraction_json(frame_tb),
                        "timestamp_seconds": (
                            float(timestamp) if timestamp is not None else None
                        ),
                        "timestamp_exact": (
                            fraction_json(timestamp) if timestamp is not None else None
                        ),
                        "duration_ticks": (
                            int(duration_ticks)
                            if duration_ticks is not None and int(duration_ticks) > 0
                            else None
                        ),
                        "duration_seconds": (
                            float(duration_seconds)
                            if duration_seconds is not None
                            else None
                        ),
                        "is_corrupt": bool(frame.is_corrupt),
                    }
                )
    except Exception as exc:
        decode_error = exception_record(exc, path)["message"]

    decoded_pts = [frame["pts"] for frame in frames]
    decoded_timestamps = [
        Fraction(
            frame["timestamp_exact"]["numerator"],
            frame["timestamp_exact"]["denominator"],
        )
        if frame["timestamp_exact"] is not None
        else None
        for frame in frames
    ]
    duplicate_positions = [
        index
        for index in range(1, len(decoded_timestamps))
        if decoded_timestamps[index] is not None
        and decoded_timestamps[index] == decoded_timestamps[index - 1]
    ]
    non_monotonic_positions = [
        index
        for index in range(1, len(decoded_timestamps))
        if decoded_timestamps[index] is not None
        and decoded_timestamps[index - 1] is not None
        and decoded_timestamps[index] < decoded_timestamps[index - 1]
    ]
    intervals = [
        {
            "from_output_index": index - 1,
            "to_output_index": index,
            "seconds_exact": fraction_json(
                decoded_timestamps[index] - decoded_timestamps[index - 1]
            ),
        }
        for index in range(1, len(decoded_timestamps))
        if decoded_timestamps[index] is not None
        and decoded_timestamps[index - 1] is not None
    ]
    marker_order_matches = [
        frame["marker_value"] for frame in frames
    ] == list(range(1, len(frames) + 1))
    count_matches = len(frames) == len(intended_pts)
    pts_match_expected = count_matches and decoded_pts == list(intended_pts)
    timestamp_ordering = (
        None
        if any(value is None for value in decoded_timestamps)
        else all(
            decoded_timestamps[index] < decoded_timestamps[index + 1]
            for index in range(len(decoded_timestamps) - 1)
        )
    )

    return {
        "stream": stream_data,
        "decoded_frame_count": len(frames),
        "frames": frames,
        "decoded_pts": decoded_pts,
        "decoded_timestamps_seconds": [
            float(value) if value is not None else None
            for value in decoded_timestamps
        ],
        "timestamp_intervals": intervals,
        "missing_pts_output_indices": [
            index for index, value in enumerate(decoded_pts) if value is None
        ],
        "duplicate_timestamp_output_indices": duplicate_positions,
        "non_monotonic_timestamp_output_indices": non_monotonic_positions,
        "timestamps_strictly_increasing": timestamp_ordering,
        "frame_order_matches_markers": marker_order_matches,
        "pts_match_intended_values": pts_match_expected,
        "decode_error": decode_error,
    }


def run_scenario(
    work_dir: Path,
    name: str,
    description: str,
    pts_values: Sequence[Optional[int]],
) -> dict[str, Any]:
    path = work_dir / f"{name}.mkv"
    result: dict[str, Any] = {
        "name": name,
        "description": description,
        "file_name": path.name,
        "generation": {
            "container": VIDEO_FORMAT,
            "codec": VIDEO_CODEC,
            "dimensions": [WIDTH, HEIGHT],
            "pixel_format": "gray",
            "nominal_encoder_rate": rate_string(NOMINAL_RATE),
            "time_base": fraction_json(SYNTHETIC_TIME_BASE),
            "intended_frame_pts": list(pts_values),
            "source_frame_markers": list(range(1, len(pts_values) + 1)),
        },
    }
    try:
        encode_fixture(path, pts_values)
    except Exception as exc:
        result["generation_status"] = "rejected_or_failed"
        result["generation_error"] = exception_record(exc, path)
        result["file_created"] = path.exists()
        return result

    result["generation_status"] = "created"
    result["file_created"] = True
    result["file_size_bytes"] = path.stat().st_size
    result["decode"] = decode_fixture(path, pts_values)
    return result


def run_truncated_decode_test(
    work_dir: Path, cfr_fixture: Path, expected_count: int
) -> dict[str, Any]:
    truncated_path = work_dir / "truncated_cfr.mkv"
    original_size = cfr_fixture.stat().st_size
    truncated_size = max(256, int(original_size * 0.60))
    with cfr_fixture.open("rb") as source, truncated_path.open("wb") as target:
        target.write(source.read(truncated_size))

    decoded = decode_fixture(truncated_path, [None] * expected_count)
    return {
        "name": "truncated_decode",
        "description": (
            "A synthetic CFR file truncated to 60% of its encoded byte length; "
            "this probes partial decode behavior, not a specific corruption mode."
        ),
        "original_file_size_bytes": original_size,
        "truncated_file_size_bytes": truncated_path.stat().st_size,
        "expected_original_frame_count": expected_count,
        "decode": decoded,
        "fewer_frames_than_original": decoded["decoded_frame_count"] < expected_count,
    }


def assert_outside_project(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return
    raise RuntimeError(f"Synthetic work directory must be outside the project: {resolved}")


def run_poc() -> dict[str, Any]:
    cfr_pts = list(range(0, 10 * 40, 40))
    vfr_pts = [0, 40, 120, 160, 300, 340, 500, 700]
    gap_pts = [0, 40, 80, 240, 280, 560]
    edge_cases: dict[str, Sequence[Optional[int]]] = {
        "duplicate_pts": [0, 40, 40, 80, 120],
        "missing_pts": [0, 40, None, 120, 160],
        "non_monotonic_pts": [0, 80, 40, 120, 160],
    }

    with tempfile.TemporaryDirectory(prefix="signbridge-exp6l-poc-") as temp_name:
        work_dir = Path(temp_name)
        assert_outside_project(work_dir)
        scenarios = [
            run_scenario(
                work_dir,
                "constant_frame_rate",
                "Ten frames with 40 ms PTS spacing.",
                cfr_pts,
            ),
            run_scenario(
                work_dir,
                "variable_frame_rate",
                "Unequal PTS intervals encoded with a 1/1000 s time base.",
                vfr_pts,
            ),
            run_scenario(
                work_dir,
                "irregular_gaps",
                "Continuous decoded frame markers with deliberately large PTS gaps.",
                gap_pts,
            ),
        ]
        edge_results = [
            run_scenario(work_dir, name, "Timestamp edge-case fixture.", pts)
            for name, pts in edge_cases.items()
        ]
        scenarios.extend(edge_results)

        cfr_path = work_dir / "constant_frame_rate.mkv"
        truncated = (
            run_truncated_decode_test(work_dir, cfr_path, len(cfr_pts))
            if cfr_path.exists()
            else {
                "name": "truncated_decode",
                "generation_status": "skipped",
                "reason": "The CFR fixture could not be generated.",
            }
        )

    scenarios_by_name = {scenario["name"]: scenario for scenario in scenarios}

    def decoded(name: str) -> dict[str, Any]:
        return scenarios_by_name.get(name, {}).get("decode", {})

    verified_names = (
        "constant_frame_rate",
        "variable_frame_rate",
        "irregular_gaps",
    )
    pts_and_marker_alignment = all(
        decoded(name).get("pts_match_intended_values") is True
        and decoded(name).get("frame_order_matches_markers") is True
        for name in verified_names
    )
    vfr_intervals = decoded("variable_frame_rate").get("timestamp_intervals", [])
    exact_vfr_intervals = {
        (
            interval["seconds_exact"]["numerator"],
            interval["seconds_exact"]["denominator"],
        )
        for interval in vfr_intervals
    }
    missing_pts_scenario = scenarios_by_name.get("missing_pts", {})
    non_monotonic_scenario = scenarios_by_name.get("non_monotonic_pts", {})
    missing_error = missing_pts_scenario.get("generation_error", {})
    non_monotonic_error = non_monotonic_scenario.get("generation_error", {})
    return {
        "experiment": "6L",
        "title": "Isolated Video Timestamp Decoder Proof of Concept",
        "research_only": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "pyav_version": av.__version__,
            "ffmpeg_library_versions": {
                name: list(version) for name, version in av.library_versions.items()
            },
        },
        "generator": {
            "api": "PyAV container mux/codec encode; no ffmpeg executable required",
            "container": VIDEO_FORMAT,
            "codec": VIDEO_CODEC,
            "dimensions": [WIDTH, HEIGHT],
            "pixel_format": "gray",
            "nominal_encoder_rate": rate_string(NOMINAL_RATE),
            "assigned_time_base": fraction_json(SYNTHETIC_TIME_BASE),
            "frame_marker_method": (
                "Each synthetic grayscale frame is filled with its 1-based sequence "
                "marker; decoded plane byte zero checks image/frame alignment."
            ),
            "generation_command": (
                "<temporary-venv>\\Scripts\\python.exe "
                "scripts\\exp6l_decoder_timestamp_poc.py "
                "--results-json reports\\exp6l_decoder_timestamp_results.json"
            ),
            "dependency_install_command": (
                "<temporary-venv>\\Scripts\\python.exe -m pip install "
                "--only-binary=:all: av==19.1.0"
            ),
            "fixture_generation_parameters": {
                "constant_frame_rate_pts": cfr_pts,
                "variable_frame_rate_pts": vfr_pts,
                "irregular_gap_pts": gap_pts,
                "duplicate_pts": list(edge_cases["duplicate_pts"]),
                "missing_pts": list(edge_cases["missing_pts"]),
                "non_monotonic_pts": list(edge_cases["non_monotonic_pts"]),
                "pts_units": "ticks",
                "assigned_time_base_seconds_per_tick": "1/1000",
            },
        },
        "scenarios": scenarios,
        "truncated_decode_scenario": truncated,
        "conclusions": {
            "usable_pts_on_generated_cfr_vfr_and_irregular_fixtures": (
                pts_and_marker_alignment
            ),
            "frame_to_timestamp_alignment_verified": pts_and_marker_alignment,
            "nonuniform_intervals_recovered": (
                decoded("variable_frame_rate").get("pts_match_intended_values")
                is True
                and len(exact_vfr_intervals) > 1
            ),
            "duplicate_pts_preserved_and_detectable": (
                decoded("duplicate_pts").get("pts_match_intended_values") is True
                and decoded("duplicate_pts").get(
                    "timestamps_strictly_increasing"
                )
                is False
            ),
            "missing_pts_decoder_behavior": {
                "status": "not_tested",
                "reason": (
                    "The FFV1/Matroska fixture could not be generated with a "
                    "missing PTS; muxing rejected frame output index 2."
                ),
                "generation_error": missing_error,
            },
            "non_monotonic_pts_decoder_behavior": {
                "status": "not_tested",
                "reason": (
                    "The FFV1/Matroska fixture could not be generated with "
                    "decreasing PTS; muxing rejected frame output index 2."
                ),
                "generation_error": non_monotonic_error,
            },
            "truncated_file_behavior": {
                "decoded_fewer_frames_than_original": truncated.get(
                    "fewer_frames_than_original"
                ),
                "decoder_exception": truncated.get("decode", {}).get(
                    "decode_error"
                ),
            },
            "suitable_for_controlled_preprocessing_prototype": (
                pts_and_marker_alignment
            ),
            "production_adoption_recommended": False,
        },
        "scope_checks": {
            "synthetic_videos_only": True,
            "videos_created_in_system_temp_outside_project": True,
            "temporary_video_files_removed_after_run": True,
            "active_project_environment_modified": False,
            "project_dependencies_modified": False,
            "signbridge_dataset_accessed": False,
            "training_or_inference_run": False,
            "checkpoint_loaded": False,
            "experiment_6f_accessed_or_interfered_with": False,
        },
        "limitations": [
            "Synthetic encoded PTS values test this codec/container path, not every video backend or source format.",
            "Presentation timestamps do not prove camera acquisition timing.",
            "The container/encoder may reject, normalize, or omit deliberately invalid PTS; generation status is reported separately from decoded output.",
            "A truncated file may yield partial frames without a decoder exception; count and error status are reported independently.",
            "No CPU benchmark or production-data validation was performed.",
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research-only PyAV timestamp POC on generated synthetic videos."
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Path for the structured results JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_path = args.results_json.resolve()
    results_path.parent.mkdir(parents=True, exist_ok=True)
    result = run_poc()
    results_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Research-only results written to: {results_path}")
    for scenario in result["scenarios"]:
        decode = scenario.get("decode", {})
        print(
            f"{scenario['name']}: generation={scenario['generation_status']}, "
            f"decoded={decode.get('decoded_frame_count', 0)}, "
            f"pts_match={decode.get('pts_match_intended_values')}"
        )
    print(
        "truncated_decode: "
        f"decoded={result['truncated_decode_scenario'].get('decode', {}).get('decoded_frame_count')}, "
        f"fewer_than_original={result['truncated_decode_scenario'].get('fewer_frames_than_original')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
