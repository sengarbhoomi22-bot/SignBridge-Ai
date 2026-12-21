"""Controlled same-frame MediaPipe-to-229D parity runner."""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN_PARITY_PATH = ROOT / "experiments" / "mediapipe_229d_parity" / "run_parity.py"
MODEL_ROOT = ROOT / "data" / "raw" / "isl-csltr" / "models"
HAND_MODEL = MODEL_ROOT / "hand_landmarker.task"
POSE_MODEL = MODEL_ROOT / "pose_landmarker_lite.task"


def load_parity_module():
    spec = importlib.util.spec_from_file_location("mediapipe_parity", RUN_PARITY_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def generate_frame_bundle(
    video_path: Path,
    output_path: Path,
    stride: int = 30,
) -> Dict[str, Any]:
    if stride <= 0:
        raise ValueError("stride must be positive.")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not fps or fps <= 0:
        raise RuntimeError("Video FPS is unavailable.")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames: List[Dict[str, Any]] = []
    source_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if source_index % stride == 0:
                encoded_ok, encoded = cv2.imencode(".png", frame)
                if not encoded_ok:
                    raise RuntimeError(f"PNG encoding failed at source frame {source_index}.")
                png_bytes = encoded.tobytes()
                frames.append({
                    "source_frame_index": source_index,
                    "timestamp_ms": source_index * (1000.0 / fps),
                    "width": width,
                    "height": height,
                    "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
                    "png_base64": base64.b64encode(png_bytes).decode("ascii"),
                    "processing_status": "source-frame-ready",
                })
            source_index += 1
    finally:
        cap.release()

    payload = {
        "schema_version": "controlled-alignment-frame-bundle-1",
        "source_file": video_path.name,
        "source_width": width,
        "source_height": height,
        "source_fps": fps,
        "source_frame_count": source_index,
        "sampling_stride": stride,
        "sampling_method": "Every Nth decoded source frame; PNG lossless shared frame bytes.",
        "frames": frames,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def read_frame_bundle(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "controlled-alignment-frame-bundle-1":
        raise ValueError("Unsupported controlled-alignment frame bundle.")
    if not isinstance(payload.get("frames"), list):
        raise ValueError("Frame bundle must contain a frames array.")
    return payload


def read_browser_result(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "controlled-alignment-browser-1":
        raise ValueError("Unsupported controlled-alignment browser result.")
    return payload


def extract_python(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    parity = load_parity_module()
    preprocessor = parity.load_preprocessor()
    hand_lmk, pose_lmk = preprocessor.create_landmarkers(HAND_MODEL, POSE_MODEL)
    records: List[Dict[str, Any]] = []
    try:
        for frame in bundle["frames"]:
            png_bytes = base64.b64decode(frame["png_base64"], validate=True)
            if hashlib.sha256(png_bytes).hexdigest() != frame["png_sha256"]:
                raise RuntimeError(
                    f"PNG hash mismatch at source frame {frame['source_frame_index']}."
                )
            decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise RuntimeError(
                    f"Could not decode PNG at source frame {frame['source_frame_index']}."
                )
            if decoded.shape[1] != frame["width"] or decoded.shape[0] != frame["height"]:
                raise RuntimeError(
                    f"Decoded dimensions mismatch at source frame {frame['source_frame_index']}."
                )
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = float(frame["timestamp_ms"])
            hand_result = hand_lmk.detect_for_video(mp_image, int(timestamp_ms))
            pose_result = pose_lmk.detect_for_video(mp_image, int(timestamp_ms))
            records.append({
                "source_frame_index": frame["source_frame_index"],
                "timestamp_ms": timestamp_ms,
                "width": frame["width"],
                "height": frame["height"],
                "png_sha256": frame["png_sha256"],
                "processing_status": "processed",
                "hands": [
                    parity._serialize_landmarks(row)
                    for row in hand_result.hand_landmarks
                ],
                "handedness": [
                    [
                        {
                            "category_name": category.category_name,
                            "score": float(category.score),
                        }
                        for category in categories
                    ]
                    for categories in hand_result.handedness
                ],
                "pose_landmarks": (
                    parity._serialize_landmarks(pose_result.pose_landmarks[0])
                    if pose_result.pose_landmarks else []
                ),
                "world_hand_landmarks": [
                    parity._serialize_landmarks(row)
                    for row in hand_result.hand_world_landmarks
                ],
                "world_pose_landmarks": (
                    parity._serialize_landmarks(pose_result.pose_world_landmarks[0])
                    if pose_result.pose_world_landmarks else []
                ),
            })
    finally:
        hand_lmk.close()
        pose_lmk.close()
    return records


def _metric_summary(values: np.ndarray) -> Dict[str, Optional[float]]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean_absolute_error": None, "rmse": None, "max_absolute_error": None}
    return {
        "mean_absolute_error": float(np.mean(values)),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "max_absolute_error": float(np.max(values)),
    }


def _coordinate_comparison(
    python_values: np.ndarray,
    browser_values: np.ndarray,
) -> Dict[str, Any]:
    if python_values.shape != browser_values.shape:
        return {
            "shape_mismatch": True,
            "python_shape": list(python_values.shape),
            "browser_shape": list(browser_values.shape),
            "metrics": _metric_summary(np.array([])),
            "axis_metrics": {},
            "per_feature": [],
        }
    differences = np.abs(python_values - browser_values)
    return {
        "shape_mismatch": False,
        "python_shape": list(python_values.shape),
        "browser_shape": list(browser_values.shape),
        "metrics": _metric_summary(differences.ravel()),
        "axis_metrics": {
            axis: _metric_summary(differences[:, index])
            for index, axis in enumerate(("x", "y", "z"))
        },
        "per_feature": differences.ravel().tolist(),
    }


def _aggregate_coordinate_metrics(frame_comparisons: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    per_feature = [
        comparison["per_feature"]
        for comparison in frame_comparisons
        if comparison.get("shape_mismatch") is False
        and comparison.get("per_feature")
    ]
    if not per_feature:
        return {
            "shape_mismatch": True,
            "metrics": _metric_summary(np.array([])),
            "axis_metrics": {},
            "per_feature": [],
        }
    values = np.asarray(per_feature, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] % 3 == 0:
        values = values.reshape(-1, 3)
    return {
        "shape_mismatch": False,
        "metrics": _metric_summary(values.ravel()),
        "axis_metrics": {
            axis: _metric_summary(values[:, index])
            for index, axis in enumerate(("x", "y", "z"))
        },
        "per_feature": values.ravel().tolist(),
    }


def compare_sequences(
    python_records: Sequence[Dict[str, Any]],
    browser_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    parity = load_parity_module()
    preprocessor = parity.load_preprocessor()
    python_by_index = {row["source_frame_index"]: row for row in python_records}
    browser_by_index = {row["source_frame_index"]: row for row in browser_records}
    python_indices = sorted(python_by_index)
    browser_indices = sorted(browser_by_index)
    exact_index_match = python_indices == browser_indices
    common_indices = sorted(set(python_indices) & set(browser_indices))
    pair_records = [(python_by_index[i], browser_by_index[i]) for i in common_indices]

    py_features = parity.feature_sequence([pair[0] for pair in pair_records], preprocessor)
    browser_features = parity.feature_sequence([pair[1] for pair in pair_records], preprocessor)
    frame_results = []
    left_coordinate_comparisons = []
    right_coordinate_comparisons = []
    pose_coordinate_comparisons = []
    feature_diffs = []
    raw_diffs = []
    identity_mismatch_count = 0
    for pair, py_frame, browser_frame in zip(pair_records, py_features, browser_features):
        python_record, browser_record = pair
        source_index = python_record["source_frame_index"]
        identity_matches = (
            source_index == browser_record["source_frame_index"]
            and float(python_record["timestamp_ms"]) == float(browser_record["timestamp_ms"])
            and int(python_record["width"]) == int(browser_record["width"])
            and int(python_record["height"]) == int(browser_record["height"])
            and python_record["png_sha256"] == browser_record["png_sha256"]
        )
        if not identity_matches:
            identity_mismatch_count += 1

        feature_diff = np.abs(
            py_frame["feature"].astype(np.float64)
            - browser_frame["feature"].astype(np.float64)
        )
        feature_diffs.append(feature_diff)
        raw_diffs.append(feature_diff[:225])
        py_hands = parity.raw_hand_slots(python_record)
        browser_hands = parity.raw_hand_slots(browser_record)
        hand_comparison = {
            label: _coordinate_comparison(
                py_hands.get(label, np.empty((0, 3))),
                browser_hands.get(label, np.empty((0, 3))),
            )
            for label in ("Left", "Right")
        }
        pose_comparison = _coordinate_comparison(
            parity.raw_pose(python_record),
            parity.raw_pose(browser_record),
        )
        left_coordinate_comparisons.append(hand_comparison["Left"])
        right_coordinate_comparisons.append(hand_comparison["Right"])
        pose_coordinate_comparisons.append(pose_comparison)
        frame_results.append({
            "source_frame_index": source_index,
            "timestamp_ms": python_record["timestamp_ms"],
            "width": python_record["width"],
            "height": python_record["height"],
            "png_sha256": python_record["png_sha256"],
            "identity_matches": identity_matches,
            "python_processing_status": python_record["processing_status"],
            "browser_processing_status": browser_record["processing_status"],
            "python_hand_count": len(python_record.get("hands", [])),
            "browser_hand_count": len(browser_record.get("hands", [])),
            "python_pose_count": 1 if python_record.get("pose_landmarks") else 0,
            "browser_pose_count": 1 if browser_record.get("pose_landmarks") else 0,
            "hand_assignment_python": sorted(py_hands),
            "hand_assignment_browser": sorted(browser_hands),
            "hand_coordinate_comparison": hand_comparison,
            "pose_coordinate_comparison": pose_comparison,
            "indicators_python": py_frame["indicators"].tolist(),
            "indicators_browser": browser_frame["indicators"].tolist(),
            "reference_code_python": py_frame["reference_code"],
            "reference_code_browser": browser_frame["reference_code"],
            "feature_difference": {
                "mean_absolute_error": float(np.mean(feature_diff)),
                "rmse": float(np.sqrt(np.mean(np.square(feature_diff)))),
                "max_absolute_error": float(np.max(feature_diff)),
                "per_feature": feature_diff.tolist(),
            },
        })

    feature_matrix = np.asarray(feature_diffs)
    raw_matrix = np.asarray(raw_diffs)
    exact_alignment = (
        exact_index_match
        and identity_mismatch_count == 0
        and len(pair_records) == len(python_records)
        and len(pair_records) == len(browser_records)
    )
    return {
        "verdict": "INCONCLUSIVE",
        "exact_frame_alignment": exact_alignment,
        "exact_index_match": exact_index_match,
        "identity_mismatch_count": identity_mismatch_count,
        "python_frame_count": len(python_records),
        "browser_frame_count": len(browser_records),
        "paired_frame_count": len(pair_records),
        "python_source_indices": python_indices,
        "browser_source_indices": browser_indices,
        "tolerance_status": "NOT ESTABLISHED",
        "feature_metrics": (
            _metric_summary(feature_matrix.ravel())
            if feature_matrix.size else _metric_summary(np.array([]))
        ),
        "coordinate_metrics": (
            _metric_summary(raw_matrix.ravel())
            if raw_matrix.size else _metric_summary(np.array([]))
        ),
        "raw_coordinate_metrics": {
            "left_hand": _aggregate_coordinate_metrics(left_coordinate_comparisons),
            "right_hand": _aggregate_coordinate_metrics(right_coordinate_comparisons),
            "pose": _aggregate_coordinate_metrics(pose_coordinate_comparisons),
        },
        "per_feature_metrics": [
            _metric_summary(feature_matrix[:, i])
            if feature_matrix.size else _metric_summary(np.array([]))
            for i in range(229)
        ],
        "frames": frame_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--browser-json", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stride", type=int, default=30)
    args = parser.parse_args()

    if args.video and args.bundle and not args.browser_json:
        bundle = generate_frame_bundle(args.video, args.bundle, args.stride)
        print(
            f"Generated {len(bundle['frames'])} shared frames at stride {args.stride}: "
            f"{args.bundle}"
        )
        return

    if not args.bundle or not args.browser_json or not args.output:
        parser.error(
            "Use --video --bundle to generate a shared frame bundle, or supply "
            "--bundle --browser-json --output for controlled comparison."
        )
    bundle = read_frame_bundle(args.bundle)
    python_records = extract_python(bundle)
    browser_result = read_browser_result(args.browser_json)
    result = compare_sequences(python_records, browser_result["frames"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
