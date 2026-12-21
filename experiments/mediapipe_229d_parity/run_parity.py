"""Isolated MediaPipe-to-229D parity harness.

This runner intentionally does not use production preprocessing modules as a
conversion target. It imports the existing pure normalization and assembly
functions for reference-only parity checks and does not modify them.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PREPROCESSOR_PATH = ROOT / "scripts" / "preprocess_isl_csltr.py"
MODEL_ROOT = ROOT / "data" / "raw" / "isl-csltr" / "models"
HAND_MODEL = MODEL_ROOT / "hand_landmarker.task"
POSE_MODEL = MODEL_ROOT / "pose_landmarker_lite.task"
FEATURE_DIM = 229


def load_preprocessor():
    spec = importlib.util.spec_from_file_location("signbridge_preprocessor", PREPROCESSOR_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def landmark_objects(raw: Sequence[Dict[str, Any]]) -> List[Any]:
    return [SimpleNamespace(**{key: value for key, value in item.items() if key in ("x", "y", "z")}) for item in raw]


def assign_hands(
    hands: Sequence[Sequence[Dict[str, Any]]],
    handedness: Sequence[Sequence[Dict[str, Any]]],
) -> Tuple[Optional[List[Any]], Optional[List[Any]], float, float]:
    if len(hands) != len(handedness):
        raise ValueError("Hand landmark count and handedness count differ.")
    left = None
    right = None
    m_left = 0.0
    m_right = 0.0
    for landmarks, categories in zip(hands, handedness):
        if not categories:
            continue
        label = categories[0].get("category_name") or categories[0].get("categoryName")
        if label == "Left":
            left = landmark_objects(landmarks)
            m_left = 1.0
        elif label == "Right":
            right = landmark_objects(landmarks)
            m_right = 1.0
    return left, right, m_left, m_right


def feature_frame(
    record: Dict[str, Any],
    preprocessor,
    prev_anchor: Optional[Tuple[Tuple[float, float], float]],
    stale_gap_count: int,
) -> Dict[str, Any]:
    pose_raw = record.get("pose_landmarks") or record.get("pose") or []
    pose_lms = landmark_objects(pose_raw) if pose_raw else None
    left_lms, right_lms, m_left, m_right = assign_hands(
        record.get("hands") or record.get("hand_landmarks") or [],
        record.get("handedness") or [],
    )
    center, scale, m_norm, reference_code, stale_gap_count = (
        preprocessor.compute_normalization_anchor(
            pose_lms, prev_anchor, stale_gap_count, max_gap=preprocessor.MAX_STALE_NORMALIZATION_GAP
        )
    )
    norm_pose, norm_left, norm_right = preprocessor.normalize_coordinates(
        pose_lms, left_lms, right_lms, center, scale
    )
    m_pose = 1.0 if pose_lms else 0.0
    indicators = np.array([m_left, m_right, m_pose, m_norm], dtype=np.float32)
    feature = preprocessor.assemble_topology_vector(
        norm_pose, norm_left, norm_right, indicators, topology="candidate_b_3d"
    )
    if feature.shape != (FEATURE_DIM,):
        raise ValueError(f"Expected 229D feature, got shape {feature.shape}.")
    if m_norm > 0:
        prev_anchor = (center, scale)
    return {
        "feature": feature,
        "center": center,
        "scale": scale,
        "m_norm": m_norm,
        "reference_code": reference_code,
        "stale_gap_count": stale_gap_count,
        "prev_anchor": prev_anchor,
        "indicators": indicators,
        "left_hand": norm_left,
        "right_hand": norm_right,
        "pose": norm_pose,
    }


def feature_sequence(records: Sequence[Dict[str, Any]], preprocessor) -> List[Dict[str, Any]]:
    prev_anchor = None
    stale_gap_count = 0
    frames = []
    for record in records:
        frame = feature_frame(record, preprocessor, prev_anchor, stale_gap_count)
        prev_anchor = frame["prev_anchor"]
        stale_gap_count = frame["stale_gap_count"]
        frames.append(frame)
    return frames


def _serialize_landmarks(landmarks) -> List[Dict[str, Any]]:
    return [
        {
            "x": float(lm.x),
            "y": float(lm.y),
            "z": float(lm.z),
            "visibility": float(getattr(lm, "visibility", 0.0)),
            "presence": None if getattr(lm, "presence", None) is None else float(lm.presence),
        }
        for lm in landmarks
    ]


def extract_python(video_path: Path) -> List[Dict[str, Any]]:
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("Python parity extraction requires cv2 and mediapipe.") from exc

    preprocessor = load_preprocessor()
    hand_lmk, pose_lmk = preprocessor.create_landmarkers(HAND_MODEL, POSE_MODEL)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    records = []
    frame_index = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int(frame_index * (1000.0 / fps))
            hand_result = hand_lmk.detect_for_video(mp_image, timestamp_ms)
            pose_result = pose_lmk.detect_for_video(mp_image, timestamp_ms)
            records.append({
                "frame_index": frame_index,
                "timestamp_ms": timestamp_ms,
                "hands": [_serialize_landmarks(row) for row in hand_result.hand_landmarks],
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
                    _serialize_landmarks(pose_result.pose_landmarks[0])
                    if pose_result.pose_landmarks else []
                ),
                "world_hand_landmarks": [
                    _serialize_landmarks(row) for row in hand_result.hand_world_landmarks
                ],
                "world_pose_landmarks": (
                    _serialize_landmarks(pose_result.pose_world_landmarks[0])
                    if pose_result.pose_world_landmarks else []
                ),
            })
            frame_index += 1
    finally:
        cap.release()
        hand_lmk.close()
        pose_lmk.close()
    return records


def read_browser_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "mediapipe-browser-1":
        raise ValueError("Unsupported browser JSON schema.")
    if not isinstance(payload.get("frames"), list):
        raise ValueError("Browser JSON must contain a frames array.")
    return payload


def metric_summary(values: np.ndarray) -> Dict[str, Optional[float]]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "mean_absolute_error": None,
            "rmse": None,
            "max_absolute_error": None,
        }
    return {
        "mean_absolute_error": float(np.mean(values)),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "max_absolute_error": float(np.max(values)),
    }


def raw_hand_slots(record: Dict[str, Any]) -> Dict[str, np.ndarray]:
    slots: Dict[str, np.ndarray] = {}
    hands = record.get("hands") or record.get("hand_landmarks") or []
    handedness = record.get("handedness") or []
    if len(hands) != len(handedness):
        raise ValueError("Hand landmark count and handedness count differ.")
    for landmarks, categories in zip(hands, handedness):
        if not categories:
            continue
        label = categories[0].get("category_name") or categories[0].get("categoryName")
        if label in ("Left", "Right"):
            slots[label] = np.asarray(
                [[item["x"], item["y"], item["z"]] for item in landmarks],
                dtype=np.float64,
            )
    return slots


def raw_pose(record: Dict[str, Any]) -> np.ndarray:
    landmarks = record.get("pose_landmarks") or record.get("pose") or []
    if not landmarks:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(
        [[item["x"], item["y"], item["z"]] for item in landmarks],
        dtype=np.float64,
    )


def coordinate_comparison(
    python_values: np.ndarray,
    browser_values: np.ndarray,
) -> Dict[str, Any]:
    if python_values.shape != browser_values.shape:
        return {
            "shape_mismatch": True,
            "python_shape": list(python_values.shape),
            "browser_shape": list(browser_values.shape),
            "metrics": metric_summary(np.array([])),
            "axis_metrics": {},
            "per_feature": [],
        }
    differences = np.abs(python_values - browser_values)
    return {
        "shape_mismatch": False,
        "python_shape": list(python_values.shape),
        "browser_shape": list(browser_values.shape),
        "metrics": metric_summary(differences.ravel()),
        "axis_metrics": {
            axis: metric_summary(differences[:, index])
            for index, axis in enumerate(("x", "y", "z"))
        },
        "per_feature": differences.ravel().tolist(),
    }


def compare_sequences(
    python_records: Sequence[Dict[str, Any]],
    browser_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    preprocessor = load_preprocessor()
    py_by_index = {row["frame_index"]: row for row in python_records}
    browser_by_index = {row["frame_index"]: row for row in browser_records}
    py_indices = sorted(py_by_index)
    browser_indices = sorted(browser_by_index)
    exact_index_match = py_indices == browser_indices
    timestamp_mapping = []
    paired_records = []
    if all("timestamp_ms" in row for row in python_records + browser_records):
        python_timestamp_rows = sorted(
            (float(row["timestamp_ms"]), row["frame_index"], row)
            for row in python_records
        )
        for browser_row in sorted(browser_records, key=lambda row: row["frame_index"]):
            browser_timestamp = float(browser_row["timestamp_ms"])
            nearest = min(
                python_timestamp_rows,
                key=lambda row: abs(row[0] - browser_timestamp),
            )
            python_timestamp, python_index, python_row = nearest
            timestamp_mapping.append({
                "browser_frame_index": browser_row["frame_index"],
                "browser_timestamp_ms": browser_timestamp,
                "python_frame_index": python_index,
                "python_timestamp_ms": python_timestamp,
                "absolute_timestamp_delta_ms": abs(browser_timestamp - python_timestamp),
            })
            paired_records.append((python_row, browser_row))
    else:
        common_indices = sorted(set(py_indices) & set(browser_indices))
        paired_records = [
            (py_by_index[index], browser_by_index[index])
            for index in common_indices
        ]
        timestamp_mapping = [
            {
                "browser_frame_index": index,
                "python_frame_index": index,
                "browser_timestamp_ms": None,
                "python_timestamp_ms": None,
                "absolute_timestamp_delta_ms": None,
            }
            for index in common_indices
        ]

    alignment_mismatch = not exact_index_match or len(paired_records) != len(python_records)
    py_features = feature_sequence([pair[0] for pair in paired_records], preprocessor)
    browser_features = feature_sequence([pair[1] for pair in paired_records], preprocessor)

    raw_diffs = []
    feature_diffs = []
    frame_results = []
    for pair, py_frame, browser_frame in zip(paired_records, py_features, browser_features):
        python_record, browser_record = pair
        python_index = python_record["frame_index"]
        browser_index = browser_record["frame_index"]
        py_feature = py_frame["feature"]
        browser_feature = browser_frame["feature"]
        feature_diff = np.abs(py_feature.astype(np.float64) - browser_feature.astype(np.float64))
        feature_diffs.append(feature_diff)
        raw_diffs.append(feature_diff[:225])
        py_hands = raw_hand_slots(python_record)
        browser_hands = raw_hand_slots(browser_record)
        hand_comparison = {}
        for label in ("Left", "Right"):
            hand_comparison[label] = coordinate_comparison(
                py_hands.get(label, np.empty((0, 3))),
                browser_hands.get(label, np.empty((0, 3))),
            )
        pose_comparison = coordinate_comparison(
            raw_pose(python_record),
            raw_pose(browser_record),
        )
        frame_results.append({
            "browser_frame_index": browser_index,
            "python_frame_index": python_index,
            "python_hand_count": len(python_record.get("hands", [])),
            "browser_hand_count": len(browser_record.get("hands", [])),
            "python_pose_count": 1 if python_record.get("pose_landmarks") else 0,
            "browser_pose_count": 1 if browser_record.get("pose_landmarks") else 0,
            "feature_difference": {
                "mean_absolute_error": float(np.mean(feature_diff)),
                "rmse": float(np.sqrt(np.mean(np.square(feature_diff)))),
                "max_absolute_error": float(np.max(feature_diff)),
                "per_feature": feature_diff.tolist(),
            },
            "indicators_python": py_frame["indicators"].tolist(),
            "indicators_browser": browser_frame["indicators"].tolist(),
            "reference_code_python": py_frame["reference_code"],
            "reference_code_browser": browser_frame["reference_code"],
            "hand_assignment_python": sorted(py_hands),
            "hand_assignment_browser": sorted(browser_hands),
            "hand_coordinate_comparison": hand_comparison,
            "pose_coordinate_comparison": pose_comparison,
        })

    feature_matrix = np.asarray(feature_diffs)
    raw_matrix = np.asarray(raw_diffs)
    return {
        "verdict": "PARITY NOT VALIDATED",
        "alignment_mismatch": alignment_mismatch,
        "timestamp_mapping": timestamp_mapping,
        "max_timestamp_delta_ms": (
            max(row["absolute_timestamp_delta_ms"] for row in timestamp_mapping)
            if timestamp_mapping and timestamp_mapping[0]["absolute_timestamp_delta_ms"] is not None
            else None
        ),
        "python_frame_indices": py_indices,
        "browser_frame_indices": browser_indices,
        "common_frame_count": len(paired_records),
        "tolerance_status": "NOT ESTABLISHED",
        "feature_metrics": metric_summary(feature_matrix.ravel()) if feature_matrix.size else metric_summary(np.array([])),
        "coordinate_metrics": metric_summary(raw_matrix.ravel()) if raw_matrix.size else metric_summary(np.array([])),
        "raw_coordinate_metrics": {
            "left_hand": coordinate_comparison(
                np.concatenate([
                    raw_hand_slots(pair[0]).get("Left", np.empty((0, 3)))
                    for pair in paired_records
                ]) if paired_records else np.empty((0, 3)),
                np.concatenate([
                    raw_hand_slots(pair[1]).get("Left", np.empty((0, 3)))
                    for pair in paired_records
                ]) if paired_records else np.empty((0, 3)),
            ),
            "right_hand": coordinate_comparison(
                np.concatenate([
                    raw_hand_slots(pair[0]).get("Right", np.empty((0, 3)))
                    for pair in paired_records
                ]) if paired_records else np.empty((0, 3)),
                np.concatenate([
                    raw_hand_slots(pair[1]).get("Right", np.empty((0, 3)))
                    for pair in paired_records
                ]) if paired_records else np.empty((0, 3)),
            ),
            "pose": coordinate_comparison(
                np.concatenate([raw_pose(pair[0]) for pair in paired_records])
                if paired_records else np.empty((0, 3)),
                np.concatenate([raw_pose(pair[1]) for pair in paired_records])
                if paired_records else np.empty((0, 3)),
            ),
        },
        "per_feature_metrics": [
            metric_summary(feature_matrix[:, i]) if feature_matrix.size else metric_summary(np.array([]))
            for i in range(FEATURE_DIM)
        ],
        "frames": frame_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--browser-json", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "mediapipe_229d_parity" / "parity_results.json")
    args = parser.parse_args()

    if args.video is None or args.browser_json is None:
        print("HUMAN PARITY TEST BLOCKED: supply --video and --browser-json.")
        return
    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    python_records = extract_python(args.video)
    browser_payload = read_browser_json(args.browser_json)
    result = compare_sequences(python_records, browser_payload["frames"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
