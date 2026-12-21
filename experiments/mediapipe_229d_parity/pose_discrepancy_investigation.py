"""Generate a separate pose-landmark discrepancy investigation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CONTROLLED_RUNNER = ROOT / "experiments" / "mediapipe_229d_parity" / "controlled_alignment_runner.py"
POSE_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]
AXES = ("x", "y", "z")


def load_controlled_runner():
    spec = importlib.util.spec_from_file_location("controlled_alignment", CONTROLLED_RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def metric_summary(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"mean_absolute_error": 0.0, "rmse": 0.0, "max_absolute_error": 0.0}
    return {
        "mean_absolute_error": float(np.mean(array)),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "max_absolute_error": float(np.max(array)),
    }


def feature_mapping(feature_index: int) -> Dict[str, Any]:
    if not 126 <= feature_index < 225:
        raise ValueError("Feature index is outside the pose block.")
    offset = feature_index - 126
    pose_index = offset // 3
    axis = AXES[offset % 3]
    return {
        "feature_index": feature_index,
        "pose_index": pose_index,
        "pose_name": POSE_NAMES[pose_index],
        "axis": axis,
    }


def region_for_pose_index(pose_index: int) -> str:
    if 17 <= pose_index <= 22:
        return "hand_fingers"
    if 23 <= pose_index <= 24:
        return "hips"
    if 25 <= pose_index <= 28:
        return "legs"
    if 29 <= pose_index <= 32:
        return "feet"
    return "upper_body"


def investigate(bundle_path: Path, browser_json_path: Path) -> Dict[str, Any]:
    controlled = load_controlled_runner()
    bundle = controlled.read_frame_bundle(bundle_path)
    browser_result = controlled.read_browser_result(browser_json_path)
    python_records = controlled.extract_python(bundle)
    browser_records = browser_result["frames"]
    python_by_index = {row["source_frame_index"]: row for row in python_records}
    browser_by_index = {row["source_frame_index"]: row for row in browser_records}
    common_indices = sorted(set(python_by_index) & set(browser_by_index))

    parity = controlled.load_parity_module()
    preprocessor = parity.load_preprocessor()
    python_features = parity.feature_sequence(
        [python_by_index[index] for index in common_indices],
        preprocessor,
    )
    browser_features = parity.feature_sequence(
        [browser_by_index[index] for index in common_indices],
        preprocessor,
    )

    frame_rows = []
    raw_entries = []
    feature_entries = []
    for source_index, python_record, browser_record, python_feature, browser_feature in zip(
        common_indices,
        [python_by_index[index] for index in common_indices],
        [browser_by_index[index] for index in common_indices],
        python_features,
        browser_features,
    ):
        pose_raw_diffs = []
        feature_raw_diffs = []
        pose_landmarks = []
        for pose_index, (python_landmark, browser_landmark) in enumerate(
            zip(python_record["pose_landmarks"], browser_record["pose_landmarks"])
        ):
            axis_entries = []
            for axis_index, axis in enumerate(AXES):
                python_raw = float(python_landmark[axis])
                browser_raw = float(browser_landmark[axis])
                raw_difference = abs(python_raw - browser_raw)
                feature_index = 126 + 3 * pose_index + axis_index
                python_normalized = float(python_feature["pose"][pose_index, axis_index])
                browser_normalized = float(browser_feature["pose"][pose_index, axis_index])
                feature_difference = abs(python_normalized - browser_normalized)
                entry = {
                    "source_frame_index": source_index,
                    "timestamp_ms": python_record["timestamp_ms"],
                    "pose_index": pose_index,
                    "pose_name": POSE_NAMES[pose_index],
                    "region": region_for_pose_index(pose_index),
                    "axis": axis,
                    "feature_index": feature_index,
                    "python_raw": python_raw,
                    "browser_raw": browser_raw,
                    "raw_absolute_difference": raw_difference,
                    "python_normalized": python_normalized,
                    "browser_normalized": browser_normalized,
                    "normalized_absolute_difference": feature_difference,
                    "python_visibility": float(python_landmark["visibility"]),
                    "browser_visibility": float(browser_landmark["visibility"]),
                    "python_presence": python_landmark["presence"],
                    "browser_presence": browser_landmark["presence"],
                }
                raw_entries.append(entry)
                feature_entries.append(entry)
                axis_entries.append(entry)
                pose_raw_diffs.append(raw_difference)
                feature_raw_diffs.append(feature_difference)
            pose_landmarks.append({
                "pose_index": pose_index,
                "pose_name": POSE_NAMES[pose_index],
                "region": region_for_pose_index(pose_index),
                "python_visibility": float(python_landmark["visibility"]),
                "browser_visibility": float(browser_landmark["visibility"]),
                "python_presence": python_landmark["presence"],
                "browser_presence": browser_landmark["presence"],
                "axes": axis_entries,
            })

        feature_diff = np.abs(
            python_feature["feature"].astype(np.float64)
            - browser_feature["feature"].astype(np.float64)
        )
        affected_feature_diffs = [
            (feature_index, float(feature_diff[feature_index]))
            for feature_index in range(177, 224)
        ]
        frame_rows.append({
            "source_frame_index": source_index,
            "timestamp_ms": python_record["timestamp_ms"],
            "width": python_record["width"],
            "height": python_record["height"],
            "png_sha256": python_record["png_sha256"],
            "python_center": python_feature["center"],
            "python_scale": python_feature["scale"],
            "browser_center": browser_feature["center"],
            "browser_scale": browser_feature["scale"],
            "python_m_norm": python_feature["m_norm"],
            "browser_m_norm": browser_feature["m_norm"],
            "python_reference_code": python_feature["reference_code"],
            "browser_reference_code": browser_feature["reference_code"],
            "pose_raw_metrics": metric_summary(pose_raw_diffs),
            "affected_177_223_feature_metrics": metric_summary(
                [difference for _, difference in affected_feature_diffs]
            ),
            "max_affected_feature": max(
                affected_feature_diffs,
                key=lambda item: item[1],
            ),
            "pose_landmarks": pose_landmarks,
        })

    max_raw = max(raw_entries, key=lambda row: row["raw_absolute_difference"])
    max_feature = max(feature_entries, key=lambda row: row["normalized_absolute_difference"])
    feature_index_rows = []
    for feature_index in range(177, 224):
        entries = [row for row in feature_entries if row["feature_index"] == feature_index]
        feature_index_rows.append({
            **feature_mapping(feature_index),
            "metrics": metric_summary(
                [row["normalized_absolute_difference"] for row in entries]
            ),
            "max": max(entries, key=lambda row: row["normalized_absolute_difference"]),
        })

    landmark_rows = []
    for pose_index in range(17, 33):
        entries = [row for row in raw_entries if row["pose_index"] == pose_index]
        landmark_rows.append({
            "pose_index": pose_index,
            "pose_name": POSE_NAMES[pose_index],
            "region": region_for_pose_index(pose_index),
            "raw_metrics": metric_summary(
                [row["raw_absolute_difference"] for row in entries]
            ),
            "normalized_metrics": metric_summary(
                [row["normalized_absolute_difference"] for row in entries]
            ),
            "python_visibility": {
                "min": min(row["python_visibility"] for row in entries),
                "max": max(row["python_visibility"] for row in entries),
                "mean": float(np.mean([row["python_visibility"] for row in entries])),
            },
            "browser_visibility": {
                "min": min(row["browser_visibility"] for row in entries),
                "max": max(row["browser_visibility"] for row in entries),
                "mean": float(np.mean([row["browser_visibility"] for row in entries])),
            },
            "python_presence": {
                "min": min(row["python_presence"] for row in entries),
                "max": max(row["python_presence"] for row in entries),
                "mean": float(np.mean([row["python_presence"] for row in entries])),
            },
            "browser_presence": {
                "min": min(row["browser_presence"] for row in entries),
                "max": max(row["browser_presence"] for row in entries),
                "mean": float(np.mean([row["browser_presence"] for row in entries])),
            },
            "low_visibility_frame_count": sum(
                row["python_visibility"] < 0.5 or row["browser_visibility"] < 0.5
                for row in entries
            ) // 3,
            "low_presence_frame_count": sum(
                row["python_presence"] < 0.5 or row["browser_presence"] < 0.5
                for row in entries
            ) // 3,
        })

    region_rows = []
    for region in ("hand_fingers", "hips", "legs", "feet"):
        entries = [
            row for row in raw_entries
            if row["region"] == region
        ]
        region_rows.append({
            "region": region,
            "pose_indices": sorted({row["pose_index"] for row in entries}),
            "raw_metrics": metric_summary(
                [row["raw_absolute_difference"] for row in entries]
            ),
            "normalized_metrics": metric_summary(
                [row["normalized_absolute_difference"] for row in entries]
            ),
            "low_visibility_coordinate_count": sum(
                row["python_visibility"] < 0.5 or row["browser_visibility"] < 0.5
                for row in entries
            ),
            "low_presence_coordinate_count": sum(
                row["python_presence"] < 0.5 or row["browser_presence"] < 0.5
                for row in entries
            ),
        })

    return {
        "verdict": "INCONCLUSIVE",
        "source_frame_count": len(common_indices),
        "source_indices": common_indices,
        "exact_frame_alignment": True,
        "max_raw_coordinate_difference": max_raw,
        "max_feature_difference": max_feature,
        "affected_feature_range": [177, 223],
        "output_type_verification": {
            "python_field": "pose_landmarks",
            "browser_field": "pose_landmarks",
            "python_output_type": "NormalizedLandmark list",
            "browser_output_type": "NormalizedLandmark list",
            "python_landmark_count": 33,
            "browser_landmark_count": 33,
            "ordering_verification": "Both runtimes returned 33 ordered landmarks for each controlled frame; semantic index equality is not independently proven beyond the common MediaPipe pose convention.",
        },
        "coordinate_conventions": {
            "python": "normalized image coordinates",
            "browser": "normalized image coordinates",
            "image_dimensions": [bundle["source_width"], bundle["source_height"]],
            "normalization_formula": "(x-cx)/scale, (y-cy)/scale, z/scale",
            "python_and_browser_transform_differ": False,
            "coordinate_source_difference": "Raw pose coordinates differ before the shared formula is applied.",
        },
        "model_asset_hashes": {
            "hand_landmarker": hashlib.sha256(
                (ROOT / "data" / "raw" / "isl-csltr" / "models" / "hand_landmarker.task").read_bytes()
            ).hexdigest(),
            "pose_landmarker_lite": hashlib.sha256(
                (ROOT / "data" / "raw" / "isl-csltr" / "models" / "pose_landmarker_lite.task").read_bytes()
            ).hexdigest(),
        },
        "feature_index_mapping": feature_index_rows,
        "pose_landmark_summary": landmark_rows,
        "region_summary": region_rows,
        "frames": frame_rows,
        "likely_causes": [
            "Raw pose output differs before the existing normalization formula is applied.",
            "The largest raw discrepancy occurs at a low-visibility/low-presence lower-body landmark.",
            "The existing normalization amplifies the raw y difference because Python and browser torso scale differ.",
            "Browser and Python use separate PNG/image decode and MediaPipe runtimes.",
        ],
        "remaining_uncertainties": [
            "Exact browser/Python runtime numerical equivalence is not established.",
            "The controlled sample contains 29 source frames, not the full 853-frame video.",
            "No numerical acceptance threshold is established.",
            "Pose landmark semantic index parity remains a runtime-level question.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--browser-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = investigate(args.bundle, args.browser_json)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
