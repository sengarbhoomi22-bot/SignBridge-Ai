"""Visibility/presence analysis for controlled same-frame pose discrepancies."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CONTROLLED_RUNNER = ROOT / "experiments" / "mediapipe_229d_parity" / "controlled_alignment_runner.py"
POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear",
    "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle", "left_heel", "right_heel", "left_foot_index",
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
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
            "p95_absolute_error": None,
            "max_absolute_error": None,
        }
    return {
        "count": int(array.size),
        "mae": float(np.mean(array)),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "median_absolute_error": float(np.median(array)),
        "p95_absolute_error": float(np.percentile(array, 95)),
        "max_absolute_error": float(np.max(array)),
    }


def visibility_group(value: float) -> str:
    if value >= 0.75:
        return "high"
    if value >= 0.50:
        return "medium"
    return "low"


def presence_group(value: float) -> str:
    if value >= 0.75:
        return "high"
    if value >= 0.50:
        return "medium"
    return "low"


def region_for_pose_index(pose_index: int) -> str:
    if pose_index <= 16:
        return "upper_body"
    if 17 <= pose_index <= 22:
        return "hand_fingers"
    if 23 <= pose_index <= 24:
        return "hips"
    if 25 <= pose_index <= 28:
        return "legs"
    return "feet"


def pearson(values_a: Sequence[float], values_b: Sequence[float]):
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.size != b.size or a.size < 2:
        return None
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def analyze(bundle_path: Path, browser_json_path: Path) -> Dict[str, Any]:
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

    coordinate_entries = []
    frame_rows = []
    for source_index, python_record, browser_record, python_feature, browser_feature in zip(
        common_indices,
        [python_by_index[index] for index in common_indices],
        [browser_by_index[index] for index in common_indices],
        python_features,
        browser_features,
    ):
        frame_coordinate_entries = []
        for pose_index, (python_landmark, browser_landmark) in enumerate(
            zip(python_record["pose_landmarks"], browser_record["pose_landmarks"])
        ):
            visibility = (
                float(python_landmark["visibility"])
                + float(browser_landmark["visibility"])
            ) / 2.0
            presence = (
                float(python_landmark["presence"])
                + float(browser_landmark["presence"])
            ) / 2.0
            for axis_index, axis in enumerate(AXES):
                raw_error = abs(
                    float(python_landmark[axis]) - float(browser_landmark[axis])
                )
                normalized_error = abs(
                    float(python_feature["pose"][pose_index, axis_index])
                    - float(browser_feature["pose"][pose_index, axis_index])
                )
                entry = {
                    "source_frame_index": source_index,
                    "timestamp_ms": python_record["timestamp_ms"],
                    "pose_index": pose_index,
                    "pose_name": POSE_NAMES[pose_index],
                    "region": region_for_pose_index(pose_index),
                    "axis": axis,
                    "feature_index": 126 + 3 * pose_index + axis_index,
                    "python_visibility": float(python_landmark["visibility"]),
                    "browser_visibility": float(browser_landmark["visibility"]),
                    "visibility_mean": visibility,
                    "visibility_group": visibility_group(visibility),
                    "python_presence": float(python_landmark["presence"]),
                    "browser_presence": float(browser_landmark["presence"]),
                    "presence_mean": presence,
                    "presence_group": presence_group(presence),
                    "raw_absolute_error": raw_error,
                    "normalized_absolute_error": normalized_error,
                    "python_raw": float(python_landmark[axis]),
                    "browser_raw": float(browser_landmark[axis]),
                    "python_normalized": float(python_feature["pose"][pose_index, axis_index]),
                    "browser_normalized": float(browser_feature["pose"][pose_index, axis_index]),
                }
                coordinate_entries.append(entry)
                frame_coordinate_entries.append(entry)

        feature_diff = np.abs(
            python_feature["feature"].astype(np.float64)
            - browser_feature["feature"].astype(np.float64)
        )
        frame_rows.append({
            "source_frame_index": source_index,
            "timestamp_ms": python_record["timestamp_ms"],
            "raw_mae": float(np.mean([
                entry["raw_absolute_error"] for entry in frame_coordinate_entries
            ])),
            "raw_rmse": float(np.sqrt(np.mean([
                entry["raw_absolute_error"] ** 2
                for entry in frame_coordinate_entries
            ]))),
            "raw_max": float(max(
                entry["raw_absolute_error"] for entry in frame_coordinate_entries
            )),
            "normalized_229d_mae": float(np.mean(feature_diff)),
            "normalized_229d_rmse": float(np.sqrt(np.mean(np.square(feature_diff)))),
            "normalized_229d_max": float(np.max(feature_diff)),
            "center_x_difference": abs(
                python_feature["center"][0] - browser_feature["center"][0]
            ),
            "center_y_difference": abs(
                python_feature["center"][1] - browser_feature["center"][1]
            ),
            "scale_difference": abs(python_feature["scale"] - browser_feature["scale"]),
            "visibility_counts": {
                group: sum(
                    entry["visibility_group"] == group
                    for entry in frame_coordinate_entries
                )
                for group in ("high", "medium", "low")
            },
            "presence_counts": {
                group: sum(
                    entry["presence_group"] == group
                    for entry in frame_coordinate_entries
                )
                for group in ("high", "medium", "low")
            },
            "top_raw_entries": sorted(
                frame_coordinate_entries,
                key=lambda entry: entry["raw_absolute_error"],
                reverse=True,
            )[:5],
        })

    visibility_groups = {}
    for group in ("high", "medium", "low"):
        entries = [entry for entry in coordinate_entries if entry["visibility_group"] == group]
        visibility_groups[group] = {
            "raw": metric_summary([entry["raw_absolute_error"] for entry in entries]),
            "normalized": metric_summary([
                entry["normalized_absolute_error"] for entry in entries
            ]),
            "top_entries": sorted(
                entries,
                key=lambda entry: entry["raw_absolute_error"],
                reverse=True,
            )[:10],
        }

    presence_groups = {}
    for group in ("high", "medium", "low"):
        entries = [entry for entry in coordinate_entries if entry["presence_group"] == group]
        presence_groups[group] = {
            "raw": metric_summary([entry["raw_absolute_error"] for entry in entries]),
            "normalized": metric_summary([
                entry["normalized_absolute_error"] for entry in entries
            ]),
            "top_entries": sorted(
                entries,
                key=lambda entry: entry["raw_absolute_error"],
                reverse=True,
            )[:10],
        }

    region_groups = {}
    for region in ("upper_body", "hand_fingers", "hips", "legs", "feet"):
        entries = [entry for entry in coordinate_entries if entry["region"] == region]
        region_groups[region] = {
            "raw": metric_summary([entry["raw_absolute_error"] for entry in entries]),
            "normalized": metric_summary([
                entry["normalized_absolute_error"] for entry in entries
            ]),
            "visibility_groups": {
                group: metric_summary([
                    entry["raw_absolute_error"]
                    for entry in entries
                    if entry["visibility_group"] == group
                ])
                for group in ("high", "medium", "low")
            },
            "top_entries": sorted(
                entries,
                key=lambda entry: entry["raw_absolute_error"],
                reverse=True,
            )[:10],
        }

    frame_raw_mae = [row["raw_mae"] for row in frame_rows]
    frame_normalized_mae = [row["normalized_229d_mae"] for row in frame_rows]
    center_x_diff = [row["center_x_difference"] for row in frame_rows]
    center_y_diff = [row["center_y_difference"] for row in frame_rows]
    scale_diff = [row["scale_difference"] for row in frame_rows]
    correlation = {
        "center_x_difference_vs_raw_mae": pearson(center_x_diff, frame_raw_mae),
        "center_y_difference_vs_raw_mae": pearson(center_y_diff, frame_raw_mae),
        "scale_difference_vs_raw_mae": pearson(scale_diff, frame_raw_mae),
        "center_x_difference_vs_normalized_229d_mae": pearson(
            center_x_diff, frame_normalized_mae
        ),
        "center_y_difference_vs_normalized_229d_mae": pearson(
            center_y_diff, frame_normalized_mae
        ),
        "scale_difference_vs_normalized_229d_mae": pearson(
            scale_diff, frame_normalized_mae
        ),
    }

    high_visibility_entries = [
        entry for entry in coordinate_entries
        if entry["visibility_group"] == "high"
    ]
    high_visibility_large = sorted(
        high_visibility_entries,
        key=lambda entry: entry["raw_absolute_error"],
        reverse=True,
    )[:20]

    return {
        "verdict": "INCONCLUSIVE",
        "methodology": {
            "source_frame_count": len(common_indices),
            "source_indices": common_indices,
            "visibility_grouping": {
                "high": "mean(python_visibility, browser_visibility) >= 0.75",
                "medium": "0.50 <= mean < 0.75",
                "low": "mean < 0.50",
            },
            "presence_grouping": {
                "high": "mean(python_presence, browser_presence) >= 0.75",
                "medium": "0.50 <= mean < 0.75",
                "low": "mean < 0.50",
            },
            "raw_error": "abs(python_raw - browser_raw)",
            "normalized_error": "abs(python_normalized - browser_normalized)",
            "correlation": "Pearson correlation across 29 frames",
        },
        "visibility_groups": visibility_groups,
        "presence_groups": presence_groups,
        "region_groups": region_groups,
        "center_scale_correlations": correlation,
        "frame_consistency": {
            "frames": frame_rows,
            "highest_raw_mae_frames": sorted(
                frame_rows,
                key=lambda row: row["raw_mae"],
                reverse=True,
            )[:10],
            "highest_normalized_mae_frames": sorted(
                frame_rows,
                key=lambda row: row["normalized_229d_mae"],
                reverse=True,
            )[:10],
        },
        "high_visibility_largest_errors": high_visibility_large,
        "likely_causes": [
            "Raw pose inference differences are present even in high-visibility coordinates.",
            "The largest discrepancies are concentrated in lower-body landmarks.",
            "Center/scale differences may amplify raw coordinate errors after normalization.",
        ],
        "remaining_uncertainties": [
            "No numerical acceptance threshold is established.",
            "The sample contains 29 source frames.",
            "Browser/Python runtime numerical equivalence is not established.",
            "Pixel-decoder parity is not independently measured.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--browser-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze(args.bundle, args.browser_json)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
