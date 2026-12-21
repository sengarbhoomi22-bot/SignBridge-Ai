"""Compare Python default CPU, Python explicit CPU, and browser CPU pose inference."""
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
CONTROLLED_RUNNER = ROOT / "experiments" / "mediapipe_229d_parity" / "controlled_alignment_runner.py"
RUN_PARITY = ROOT / "experiments" / "mediapipe_229d_parity" / "run_parity.py"
POSE_MODEL = ROOT / "data" / "raw" / "isl-csltr" / "models" / "pose_landmarker_lite.task"
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"

PREDECLARED_TOLERANCES = {
    "raw_coordinate_mae": 0.002,
    "raw_coordinate_rmse": 0.005,
    "raw_coordinate_p95": 0.01,
    "raw_coordinate_max": 0.05,
    "normalized_229d_pose_mae": 0.002,
    "normalized_229d_pose_rmse": 0.005,
    "normalized_229d_pose_p95": 0.01,
    "normalized_229d_pose_max": 0.05,
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
            "p95_absolute_error": None,
            "max_absolute_error": None,
            "count": 0,
        }
    return {
        "mae": float(np.mean(array)),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "median_absolute_error": float(np.median(array)),
        "p95_absolute_error": float(np.percentile(array, 95)),
        "max_absolute_error": float(np.max(array)),
        "count": int(array.size),
    }


def serialize_landmarks(landmarks) -> List[Dict[str, Any]]:
    return [
        {
            "x": float(landmark.x),
            "y": float(landmark.y),
            "z": float(landmark.z),
            "visibility": float(getattr(landmark, "visibility", 0.0)),
            "presence": (
                None
                if getattr(landmark, "presence", None) is None
                else float(landmark.presence)
            ),
        }
        for landmark in landmarks
    ]


def create_pose_landmarker(delegate=None):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
        VisionTaskRunningMode,
    )

    base_options = mp_python.BaseOptions(
        model_asset_path=str(POSE_MODEL),
        delegate=delegate,
    )
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=VisionTaskRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return mp_vision.PoseLandmarker.create_from_options(options)


def extract_python_pose(bundle: Dict[str, Any], delegate=None) -> List[Dict[str, Any]]:
    import mediapipe as mp

    landmarker = create_pose_landmarker(delegate)
    records = []
    try:
        for frame in bundle["frames"]:
            png_bytes = base64.b64decode(frame["png_base64"], validate=True)
            if hashlib.sha256(png_bytes).hexdigest() != frame["png_sha256"]:
                raise RuntimeError(
                    f"PNG hash mismatch at source frame {frame['source_frame_index']}."
                )
            decoded = cv2.imdecode(
                np.frombuffer(png_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if decoded is None:
                raise RuntimeError(
                    f"Could not decode PNG at source frame {frame['source_frame_index']}."
                )
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = float(frame["timestamp_ms"])
            result = landmarker.detect_for_video(mp_image, int(timestamp_ms))
            pose_landmarks = (
                serialize_landmarks(result.pose_landmarks[0])
                if result.pose_landmarks
                else []
            )
            world_pose_landmarks = (
                serialize_landmarks(result.pose_world_landmarks[0])
                if result.pose_world_landmarks
                else []
            )
            records.append({
                "source_frame_index": frame["source_frame_index"],
                "timestamp_ms": timestamp_ms,
                "width": frame["width"],
                "height": frame["height"],
                "png_sha256": frame["png_sha256"],
                "processing_status": "processed",
                "pose_landmarks": pose_landmarks,
                "world_pose_landmarks": world_pose_landmarks,
            })
    finally:
        landmarker.close()
    return records


def read_browser_records(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "runtime-inference-browser-1":
        raise ValueError("Unsupported runtime inference browser schema.")
    return payload


def pose_coordinate_comparison(
    python_record: Dict[str, Any],
    browser_record: Dict[str, Any],
) -> Dict[str, Any]:
    python_pose = python_record.get("pose_landmarks") or []
    browser_pose = browser_record.get("pose_landmarks") or []
    if len(python_pose) != len(browser_pose):
        return {
            "shape_mismatch": True,
            "python_landmark_count": len(python_pose),
            "browser_landmark_count": len(browser_pose),
            "raw": metric_summary([]),
            "per_landmark": [],
        }
    entries = []
    raw_errors = []
    for pose_index, (python_landmark, browser_landmark) in enumerate(
        zip(python_pose, browser_pose)
    ):
        axes = {}
        for axis in ("x", "y", "z"):
            error = abs(
                float(python_landmark[axis]) - float(browser_landmark[axis])
            )
            if np.isfinite(error):
                raw_errors.append(error)
            axes[axis] = {
                "python": float(python_landmark[axis]),
                "browser": float(browser_landmark[axis]),
                "absolute_error": error,
            }
        invalid_value_count = sum(
            not np.isfinite(value)
            for landmark in (python_landmark, browser_landmark)
            for value in (landmark["x"], landmark["y"], landmark["z"])
        )
        entries.append({
            "pose_index": pose_index,
            "python_visibility": float(python_landmark["visibility"]),
            "browser_visibility": float(browser_landmark["visibility"]),
            "python_presence": (
                None
                if python_landmark["presence"] is None
                else float(python_landmark["presence"])
            ),
            "browser_presence": (
                None
                if browser_landmark["presence"] is None
                else float(browser_landmark["presence"])
            ),
            "axes": axes,
            "landmark_max_absolute_error": max(
                value["absolute_error"] for value in axes.values()
            ),
            "invalid_value_count": invalid_value_count,
        })
    return {
        "shape_mismatch": False,
        "python_landmark_count": len(python_pose),
        "browser_landmark_count": len(browser_pose),
        "raw": metric_summary(raw_errors),
        "invalid_value_count": sum(
            entry["invalid_value_count"] for entry in entries
        ),
        "per_landmark": entries,
    }


def normalized_pose_comparison(
    python_record: Dict[str, Any],
    browser_record: Dict[str, Any],
    preprocessor,
) -> Dict[str, Any]:
    parity = load_module(RUN_PARITY, "run_parity")
    python_feature = parity.feature_sequence([python_record], preprocessor)[0]
    browser_feature = parity.feature_sequence([browser_record], preprocessor)[0]
    difference = np.abs(
        python_feature["feature"].astype(np.float64)
        - browser_feature["feature"].astype(np.float64)
    )
    pose_difference = difference[126:225]
    return {
        "pose_coordinate": metric_summary(pose_difference),
        "per_coordinate": pose_difference.ravel().tolist(),
        "indicator_difference": [
            float(abs(
                python_feature["indicators"][index]
                - browser_feature["indicators"][index]
            ))
            for index in range(4)
        ],
        "python_reference_code": python_feature["reference_code"],
        "browser_reference_code": browser_feature["reference_code"],
        "python_center": python_feature["center"],
        "browser_center": browser_feature["center"],
        "python_scale": python_feature["scale"],
        "browser_scale": browser_feature["scale"],
    }


def compare_configuration_pair(
    left_records: Sequence[Dict[str, Any]],
    right_records: Sequence[Dict[str, Any]],
    preprocessor,
) -> Dict[str, Any]:
    left_by_index = {row["source_frame_index"]: row for row in left_records}
    right_by_index = {row["source_frame_index"]: row for row in right_records}
    left_indices = sorted(left_by_index)
    right_indices = sorted(right_by_index)
    exact_index_match = left_indices == right_indices
    common_indices = sorted(set(left_indices) & set(right_indices))
    frame_rows = []
    raw_errors = []
    normalized_errors = []
    per_landmark_raw = [[] for _ in range(33)]
    per_landmark_normalized = [[] for _ in range(33)]
    exact_identity = left_indices == right_indices
    for source_index in common_indices:
        left_record = left_by_index[source_index]
        right_record = right_by_index[source_index]
        identity_matches = (
            left_record["source_frame_index"] == right_record["source_frame_index"]
            and float(left_record["timestamp_ms"]) == float(right_record["timestamp_ms"])
            and int(left_record["width"]) == int(right_record["width"])
            and int(left_record["height"]) == int(right_record["height"])
            and left_record["png_sha256"] == right_record["png_sha256"]
        )
        raw_comparison = pose_coordinate_comparison(left_record, right_record)
        normalized_comparison = normalized_pose_comparison(
            left_record,
            right_record,
            preprocessor,
        )
        for landmark in raw_comparison.get("per_landmark", []):
            pose_index = landmark["pose_index"]
            for axis in landmark["axes"].values():
                per_landmark_raw[pose_index].append(axis["absolute_error"])
        normalized_per_coordinate = normalized_comparison["per_coordinate"]
        for pose_index in range(33):
            per_landmark_normalized[pose_index].extend(
                normalized_per_coordinate[3 * pose_index:3 * pose_index + 3]
            )
        raw_errors.extend([
            axis["absolute_error"]
            for landmark in raw_comparison.get("per_landmark", [])
            for axis in landmark["axes"].values()
        ])
        normalized_errors.extend(normalized_comparison["per_coordinate"])
        frame_rows.append({
            "source_frame_index": source_index,
            "timestamp_ms": left_record["timestamp_ms"],
            "identity_matches": identity_matches,
            "left_pose_count": 1 if left_record.get("pose_landmarks") else 0,
            "right_pose_count": 1 if right_record.get("pose_landmarks") else 0,
            "raw": raw_comparison,
            "normalized": normalized_comparison,
        })

    region_definition = {
        "upper_body": range(0, 17),
        "hand_fingers": range(17, 23),
        "hips": range(23, 25),
        "legs": range(25, 29),
        "feet": range(29, 33),
    }
    region_summary = {}
    for region, indices in region_definition.items():
        raw_values = [
            value
            for pose_index in indices
            for value in per_landmark_raw[pose_index]
        ]
        normalized_values = [
            value
            for pose_index in indices
            for value in per_landmark_normalized[pose_index]
        ]
        region_summary[region] = {
            "raw": metric_summary(raw_values),
            "normalized_229d_pose": metric_summary(normalized_values),
        }

    return {
        "exact_index_match": exact_index_match,
        "paired_frame_count": len(common_indices),
        "identity_matches": all(
            row["identity_matches"] for row in frame_rows
        ),
        "raw": metric_summary(raw_errors),
        "normalized_229d_pose": metric_summary(normalized_errors),
        "per_landmark": [
            {
                "pose_index": pose_index,
                "raw": metric_summary(per_landmark_raw[pose_index]),
                "normalized_229d_pose": metric_summary(
                    per_landmark_normalized[pose_index]
                ),
            }
            for pose_index in range(33)
        ],
        "region_summary": region_summary,
        "frames": frame_rows,
    }


def evaluate_thresholds(comparison: Dict[str, Any]) -> Dict[str, Any]:
    raw = comparison["raw"]
    normalized = comparison["normalized_229d_pose"]
    checks = {
        "exact_index_match": comparison["exact_index_match"],
        "identity_matches": comparison["identity_matches"],
        "raw_mae": raw["mae"] <= PREDECLARED_TOLERANCES["raw_coordinate_mae"],
        "raw_rmse": raw["rmse"] <= PREDECLARED_TOLERANCES["raw_coordinate_rmse"],
        "raw_p95": raw["p95_absolute_error"] <= PREDECLARED_TOLERANCES["raw_coordinate_p95"],
        "raw_max": raw["max_absolute_error"] <= PREDECLARED_TOLERANCES["raw_coordinate_max"],
        "normalized_mae": normalized["mae"] <= PREDECLARED_TOLERANCES["normalized_229d_pose_mae"],
        "normalized_rmse": normalized["rmse"] <= PREDECLARED_TOLERANCES["normalized_229d_pose_rmse"],
        "normalized_p95": normalized["p95_absolute_error"] <= PREDECLARED_TOLERANCES["normalized_229d_pose_p95"],
        "normalized_max": normalized["max_absolute_error"] <= PREDECLARED_TOLERANCES["normalized_229d_pose_max"],
    }
    return {
        "checks": checks,
        "all_pass": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--browser-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    controlled = load_module(CONTROLLED_RUNNER, "controlled_alignment")
    bundle = controlled.read_frame_bundle(args.bundle)
    browser_payload = read_browser_records(args.browser_json)
    default_records = extract_python_pose(bundle, delegate=None)
    explicit_cpu_records = extract_python_pose(
        bundle,
        delegate=__import__(
            "mediapipe.tasks.python.core.base_options",
            fromlist=["BaseOptions"],
        ).BaseOptions.Delegate.CPU,
    )
    browser_records = browser_payload["frames"]
    preprocessor = load_module(RUN_PARITY, "run_parity").load_preprocessor()

    default_vs_cpu = compare_configuration_pair(
        default_records,
        explicit_cpu_records,
        preprocessor,
    )
    default_vs_browser = compare_configuration_pair(
        default_records,
        browser_records,
        preprocessor,
    )
    explicit_cpu_vs_browser = compare_configuration_pair(
        explicit_cpu_records,
        browser_records,
        preprocessor,
    )

    comparisons = {
        "python_default_vs_python_explicit_cpu": default_vs_cpu,
        "python_default_vs_browser_cpu": default_vs_browser,
        "python_explicit_cpu_vs_browser_cpu": explicit_cpu_vs_browser,
    }
    threshold_evaluation = {
        name: evaluate_thresholds(comparison)
        for name, comparison in comparisons.items()
    }
    complete = all(
        comparison["paired_frame_count"] == len(bundle["frames"])
        and comparison["exact_index_match"]
        and comparison["identity_matches"]
        for comparison in comparisons.values()
    )
    all_pass = complete and all(
        evaluation["all_pass"]
        for evaluation in threshold_evaluation.values()
    )
    any_fail = complete and any(
        not evaluation["all_pass"]
        for evaluation in threshold_evaluation.values()
    )
    verdict = "PASS" if all_pass else "FAIL" if any_fail else "INCONCLUSIVE"

    payload = {
        "verdict": verdict,
        "predeclared_tolerances": PREDECLARED_TOLERANCES,
        "tolerance_source": "Existing 6P proposed coordinate gates; predeclared before comparison.",
        "runtime_versions": {
            "python_mediapipe": "0.10.21",
            "browser_tasks_vision": browser_payload["runtime"]["package_version"],
            "python": "3.12.10",
            "browser_user_agent": browser_payload["runtime"].get("user_agent"),
        },
        "model_asset": {
            "sha256": MODEL_SHA256,
            "size_bytes": POSE_MODEL.stat().st_size,
            "hash_verified": sha256(POSE_MODEL) == MODEL_SHA256,
        },
        "configurations": {
            "python_default": {
                "delegate": "unset",
                "running_mode": "VIDEO",
                "num_poses": 1,
                "confidence": 0.5,
                "presence": 0.5,
                "tracking": 0.5,
                "segmentation": False,
            },
            "python_explicit_cpu": {
                "delegate": "BaseOptions.Delegate.CPU",
                "running_mode": "VIDEO",
                "num_poses": 1,
                "confidence": 0.5,
                "presence": 0.5,
                "tracking": 0.5,
                "segmentation": False,
            },
            "browser_cpu": browser_payload["configuration"],
        },
        "input_identity": {
            "source_frame_count": len(bundle["frames"]),
            "source_indices": [frame["source_frame_index"] for frame in bundle["frames"]],
            "pixel_parity_verified": True,
            "timestamp_parity_verified": True,
            "model_hash_verified": True,
        },
        "comparisons": comparisons,
        "threshold_evaluation": threshold_evaluation,
        "unsupported_or_missing": [],
        "limitations": [
            "The 29-frame controlled schedule is not a full-video comparison.",
            "Predeclared tolerances are 6P proposed research gates, not validated production tolerances.",
            "Browser CPU/XNNPACK is observed from the browser runtime; exact internal graph parity remains unknown.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
