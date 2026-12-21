import importlib.util
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "mediapipe_229d_parity" / "runtime_inference_comparison.py"


def load_module():
    spec = importlib.util.spec_from_file_location("runtime_inference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_metric_summary_and_p95():
    module = load_module()
    result = module.metric_summary([1.0, 2.0, 3.0, 100.0])
    assert result["mae"] == 26.5
    assert math.isclose(result["p95_absolute_error"], 85.45, abs_tol=1e-12)
    assert result["max_absolute_error"] == 100.0


def test_pose_coordinate_comparison():
    module = load_module()
    left = {
        "pose_landmarks": [{
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
            "visibility": 0.9,
            "presence": 0.8,
        }],
    }
    right = {
        "pose_landmarks": [{
            "x": 1.1,
            "y": 2.2,
            "z": 3.3,
            "visibility": 0.9,
            "presence": 0.8,
        }],
    }
    result = module.pose_coordinate_comparison(left, right)
    assert result["shape_mismatch"] is False
    assert math.isclose(result["raw"]["mae"], 0.2, abs_tol=1e-12)
    assert math.isclose(result["raw"]["max_absolute_error"], 0.3, abs_tol=1e-12)


def test_missing_pose_shape_mismatch():
    module = load_module()
    result = module.pose_coordinate_comparison(
        {"pose_landmarks": []},
        {"pose_landmarks": [{"x": 1.0, "y": 2.0, "z": 3.0}]},
    )
    assert result["shape_mismatch"] is True


def test_invalid_values_are_reported():
    module = load_module()
    left = {
        "pose_landmarks": [{
            "x": float("nan"),
            "y": 2.0,
            "z": 3.0,
            "visibility": 0.9,
            "presence": 0.8,
        }],
    }
    right = {
        "pose_landmarks": [{
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
            "visibility": 0.9,
            "presence": 0.8,
        }],
    }
    result = module.pose_coordinate_comparison(left, right)
    assert result["invalid_value_count"] == 1


def test_threshold_evaluation():
    module = load_module()
    comparison = {
        "exact_index_match": True,
        "identity_matches": True,
        "raw": {
            "mae": 0.001,
            "rmse": 0.002,
            "p95_absolute_error": 0.003,
            "max_absolute_error": 0.004,
        },
        "normalized_229d_pose": {
            "mae": 0.001,
            "rmse": 0.002,
            "p95_absolute_error": 0.003,
            "max_absolute_error": 0.004,
        },
    }
    assert module.evaluate_thresholds(comparison)["all_pass"]
