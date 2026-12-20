import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "mediapipe_229d_parity" / "run_parity.py"


def load_module():
    spec = importlib.util.spec_from_file_location("parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_feature_order_and_dimension():
    module = load_module()
    preprocessor = module.load_preprocessor()
    pose = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 33
    pose[11] = {"x": 0.4, "y": 0.5, "z": 0.0}
    pose[12] = {"x": 0.6, "y": 0.5, "z": 0.0}
    record = {
        "hands": [[{"x": 0.6, "y": 0.5, "z": 0.1}] * 21],
        "handedness": [[{"category_name": "Left", "score": 1.0}]],
        "pose_landmarks": pose,
    }
    result = module.feature_frame(record, preprocessor, None, 0)
    assert result["feature"].shape == (229,)
    assert result["indicators"].tolist() == [1.0, 0.0, 1.0, 1.0]
    assert result["left_hand"].shape == (21, 3)
    assert result["right_hand"].shape == (21, 3)
    assert result["pose"].shape == (33, 3)


def test_hand_slot_assignment():
    module = load_module()
    hands = [
        [{"x": 0.1, "y": 0.2, "z": 0.3}] * 21,
        [{"x": 0.7, "y": 0.8, "z": 0.9}] * 21,
    ]
    handedness = [
        [{"category_name": "Right", "score": 1.0}],
        [{"category_name": "Left", "score": 1.0}],
    ]
    left, right, m_left, m_right = module.assign_hands(hands, handedness)
    assert left[0].x == 0.7
    assert right[0].x == 0.1
    assert (m_left, m_right) == (1.0, 1.0)


def test_missing_hand_and_pose_are_zero_filled():
    module = load_module()
    preprocessor = module.load_preprocessor()
    result = module.feature_frame(
        {"hands": [], "handedness": [], "pose_landmarks": []},
        preprocessor,
        None,
        0,
    )
    assert result["indicators"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert np.count_nonzero(result["left_hand"]) == 0
    assert np.count_nonzero(result["right_hand"]) == 0
    assert np.count_nonzero(result["pose"]) == 0


def test_normalization_edge_cases():
    module = load_module()
    preprocessor = module.load_preprocessor()
    pose = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 33
    pose[11] = {"x": 0.4, "y": 0.5, "z": 0.0}
    pose[12] = {"x": 0.6, "y": 0.5, "z": 0.0}
    result = module.feature_frame(
        {"hands": [], "handedness": [], "pose_landmarks": pose},
        preprocessor,
        None,
        0,
    )
    assert result["reference_code"] == 0
    assert result["m_norm"] == 1.0
    assert result["center"] == (0.5, 0.5)
    assert math.isclose(result["scale"], 0.2, abs_tol=1e-12)


def test_comparison_metrics_and_per_feature_output():
    module = load_module()
    python_records = [{
        "frame_index": 0,
        "hands": [],
        "handedness": [],
        "pose_landmarks": [],
    }]
    browser_records = [{
        "frame_index": 0,
        "hands": [],
        "handedness": [],
        "pose_landmarks": [],
    }]
    result = module.compare_sequences(python_records, browser_records)
    assert result["alignment_mismatch"] is False
    assert result["feature_metrics"]["mean_absolute_error"] == 0.0
    assert result["feature_metrics"]["rmse"] == 0.0
    assert result["feature_metrics"]["max_absolute_error"] == 0.0
    assert len(result["per_feature_metrics"]) == 229


def test_raw_coordinate_comparison_and_assignment():
    module = load_module()
    python_records = [{
        "frame_index": 0,
        "hands": [[{"x": 0.1, "y": 0.2, "z": 0.3}] * 21],
        "handedness": [[{"category_name": "Left", "score": 1.0}]],
        "pose_landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 33,
    }]
    browser_records = [{
        "frame_index": 0,
        "hands": [[{"x": 0.1, "y": 0.2, "z": 0.3}] * 21],
        "handedness": [[{"category_name": "Left", "score": 1.0}]],
        "pose_landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 33,
    }]
    result = module.compare_sequences(python_records, browser_records)
    frame = result["frames"][0]
    assert frame["hand_assignment_python"] == ["Left"]
    assert frame["hand_assignment_browser"] == ["Left"]
    assert frame["hand_coordinate_comparison"]["Left"]["metrics"]["max_absolute_error"] == 0.0
    assert frame["pose_coordinate_comparison"]["metrics"]["max_absolute_error"] == 0.0


def test_alignment_mismatch_is_reported():
    module = load_module()
    result = module.compare_sequences(
        [{"frame_index": 0, "hands": [], "handedness": [], "pose_landmarks": []}],
        [{"frame_index": 1, "hands": [], "handedness": [], "pose_landmarks": []}],
    )
    assert result["alignment_mismatch"] is True
    assert result["common_frame_count"] == 0


def test_browser_json_schema_validation():
    module = load_module()
    path = Path(__file__).with_name("browser.json")
    path.write_text(json.dumps({"schema_version": "mediapipe-browser-1", "frames": []}), encoding="utf-8")
    try:
        assert module.read_browser_json(path)["frames"] == []
    finally:
        path.unlink()
