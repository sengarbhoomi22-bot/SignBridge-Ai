import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "mediapipe_229d_parity" / "controlled_alignment_runner.py"


def load_module():
    spec = importlib.util.spec_from_file_location("controlled_alignment", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def base_record(index=0):
    return {
        "source_frame_index": index,
        "timestamp_ms": index * 1000.0,
        "width": 1280,
        "height": 720,
        "png_sha256": "same",
        "processing_status": "processed",
        "hands": [],
        "handedness": [],
        "pose_landmarks": [],
    }


def test_exact_frame_identity_and_empty_result():
    module = load_module()
    result = module.compare_sequences([base_record()], [base_record()])
    assert result["exact_frame_alignment"] is True
    assert result["exact_index_match"] is True
    assert result["identity_mismatch_count"] == 0
    assert result["feature_metrics"]["mean_absolute_error"] == 0.0
    assert result["raw_coordinate_metrics"]["pose"]["shape_mismatch"] is True


def test_frame_identity_mismatch_is_reported():
    module = load_module()
    browser = base_record()
    browser["timestamp_ms"] = 1.0
    result = module.compare_sequences([base_record()], [browser])
    assert result["exact_frame_alignment"] is False
    assert result["identity_mismatch_count"] == 1


def test_missing_source_index_is_alignment_mismatch():
    module = load_module()
    result = module.compare_sequences([base_record(0)], [base_record(1)])
    assert result["exact_frame_alignment"] is False
    assert result["paired_frame_count"] == 0


def test_coordinate_comparison_axes():
    module = load_module()
    python = np.array([[1.0, 2.0, 3.0]])
    browser = np.array([[1.1, 2.2, 3.3]])
    result = module._coordinate_comparison(python, browser)
    assert result["shape_mismatch"] is False
    assert math.isclose(result["axis_metrics"]["x"]["max_absolute_error"], 0.1, abs_tol=1e-12)
    assert math.isclose(result["axis_metrics"]["y"]["max_absolute_error"], 0.2, abs_tol=1e-12)
    assert math.isclose(result["axis_metrics"]["z"]["max_absolute_error"], 0.3, abs_tol=1e-12)


def test_raw_coordinate_aggregate_metrics():
    module = load_module()
    comparisons = [
        {
            "shape_mismatch": False,
            "per_feature": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        },
        {
            "shape_mismatch": False,
            "per_feature": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        },
    ]
    result = module._aggregate_coordinate_metrics(comparisons)
    assert result["shape_mismatch"] is False
    assert math.isclose(result["metrics"]["mean_absolute_error"], 0.4, abs_tol=1e-12)
    assert math.isclose(result["axis_metrics"]["x"]["mean_absolute_error"], 0.3, abs_tol=1e-12)


def test_browser_schema_validation(tmp_path):
    module = load_module()
    path = tmp_path / "browser.json"
    path.write_text(json.dumps({
        "schema_version": "controlled-alignment-browser-1",
        "frames": [],
    }), encoding="utf-8")
    assert module.read_browser_result(path)["frames"] == []
