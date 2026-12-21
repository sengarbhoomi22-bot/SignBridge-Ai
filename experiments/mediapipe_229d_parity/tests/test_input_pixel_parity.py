import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "mediapipe_229d_parity" / "input_pixel_parity.py"


def load_module():
    spec = importlib.util.spec_from_file_location("input_pixel_parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_exact_rgb_array_comparison():
    module = load_module()
    rgb = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
    result = module.compare_frame(0, rgb, rgb, 0.0, 0.0)
    assert result["pixel_array_equal"]
    assert result["max_absolute_channel_difference"] == 0
    assert result["differing_pixel_count"] == 0
    assert result["differing_channel_count"] == 0


def test_differing_rgb_metrics():
    module = load_module()
    python_rgb = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    browser_rgb = np.array([[[11, 20, 31], [40, 50, 60]]], dtype=np.uint8)
    result = module.compare_frame(0, python_rgb, browser_rgb, 0.0, 0.0)
    assert not result["pixel_array_equal"]
    assert result["max_absolute_channel_difference"] == 1
    assert result["differing_pixel_count"] == 1
    assert result["differing_channel_count"] == 2


def test_channel_order_check():
    module = load_module()
    python_rgb = np.array([[[10, 20, 30]]], dtype=np.uint8)
    browser_rgb = np.array([[[30, 20, 10]]], dtype=np.uint8)
    result = module.channel_order_check(python_rgb, browser_rgb)
    assert result["direct_rgb_equal"] is False
    assert result["best_permutation"]["label"] == "BGR"
    assert result["best_permutation"]["exact"]


def test_timestamp_audit():
    module = load_module()
    result = module.timestamp_audit(1000.9, 1001)
    assert result["python_integer_timestamp_ms"] == 1000
    assert result["browser_round_timestamp_ms"] == 1001
    assert result["timestamp_difference_ms"] == 1


def test_browser_json_schema(tmp_path):
    module = load_module()
    path = tmp_path / "browser.json"
    path.write_text(json.dumps({
        "schema_version": "input-pixel-parity-browser-1",
        "frames": [],
    }), encoding="utf-8")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "input-pixel-parity-browser-1"
