import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "mediapipe_229d_parity" / "visibility_presence_analysis.py"


def load_module():
    spec = importlib.util.spec_from_file_location("visibility_analysis", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_visibility_group_boundaries():
    module = load_module()
    assert module.visibility_group(0.75) == "high"
    assert module.visibility_group(0.749) == "medium"
    assert module.visibility_group(0.50) == "medium"
    assert module.visibility_group(0.499) == "low"


def test_presence_group_boundaries():
    module = load_module()
    assert module.presence_group(0.75) == "high"
    assert module.presence_group(0.50) == "medium"
    assert module.presence_group(0.499) == "low"


def test_region_mapping():
    module = load_module()
    assert module.region_for_pose_index(0) == "upper_body"
    assert module.region_for_pose_index(17) == "hand_fingers"
    assert module.region_for_pose_index(23) == "hips"
    assert module.region_for_pose_index(25) == "legs"
    assert module.region_for_pose_index(32) == "feet"


def test_metric_summary():
    module = load_module()
    result = module.metric_summary([1.0, 2.0, 3.0])
    assert result["count"] == 3
    assert result["mae"] == 2.0
    assert result["median_absolute_error"] == 2.0
