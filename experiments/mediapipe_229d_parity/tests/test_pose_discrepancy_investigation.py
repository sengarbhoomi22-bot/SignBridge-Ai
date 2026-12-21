import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "mediapipe_229d_parity" / "pose_discrepancy_investigation.py"


def load_module():
    spec = importlib.util.spec_from_file_location("pose_investigation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_feature_mapping():
    module = load_module()
    assert module.feature_mapping(177)["pose_index"] == 17
    assert module.feature_mapping(177)["axis"] == "x"
    assert module.feature_mapping(223)["pose_index"] == 32
    assert module.feature_mapping(223)["axis"] == "y"


def test_region_mapping():
    module = load_module()
    assert module.region_for_pose_index(17) == "hand_fingers"
    assert module.region_for_pose_index(23) == "hips"
    assert module.region_for_pose_index(25) == "legs"
    assert module.region_for_pose_index(29) == "feet"


def test_metric_summary():
    module = load_module()
    result = module.metric_summary([1.0, 2.0, 3.0])
    assert result["mean_absolute_error"] == 2.0
    assert result["max_absolute_error"] == 3.0
