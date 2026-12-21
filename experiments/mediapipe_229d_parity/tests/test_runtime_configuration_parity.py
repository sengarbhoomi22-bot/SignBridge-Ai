import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "mediapipe_229d_parity" / "runtime_configuration_audit.py"


def load_module():
    spec = importlib.util.spec_from_file_location("runtime_audit", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_model_hashes_and_sizes_match():
    module = load_module()
    payload = module.audit("UNKNOWN", "UNKNOWN", 0)
    assert payload["model_comparison"]["hash_equal"]
    assert payload["model_comparison"]["size_equal"]


def test_browser_and_python_configuration_are_compared():
    module = load_module()
    payload = module.audit("test-user-agent", "Win32", 14)
    comparison = payload["configuration_comparison"]
    assert comparison["python"]["running_mode"] == "VIDEO"
    assert comparison["browser"]["running_mode"] == "VIDEO"
    assert comparison["browser"]["timestamp_conversion"] == "Math.round(frame.timestamp_ms)"
    assert comparison["python"]["timestamp_conversion"] == "int(timestamp_ms)"


def test_input_and_output_fields_are_recorded():
    module = load_module()
    payload = module.audit("test-user-agent", "Win32", 14)
    assert payload["input_comparison"]["image_dimensions"] == [1280, 720]
    assert payload["output_comparison"]["landmark_count"] == 33
    assert payload["verdict"] == "INCONCLUSIVE"
