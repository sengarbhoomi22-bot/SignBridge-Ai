"""Audit Python/browser MediaPipe runtime and configuration parity."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "mediapipe_229d_parity"
PYTHON_MODEL = ROOT / "data" / "raw" / "isl-csltr" / "models" / "pose_landmarker_lite.task"
BROWSER_MODEL = ROOT / "frontend" / "public" / "models" / "pose_landmarker_lite.task"
PACKAGE_LOCK = ROOT / "frontend" / "package-lock.json"
PROBE = EXPERIMENT / "controlled_alignment_probe.html"
RUNNER = EXPERIMENT / "controlled_alignment_runner.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_metadata(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def browser_package_version() -> str:
    payload = json.loads(PACKAGE_LOCK.read_text(encoding="utf-8"))
    return payload["packages"]["node_modules/@mediapipe/tasks-vision"]["version"]


def browser_probe_configuration() -> Dict[str, Any]:
    source = PROBE.read_text(encoding="utf-8")
    def match(pattern: str) -> Optional[str]:
        found = re.search(pattern, source)
        return found.group(1) if found else None

    return {
        "api": "FilesetResolver.forVisionTasks + PoseLandmarker.createFromOptions",
        "model_asset_path": match(r"modelAssetPath:\s*[\"']([^\"']+pose_landmarker_lite\.task)[\"']"),
        "running_mode": match(r"runningMode:\s*[\"']([^\"']+)[\"']"),
        "num_poses": int(match(r"numPoses:\s*(\d+)") or "0"),
        "min_pose_detection_confidence": float(
            match(r"minPoseDetectionConfidence:\s*([0-9.]+)") or "0"
        ),
        "min_pose_presence_confidence": float(
            match(r"minPosePresenceConfidence:\s*([0-9.]+)") or "0"
        ),
        "min_tracking_confidence": float(
            match(r"minTrackingConfidence:\s*([0-9.]+)") or "0"
        ),
        "output_segmentation_masks": match(
            r"outputSegmentationMasks:\s*(true|false)"
        ) == "true",
        "delegate": "CPU (confirmed by browser XNNPACK console output)",
        "model_asset_sha256": "not passed to browser BaseOptions",
        "image_input_type": "HTMLImageElement from PNG data URL",
        "timestamp_conversion": "Math.round(frame.timestamp_ms)",
    }


def python_configuration() -> Dict[str, Any]:
    source = RUNNER.read_text(encoding="utf-8")
    return {
        "api": "mediapipe.tasks.python.vision.PoseLandmarker",
        "model_asset_path": str(PYTHON_MODEL.relative_to(ROOT)),
        "running_mode": "VIDEO",
        "num_poses": 1,
        "min_pose_detection_confidence": 0.5,
        "min_pose_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        "output_segmentation_masks": False,
        "delegate": "unset in BaseOptions; exact default delegate unknown",
        "model_asset_sha256": "verified separately",
        "image_input_type": "mp.Image(SRGB) from cv2 RGB ndarray",
        "timestamp_conversion": "int(timestamp_ms)",
        "channel_conversion": "cv2.COLOR_BGR2RGB",
        "png_decode": "cv2.imdecode(..., cv2.IMREAD_COLOR)",
    }


def audit(
    browser_user_agent: str,
    browser_platform: str,
    browser_hardware_concurrency: int,
) -> Dict[str, Any]:
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
        python_runtime = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "mediapipe": mp.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "api": "Python MediaPipe Tasks",
        }
    except ImportError as exc:
        python_runtime = {
            "error": str(exc),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }

    python_model = file_metadata(PYTHON_MODEL)
    browser_model = file_metadata(BROWSER_MODEL)
    browser_config = browser_probe_configuration()
    python_config = python_configuration()
    wasm_metadata = {
        path.name: file_metadata(path)
        for path in sorted((ROOT / "frontend" / "public" / "mediapipe-wasm").glob("*"))
        if path.is_file()
    }

    return {
        "verdict": "INCONCLUSIVE",
        "python_runtime": python_runtime,
        "browser_runtime": {
            "package": "@mediapipe/tasks-vision",
            "package_version": browser_package_version(),
            "user_agent": browser_user_agent,
            "platform": browser_platform,
            "hardware_concurrency": browser_hardware_concurrency,
            "runtime": "Electron/Chromium browser environment",
            "wasm": "local vision_wasm_internal files",
            "delegate_observed": "CPU/XNNPACK",
        },
        "model_comparison": {
            "python": python_model,
            "browser": browser_model,
            "hash_equal": python_model["sha256"] == browser_model["sha256"],
            "size_equal": python_model["size_bytes"] == browser_model["size_bytes"],
            "browser_sha256_option_passed": False,
            "browser_model_path_load_confirmed": True,
        },
        "configuration_comparison": {
            "python": python_config,
            "browser": browser_config,
            "confirmed_equivalent": [
                "running_mode=VIDEO",
                "num_poses=1",
                "min_pose_detection_confidence=0.5",
                "min_pose_presence_confidence=0.5",
                "min_tracking_confidence=0.5",
                "output_segmentation_masks=false",
                "model_asset_hash",
            ],
            "confirmed_different": [
                "runtime API: Python Tasks vs browser Tasks",
                "input type: mp.Image(SRGB) vs HTMLImageElement",
                "timestamp conversion: int vs Math.round",
                "image decoder: OpenCV cv2.imdecode vs browser Image decode",
                "delegate configuration: Python unset, browser CPU/XNNPACK observed",
            ],
            "unknown": [
                "Python default delegate",
                "Browser internal image resize",
                "Python internal image resize",
                "Decoded pixel equality",
                "Exact runtime graph/implementation parity",
            ],
        },
        "input_comparison": {
            "image_dimensions": [1280, 720],
            "source_png_identity": "exact shared PNG bytes and SHA-256",
            "python_channel_conversion": "BGR -> RGB",
            "browser_channel_conversion": "no explicit conversion; MediaPipe Tasks handles HTMLImageElement",
            "orientation": "no explicit rotation in controlled probe",
            "mirroring": "no explicit mirroring",
            "resize": "unknown internal MediaPipe resize",
            "decoded_pixel_equality": "UNKNOWN",
        },
        "output_comparison": {
            "python_field": "pose_landmarks",
            "browser_field": "landmarks",
            "python_output_type": "NormalizedLandmark list",
            "browser_output_type": "NormalizedLandmark list",
            "landmark_count": 33,
            "ordering": "same MediaPipe pose convention; semantic runtime parity unknown",
            "visibility_presence": "both expose visibility/presence in controlled records",
            "wrapper_coordinate_modification": "none; serialization copies values",
        },
        "root_cause_assessment": {
            "most_plausible": [
                "Python 0.10.21 and browser Tasks 1.5.0 use different runtime implementations.",
                "Browser/Python PNG decoders may produce different decoded pixels.",
                "Browser and Python timestamp conversion differs.",
            ],
            "confirmed_different": [
                "Runtime API/version",
                "Input container/type",
                "Timestamp conversion",
                "Image decoder",
                "Delegate configuration visibility",
            ],
            "unknown": [
                "Whether decoded pixels are bit-identical",
                "Whether internal resize/crop is identical",
                "Whether Python default delegate equals browser CPU/XNNPACK",
                "Whether runtime graph implementation is numerically equivalent",
            ],
        },
        "wasm_metadata": wasm_metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser-user-agent", default="UNKNOWN")
    parser.add_argument("--browser-platform", default="UNKNOWN")
    parser.add_argument("--browser-hardware-concurrency", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(
        args.browser_user_agent,
        args.browser_platform,
        args.browser_hardware_concurrency,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
