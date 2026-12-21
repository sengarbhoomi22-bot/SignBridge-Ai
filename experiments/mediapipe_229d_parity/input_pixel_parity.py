"""Exact Python/browser decoded RGB pixel parity audit."""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CONTROLLED_RUNNER = ROOT / "experiments" / "mediapipe_229d_parity" / "controlled_alignment_runner.py"


def load_controlled_runner():
    spec = importlib.util.spec_from_file_location("controlled_alignment", CONTROLLED_RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def rgb_from_png(png_bytes: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV could not decode PNG.")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def canonical_rgb_metrics(rgb: np.ndarray) -> Dict[str, Any]:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB array, got shape {rgb.shape}.")
    canonical = np.ascontiguousarray(rgb, dtype=np.uint8)
    return {
        "width": int(canonical.shape[1]),
        "height": int(canonical.shape[0]),
        "channel_count": 3,
        "dtype": str(canonical.dtype),
        "pixel_min": int(canonical.min()),
        "pixel_max": int(canonical.max()),
        "rgb_sha256": hashlib.sha256(canonical.tobytes()).hexdigest(),
        "rgb_bytes": canonical.tobytes(),
    }


def browser_rgb_from_base64(rgb_base64: str, width: int, height: int) -> np.ndarray:
    rgb_bytes = base64.b64decode(rgb_base64, validate=True)
    expected = width * height * 3
    if len(rgb_bytes) != expected:
        raise ValueError(
            f"Browser RGB byte length mismatch: expected {expected}, got {len(rgb_bytes)}."
        )
    return np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(height, width, 3)


def metric_summary(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mae": 0.0, "rmse": 0.0, "max_absolute_error": 0.0}
    return {
        "mae": float(np.mean(values)),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "max_absolute_error": float(np.max(values)),
    }


def channel_order_check(python_rgb: np.ndarray, browser_rgb: np.ndarray) -> Dict[str, Any]:
    permutations = [
        ("RGB", (0, 1, 2)),
        ("RBG", (0, 2, 1)),
        ("GRB", (1, 0, 2)),
        ("GBR", (1, 2, 0)),
        ("BRG", (2, 0, 1)),
        ("BGR", (2, 1, 0)),
    ]
    candidates = []
    for label, indices in permutations:
        reordered = browser_rgb[:, :, indices]
        difference = np.abs(python_rgb.astype(np.int16) - reordered.astype(np.int16))
        candidates.append({
            "label": label,
            "mae": float(np.mean(difference)),
            "max_absolute_error": float(np.max(difference)),
            "exact": bool(np.array_equal(python_rgb, reordered)),
        })
    candidates.sort(key=lambda row: row["mae"])
    return {
        "direct_rgb_equal": bool(np.array_equal(python_rgb, browser_rgb)),
        "best_permutation": candidates[0],
        "permutations": candidates,
    }


def timestamp_audit(python_timestamp_ms: float, browser_timestamp_ms: float) -> Dict[str, Any]:
    return {
        "source_timestamp_ms": python_timestamp_ms,
        "python_integer_timestamp_ms": int(python_timestamp_ms),
        "browser_round_timestamp_ms": round(python_timestamp_ms),
        "timestamp_difference_ms": abs(
            int(python_timestamp_ms) - round(python_timestamp_ms)
        ),
        "timestamp_conversion_match": int(python_timestamp_ms) == round(python_timestamp_ms),
        "browser_recorded_timestamp_ms": browser_timestamp_ms,
    }


def compare_frame(
    source_index: int,
    python_rgb: np.ndarray,
    browser_rgb: np.ndarray,
    python_timestamp_ms: float,
    browser_timestamp_ms: float,
) -> Dict[str, Any]:
    if python_rgb.shape != browser_rgb.shape:
        return {
            "source_frame_index": source_index,
            "pixel_array_equal": False,
            "shape_mismatch": True,
            "python_shape": list(python_rgb.shape),
            "browser_shape": list(browser_rgb.shape),
            "max_absolute_channel_difference": None,
            "mean_absolute_channel_difference": None,
            "differing_pixel_count": None,
            "differing_channel_count": None,
            "channel_metrics": {},
            "channel_order": channel_order_check(python_rgb, browser_rgb),
            "timestamp_audit": timestamp_audit(
                python_timestamp_ms, browser_timestamp_ms
            ),
        }
    difference = np.abs(python_rgb.astype(np.int16) - browser_rgb.astype(np.int16))
    differing_channels = difference != 0
    channel_metrics = {
        channel: metric_summary(difference[:, :, index])
        for index, channel in enumerate(("R", "G", "B"))
    }
    return {
        "source_frame_index": source_index,
        "pixel_array_equal": bool(np.array_equal(python_rgb, browser_rgb)),
        "shape_mismatch": False,
        "python_shape": list(python_rgb.shape),
        "browser_shape": list(browser_rgb.shape),
        "max_absolute_channel_difference": int(np.max(difference)),
        "mean_absolute_channel_difference": float(np.mean(difference)),
        "differing_pixel_count": int(np.any(differing_channels, axis=2).sum()),
        "differing_channel_count": int(differing_channels.sum()),
        "channel_metrics": channel_metrics,
        "channel_order": channel_order_check(python_rgb, browser_rgb),
        "timestamp_audit": timestamp_audit(
            python_timestamp_ms, browser_timestamp_ms
        ),
    }


def audit(bundle_path: Path, browser_json_path: Path) -> Dict[str, Any]:
    controlled = load_controlled_runner()
    bundle = controlled.read_frame_bundle(bundle_path)
    browser_payload = json.loads(browser_json_path.read_text(encoding="utf-8"))
    if browser_payload.get("schema_version") != "input-pixel-parity-browser-1":
        raise ValueError("Unsupported browser pixel-parity schema.")
    browser_by_index = {
        row["source_frame_index"]: row
        for row in browser_payload["frames"]
    }
    frame_rows = []
    for frame in bundle["frames"]:
        source_index = frame["source_frame_index"]
        browser_row = browser_by_index[source_index]
        python_rgb = rgb_from_png(base64.b64decode(frame["png_base64"], validate=True))
        browser_rgb = browser_rgb_from_base64(
            browser_row["rgb_base64"],
            int(browser_row["width"]),
            int(browser_row["height"]),
        )
        python_metrics = canonical_rgb_metrics(python_rgb)
        browser_metrics = canonical_rgb_metrics(browser_rgb)
        comparison = compare_frame(
            source_index,
            python_rgb,
            browser_rgb,
            float(frame["timestamp_ms"]),
            float(browser_row["browser_timestamp_ms"]),
        )
        frame_rows.append({
            "source_frame_index": source_index,
            "python": {
                "width": python_metrics["width"],
                "height": python_metrics["height"],
                "channel_count": python_metrics["channel_count"],
                "dtype": python_metrics["dtype"],
                "pixel_min": python_metrics["pixel_min"],
                "pixel_max": python_metrics["pixel_max"],
                "rgb_sha256": python_metrics["rgb_sha256"],
            },
            "browser": {
                "width": browser_metrics["width"],
                "height": browser_metrics["height"],
                "channel_count": browser_metrics["channel_count"],
                "dtype": browser_metrics["dtype"],
                "pixel_min": browser_metrics["pixel_min"],
                "pixel_max": browser_metrics["pixel_max"],
                "rgb_sha256": browser_metrics["rgb_sha256"],
                "canvas_color_space": browser_row.get("canvas_color_space"),
            },
            "comparison": comparison,
        })

    exact_count = sum(row["comparison"]["pixel_array_equal"] for row in frame_rows)
    max_difference = max(
        row["comparison"]["max_absolute_channel_difference"]
        for row in frame_rows
        if row["comparison"]["max_absolute_channel_difference"] is not None
    )
    mean_difference = np.mean([
        row["comparison"]["mean_absolute_channel_difference"]
        for row in frame_rows
        if row["comparison"]["mean_absolute_channel_difference"] is not None
    ])
    differing_pixels = sum(
        row["comparison"]["differing_pixel_count"]
        for row in frame_rows
        if row["comparison"]["differing_pixel_count"] is not None
    )
    differing_channels = sum(
        row["comparison"]["differing_channel_count"]
        for row in frame_rows
        if row["comparison"]["differing_channel_count"] is not None
    )
    timestamp_differences = [
        row["comparison"]["timestamp_audit"]
        for row in frame_rows
    ]

    return {
        "verdict": "INCONCLUSIVE",
        "source_frame_count": len(frame_rows),
        "exact_pixel_parity_frame_count": exact_count,
        "frame_count_with_differences": len(frame_rows) - exact_count,
        "maximum_absolute_channel_difference": int(max_difference),
        "mean_absolute_channel_difference": float(mean_difference),
        "total_differing_pixel_count": int(differing_pixels),
        "total_differing_channel_count": int(differing_channels),
        "timestamp_audit": {
            "python_conversion": "int(timestamp_ms)",
            "browser_conversion": "Math.round(timestamp_ms)",
            "frames_with_conversion_difference": sum(
                not row["timestamp_conversion_match"]
                for row in timestamp_differences
            ),
            "max_timestamp_difference_ms": max(
                row["timestamp_difference_ms"] for row in timestamp_differences
            ),
            "rows": timestamp_differences,
        },
        "frames": frame_rows,
        "classification": {
            "exact_pixel_parity": exact_count == len(frame_rows),
            "minor_decoder_rounding": (
                exact_count < len(frame_rows)
                and max_difference <= 1
            ),
            "material_pixel_differences": max_difference > 1,
            "unknown": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--browser-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(args.bundle, args.browser_json)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
