# Isolated MediaPipe-to-229D Parity Experiment

This experiment is separate from production frontend, backend, and preprocessing code.

It supports:

- Python MediaPipe extraction.
- Browser MediaPipe extraction.
- Exact 229D preprocessing formulas from `scripts/preprocess_isl_csltr.py`.
- Numerical comparison of corresponding frames.

## Human-video gate

The approved human video is stored locally at:

```text
experiments/mediapipe_229d_parity/test_data/mediapipe_parity_test.mp4
```

The video is intentionally not committed. Do not substitute synthetic images, fabricated landmarks, Signer 7, test data, or quarantined recordings.

## Browser extraction

From the repository root:

```powershell
python -m http.server 8765
```

Open:

```text
http://127.0.0.1:8765/experiments/mediapipe_229d_parity/browser_probe.html
```

Select the approved human video, run extraction, and download `browser_mediapipe_records.json`.

The browser probe:

- Does not upload or store the video.
- Does not log raw frames or images.
- Records only numerical landmark data and metadata.
- Uses the existing frontend model and WASM assets.

## Python extraction and comparison

Run:

```powershell
python experiments\mediapipe_229d_parity\run_parity.py ^
  --video experiments\mediapipe_229d_parity\test_data\mediapipe_parity_test.mp4 ^
  --browser-json experiments\mediapipe_229d_parity\browser_mediapipe_records.json ^
  --output experiments\mediapipe_229d_parity\parity_results.json
```

The runner:

- Extracts Python MediaPipe landmarks from the same video.
- Applies the existing shoulder/hip/temporal/frame-center normalization formulas.
- Applies existing hand slot assignment and 229D assembly.
- Reports per-frame and per-feature numerical differences.
- Does not invent an acceptable error threshold.

## Controlled same-frame comparison

The controlled experiment uses the same lossless PNG source frames in both runtimes:

```powershell
python experiments\mediapipe_229d_parity\controlled_alignment_runner.py ^
  --video experiments\mediapipe_229d_parity\test_data\mediapipe_parity_test.mp4 ^
  --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json ^
  --stride 30
```

Open:

```text
http://127.0.0.1:8765/experiments/mediapipe_229d_parity/controlled_alignment_probe.html
```

Select the generated frame bundle, run browser extraction, and save
`controlled_alignment_browser_records.json`.

Then compare:

```powershell
python experiments\mediapipe_229d_parity\controlled_alignment_runner.py ^
  --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json ^
  --browser-json experiments\mediapipe_229d_parity\controlled_alignment_browser_records.json ^
  --output experiments\mediapipe_229d_parity\controlled_alignment_results.json
```

The controlled probe:

- Processes the exact source frame index and timestamp recorded in the bundle.
- Supplies the same PNG bytes to browser MediaPipe.
- Records dimensions, PNG SHA-256, processing status, and source identity.
- Does not use browser video playback cadence or nearest-timestamp matching.

## Pose discrepancy investigation

Generate the separate pose discrepancy report data with:

```powershell
python experiments\mediapipe_229d_parity\pose_discrepancy_investigation.py ^
  --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json ^
  --browser-json experiments\mediapipe_229d_parity\controlled_alignment_browser_records.json ^
  --output experiments\mediapipe_229d_parity\pose_discrepancy_investigation.json
```

The report is:

```text
experiments/mediapipe_229d_parity/pose-discrepancy-investigation.md
```

## Visibility/presence analysis

Generate the separate visibility/presence investigation with:

```powershell
python experiments\mediapipe_229d_parity\visibility_presence_analysis.py ^
  --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json ^
  --browser-json experiments\mediapipe_229d_parity\controlled_alignment_browser_records.json ^
  --output experiments\mediapipe_229d_parity\visibility_presence_analysis.json
```

The report is:

```text
experiments/mediapipe_229d_parity/visibility-presence-analysis.md
```

## Runtime and configuration parity audit

Generate the runtime/configuration audit with:

```powershell
python experiments\mediapipe_229d_parity\runtime_configuration_audit.py ^
  --browser-user-agent "<actual browser user agent>" ^
  --browser-platform Win32 ^
  --browser-hardware-concurrency 14 ^
  --output experiments\mediapipe_229d_parity\runtime_configuration_parity.json
```

The report is:

```text
experiments/mediapipe_229d_parity/runtime-configuration-parity.md
```

## Exact input pixel parity

Generate the browser RGB pixel records and run the exact pixel comparison:

```powershell
python experiments\mediapipe_229d_parity\input_pixel_parity.py ^
  --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json ^
  --browser-json experiments\mediapipe_229d_parity\input_pixel_parity_browser_records.json ^
  --output experiments\mediapipe_229d_parity\input_pixel_parity.json
```

The browser probe is:

```text
experiments/mediapipe_229d_parity/input_pixel_parity_probe.html
```

The report is:

```text
experiments/mediapipe_229d_parity/input-pixel-parity.md
```

## Runtime inference comparison

Run the Python default versus explicit CPU versus browser CPU comparison:

```powershell
python experiments\mediapipe_229d_parity\runtime_inference_comparison.py ^
  --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json ^
  --browser-json experiments\mediapipe_229d_parity\runtime_inference_browser_records.json ^
  --output experiments\mediapipe_229d_parity\runtime_inference_results.json
```

The report is:

```text
experiments/mediapipe_229d_parity/runtime-inference-comparison.md
```

## Tests

Use an environment containing `numpy`, `cv2`, and `mediapipe`:

```powershell
python -m pytest -q experiments\mediapipe_229d_parity\tests\test_parity.py
```

## Scientific limitations

- No approved human video is available.
- Browser/Python runtime parity is not established.
- No acceptable numerical tolerance is claimed.
- A matching dimension is not parity.
- World landmarks are recorded but not substituted for normalized image landmarks.
- The existing 229D preprocessing pipeline remains unchanged.
