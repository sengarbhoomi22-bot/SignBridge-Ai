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
