# MediaPipe-to-229D Isolated Parity Report

## Final verdict

**INCONCLUSIVE**

The approved human video was processed by both pipelines, but exact frame parity was not established. Python decoded 853 frames and the browser probe produced 165 frames. Nearest-timestamp mapping paired all 165 browser frames to Python frames, with timestamp deltas up to 52 ms, but this is not proof of exact same-frame correspondence.

## Actual software-test results

The isolated test suite covers:

- 229D feature ordering and dimensions.
- Left/right hand assignment.
- Missing-hand and missing-pose behavior.
- Shoulder normalization edge cases.
- Numerical comparison metrics and per-feature output.
- Alignment mismatch reporting.
- Browser JSON schema validation.

Test result:

- `8 passed`

## Actual human-video results

Approved video properties:

- Path: `experiments/mediapipe_229d_parity/test_data/mediapipe_parity_test.mp4`
- Dimensions: 1280 × 720
- Declared FPS: 29.999718642732542
- Decoded Python frame count: 853
- Python duration estimate: 28.4336 seconds
- Browser duration metadata: 28.451709 seconds
- Browser frame count: 165
- Browser source file: `mediapipe_parity_test.mp4`

The approved human video was processed:

- Python: 853 decoded frames.
- Browser: 165 browser-recorded frames.
- Timestamp mapping: 165 browser frames paired with nearest Python timestamps.
- Maximum timestamp delta: 52 ms.
- Exact frame-index alignment: false.
- Pose count: 1 pose in all 165 paired frames for both pipelines.
- Hand count mismatches: 46 paired frames.
- Handedness assignment mismatches: 46 paired frames.
- Indicator mismatches: 46 paired frames.
- `m_norm` reference code: 0 in all paired frames for both pipelines.

No landmark coordinates were fabricated.

## Numerical results

The 165 nearest-timestamp pairs produced:

- Final 229D feature mean absolute error: `0.12597851845140506`
- Final 229D feature RMSE: `0.3156286995266427`
- Final 229D feature maximum absolute error: `3.7331600189208984`
- 225 coordinate-block mean absolute error: `0.12665584699491825`
- 225 coordinate-block RMSE: `0.31595922974996`
- 225 coordinate-block maximum absolute error: `3.7331600189208984`

Pose raw-coordinate comparison:

- Mean absolute error: `0.02786945877099334`
- RMSE: `0.05536229912347465`
- Maximum absolute error: `0.9298009872436523`
- x: MAE `0.008119105685504856`, RMSE `0.015782733807026796`, max `0.26234400272369385`
- y: MAE `0.024443533710102296`, RMSE `0.05544339810489329`, max `0.9298009872436523`
- z: MAE `0.051045736917372866`, RMSE `0.07662824161410789`, max `0.7498377561569214`

Raw left/right hand comparisons were shape-mismatched because detection counts differed:

- Left hand: Python 2331 landmarks, browser 1932 landmarks.
- Right hand: Python 2289 landmarks, browser 1722 landmarks.

The largest per-feature maximum absolute errors occurred at indices 223, 217, 211, 224, 123, 220, 120, 117, 111, and 114.

The indicator differences were:

- `m_left` index 225: MAE `0.18787878787878787`, RMSE `0.4334498677803327`, max `1.0`
- `m_right` index 226: MAE `0.16363636363636364`, RMSE `0.40451991747794525`, max `1.0`
- `m_pose` index 227: zero difference
- `m_norm` index 228: zero difference

These values describe the nearest-timestamp comparison only. They do not establish exact same-frame parity.

## Tolerance justification

No acceptable error threshold is established by the verified preprocessing semantics.

The experiment reports:

- Mean absolute error.
- RMSE.
- Maximum absolute error.
- Per-feature differences.

The report explicitly sets `tolerance_status` to `NOT ESTABLISHED`. A future isolated prototype must derive tolerances from controlled same-frame runtime evidence rather than choosing thresholds after seeing results.

## Missingness

The existing training representation deliberately zero-fills missing hand/pose blocks and uses separate indicators. The browser probe returns empty arrays. The harness preserves this distinction and never infers coordinates from zeros.

## Scientific limitations

- Browser and Python MediaPipe runtime parity is unknown.
- Browser/Python model asset hashes match, but identical assets do not prove identical output.
- Handedness and mirroring require a controlled known-left/known-right reference.
- Pose index semantics require same-frame browser/Python comparison.
- World coordinates are captured but not used as replacements for normalized image coordinates.
- No model training or evaluation was performed.
- No Signer 7, test partition, restricted benchmark data, or quarantined recording was used.
- Browser frame sampling is not equal to Python frame sampling.
- The browser and Python timestamps are compatible only through nearest-timestamp mapping.
- Exact same-frame correspondence is not established.
- Hand coordinate metrics are incomplete because detection counts differ.

## Files

- `run_parity.py`
- `browser_probe.html`
- `tests/test_parity.py`
- `README.md`
- `report.md`
- `browser_mediapipe_records.json` (local numerical browser output)
- `parity_results.json` (local measured comparison)
