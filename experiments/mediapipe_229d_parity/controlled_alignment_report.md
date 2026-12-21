# Controlled Same-Frame MediaPipe-to-229D Alignment Report

## Final verdict

**INCONCLUSIVE**

This report records the controlled same-frame experiment. A final PASS or FAIL is not asserted because no acceptable numerical tolerance is established by the verified preprocessing semantics.

## Sampling method

The controlled runner creates a shared lossless PNG frame bundle from the approved human video:

- Source frame index is recorded.
- Source timestamp is `source_frame_index / source_fps * 1000`.
- Decoded width and height are recorded.
- PNG bytes are SHA-256 hashed.
- The default schedule is every 30th decoded source frame.
- The same PNG bytes are supplied to Python and browser MediaPipe.

This avoids browser playback cadence and nearest-timestamp matching.

## Why the original browser probe produced approximately 6 FPS

The original probe processed the video in real time:

- It used `requestAnimationFrame`.
- It called synchronous `detectForVideo` for hand and pose on each callback.
- It did not request a fixed source-frame schedule.
- MediaPipe processing time was longer than the browser's frame interval.

The browser therefore processed only about 165 frames from a 28.45-second video, approximately 5.8 FPS. It was not evidence that the source video contains 6 FPS.

The controlled probe removes playback cadence from the comparison by loading shared PNG frames from a file bundle.

## Actual results

The controlled experiment processed 29 shared source frames:

```text
0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360,
390, 420, 450, 480, 510, 540, 570, 600, 630, 660, 690, 720,
750, 780, 810, 840
```

The source timestamps were 0 ms through 28,000.26260257913 ms.

All 29 Python/browser records had matching source frame index, timestamp, 1280×720 dimensions, PNG SHA-256 hash, and `processing_status = processed`. Exact frame alignment: **TRUE**.

### Detection and assignment

- Hand counts matched for all 29 frames.
- Pose counts matched for all 29 frames.
- Handedness assignments matched for all 29 frames.
- Indicator vectors matched for all 29 frames.
- `m_norm` reference code was 0 for all 29 frames.

Distribution:

- 11 frames: zero hands.
- 10 frames: one hand.
- 8 frames: two hands.

Pose was detected in all 29 frames.

### Raw coordinate metrics

Left hand:

- MAE: `5.04077164098041e-05`
- RMSE: `0.00016943130464831655`
- Maximum: `0.0013548098504543304`
- x: MAE `1.0944446738885374e-05`, RMSE `2.2302558245623736e-05`, max `0.00019806623458862305`
- y: MAE `2.578919639392775e-05`, RMSE `5.470298447388974e-05`, max `0.00045436620712280273`
- z: MAE `0.00011448950609659918`, RMSE `0.00028745622339730603`, max `0.0013548098504543304`

Right hand:

- MAE: `1.0255043963608347e-05`
- RMSE: `2.4047340187734494e-05`
- Maximum: `0.00019869208335876465`
- x: MAE `4.508488235019502e-06`, RMSE `1.15759388160635e-05`, max `0.00012186169624328613`
- y: MAE `8.210835475770255e-06`, RMSE `2.2220137152756848e-05`, max `0.00019869208335876465`
- z: MAE `1.8045808180035282e-05`, RMSE `3.3272914746882634e-05`, max `0.00019758986309170723`

Pose:

- MAE: `0.01111416403737702`
- RMSE: `0.03531028825887517`
- Maximum: `0.7298421859741211`
- x: MAE `0.004037914924175637`, RMSE `0.016098930612814154`, max `0.26328587532043457`
- y: MAE `0.010148807488140517`, RMSE `0.05092801959163677`, max `0.7298421859741211`
- z: MAE `0.019155769699814904`, RMSE `0.02979279483989759`, max `0.1838722825050354`

### 229D feature metrics

- MAE: `0.017992533683771413`
- RMSE: `0.08387223068662307`
- Maximum absolute difference: `2.788853645324707`
- Coordinate-block MAE: `0.01831240094926068`
- Coordinate-block RMSE: `0.08461447728505453`
- Coordinate-block maximum: `2.788853645324707`

Largest per-feature maximum absolute differences:

```text
223, 217, 211, 220, 214, 208, 205, 189, 183, 177
```

The four indicator differences were all zero.

## Interpretation

Exact frame identity was established for the shared 29-frame schedule. The browser and Python runtimes produced matching detections and handedness assignments, nearly identical hand coordinates, and larger pose-coordinate differences. The 229D maximum difference was 2.78885.

No predeclared tolerance exists. Therefore the measured evidence is not sufficient for PASS, and the final status remains **INCONCLUSIVE**.

## Commands executed

```powershell
python experiments\mediapipe_229d_parity\controlled_alignment_runner.py --video experiments\mediapipe_229d_parity\test_data\mediapipe_parity_test.mp4 --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json --stride 30
python experiments\mediapipe_229d_parity\controlled_alignment_runner.py --bundle experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json --browser-json experiments\mediapipe_229d_parity\controlled_alignment_browser_records.json --output experiments\mediapipe_229d_parity\controlled_alignment_results.json
python -m pytest -q experiments\mediapipe_229d_parity\tests\test_controlled_alignment.py experiments\mediapipe_229d_parity\tests\test_parity.py
python -m json.tool experiments\mediapipe_229d_parity\controlled_alignment_frame_bundle.json
python -m json.tool experiments\mediapipe_229d_parity\controlled_alignment_browser_records.json
python -m json.tool experiments\mediapipe_229d_parity\controlled_alignment_results.json
git diff --check
```

## Scientific limitations

- Browser/Python runtime parity remains unknown.
- Browser/Python model asset hashes match but identical assets do not prove identical output.
- Browser PNG decoding and Python OpenCV PNG decoding are separate decoders.
- No numerical tolerance is predeclared.
- No model training or evaluation was performed.
