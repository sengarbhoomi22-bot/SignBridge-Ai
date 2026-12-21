# MediaPipe Runtime and Configuration Parity Audit

## Verdict

**INCONCLUSIVE**

The Python and browser pipelines use the same pose model file and equivalent visible pose options, but they use different runtime APIs and input containers. Exact numerical runtime equivalence is not established.

## Runtime comparison

### Python

- Python: `3.12.10`
- Platform: Windows 11
- MediaPipe Python: `0.10.21`
- OpenCV: `4.11.0`
- NumPy: `1.26.4`
- API: `mediapipe.tasks.python.vision.PoseLandmarker`
- Input: `mp.Image(SRGB)` from a NumPy RGB array.

### Browser

- Package: `@mediapipe/tasks-vision@1.5.0`
- Browser runtime observed: Electron/Chromium
- User agent: `Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Code/1.151.1 Chrome/150.0.7871.250 Electron/43.8.13 Safari/537.36`
- Platform: `Win32`
- Hardware concurrency: `14`
- API: `FilesetResolver.forVisionTasks` + `PoseLandmarker.createFromOptions`
- Input: HTML `Image` loaded from a PNG data URL.
- Delegate observed: CPU/XNNPACK.

## Model comparison

Both pipelines use the same pose model file:

- Path: `data/raw/isl-csltr/models/pose_landmarker_lite.task`
- Browser path: `frontend/public/models/pose_landmarker_lite.task`
- SHA-256: `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`
- Size: `5,777,746` bytes
- Hash and size match.

The browser probe loads the model path and creates the model successfully. It does not pass `modelAssetSha256`, so browser-side hash verification is performed separately against the file.

## Configuration comparison

| Setting | Python | Browser | Classification |
|---|---|---|---|
| Running mode | `VIDEO` | `VIDEO` | Confirmed equivalent |
| Number of poses | `1` | `1` | Confirmed equivalent |
| Detection confidence | `0.5` | `0.5` | Confirmed equivalent |
| Presence confidence | `0.5` | `0.5` | Confirmed equivalent |
| Tracking confidence | `0.5` | `0.5` | Confirmed equivalent |
| Segmentation masks | `False` | `false` | Confirmed equivalent |
| Delegate | unset; exact default unknown | CPU/XNNPACK observed | Unknown equivalence |
| Model asset SHA option | verified separately | not passed | Confirmed different verification mechanism |

## Input comparison

Python controlled runner:

1. OpenCV decodes the source video.
2. `cv2.imencode(".png")` creates shared PNG bytes.
3. `cv2.imdecode(..., cv2.IMREAD_COLOR)` decodes PNG to BGR.
4. `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` creates RGB.
5. `mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)` is passed to MediaPipe.
6. Timestamp is `int(frame.timestamp_ms)`.

Browser controlled probe:

1. Reads the shared PNG base64.
2. Creates an HTML `Image` from a PNG data URL.
3. Passes the HTML `Image` directly to `detectForVideo`.
4. Timestamp is `Math.round(frame.timestamp_ms)`.

Confirmed:

- Exact shared PNG bytes and SHA-256.
- 1280×720 dimensions.
- No explicit rotation.
- No explicit mirroring.
- No explicit resize.

Unknown:

- Whether browser and OpenCV PNG decoders produce bit-identical pixels.
- Whether Python/browser internal resize/crop is identical.
- Whether browser HTML `Image` color conversion matches the explicit Python RGB conversion.

## Output comparison

Python:

- Field: `pose_landmarks`
- Type: normalized image landmark list
- 33 landmarks per pose.

Browser:

- Field: `landmarks`
- Type: normalized image landmark list
- 33 landmarks per pose.

Both controlled records expose visibility and presence.

No wrapper changes coordinates. The Python and browser probes copy x/y/z and visibility/presence values without transformations.

## Root-cause assessment

Most plausible causes:

1. Python MediaPipe `0.10.21` and browser Tasks `1.5.0` are different runtime implementations.
2. Browser and OpenCV PNG decode paths may produce different decoded pixels.
3. Browser timestamp rounding differs from Python integer truncation.
4. Python delegate/default behavior is not verified; browser observed CPU/XNNPACK.

Evidence-supported conclusions:

- Model asset hash and size are identical.
- Visible options are equivalent.
- Input PNG bytes are identical.
- Raw pose outputs differ.
- Neither runtime's internal graph implementation has been proven equivalent.

## Remaining uncertainties

- Exact browser/Python decoded pixel equality.
- Exact internal resize/crop behavior.
- Python default delegate.
- Browser/Python runtime graph and numerical equivalence.
- Semantic pose-index parity beyond the common MediaPipe convention.

## Files

- `runtime-configuration-parity.md`
- `runtime_configuration_parity.json`
- `runtime_configuration_audit.py`
- `tests/test_runtime_configuration_parity.py`
