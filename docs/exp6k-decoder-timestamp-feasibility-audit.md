# Experiment 6K — Video Decoder Timestamp Feasibility Audit

## Verdict

**Conditionally available, but not established for the current preprocessing pipeline.**

OpenCV 4.11 documents `CAP_PROP_PTS`, but only for the FFmpeg backend. Its documented units use an FPS time base, not the stream's native rational time base. The current pipeline uses `VideoCapture(path)` with the default backend selection, never reads `CAP_PROP_PTS`, and synthesizes timestamps from frame ordinal and the selected FPS.

The repository pins OpenCV Python distributions at 4.11.0.86, but the active terminal Python has no importable `cv2`; PyAV and the `ffmpeg` executable are also unavailable there. Thus the OpenCV build, Python binding availability for this property, selected backend, and actual timestamp/frame alignment cannot be verified in this environment. No videos were opened or processed.

For exact PTS preservation, PyAV's documented `Frame.pts` plus `Frame.time_base` is a better API fit when those values exist. PyAV is not currently declared as a dependency or installed here. Even with PyAV, timestamps may be missing or malformed, and PTS is presentation timing—not proof of camera sensor acquisition time.

## Current decoder architecture (verified from source)

The active implementation is [`preprocess_isl_csltr.py`](../scripts/preprocess_isl_csltr.py):

1. It imports `cv2` and creates `cv2.VideoCapture(str(vpath))` without an explicit backend, so OpenCV's `CAP_ANY` selection is used.
2. It reads `CAP_PROP_FPS` and `CAP_PROP_FRAME_COUNT`; the FPS expression substitutes `FPS_EXPECTED = 25.0` for a falsey return. It does not record the selected backend, the raw property's validity, or whether the fallback was used.
3. For each successful `cap.read()`, it creates `timestamp_ms = int(frame_idx * 1000 / fps_declared)` for MediaPipe. The app-local `frame_idx` increments once for each successful read.
4. It does not read `CAP_PROP_POS_MSEC`, `CAP_PROP_POS_FRAMES`, or `CAP_PROP_PTS`. `frames_declared` is read but not persisted or reconciled with `frames_read`.
5. A false `cap.read()` ends the loop; this code does not determine whether that means clean end-of-stream or a decode failure.
6. It writes feature rows and metadata, not per-frame PTS, a time base, or source-frame indices.

The pinned dependency declarations are in [`requirements-ml.txt`](../backend/requirements-ml.txt). They list both `opencv-python==4.11.0.86` and `opencv-contrib-python==4.11.0.86`; neither PyAV nor an FFmpeg command-line dependency is listed. Existing [`test_preprocessing.py`](../backend/tests/test_preprocessing.py) tests preprocessing and imports `cv2`, but has no tests for PTS, timestamp time bases, backend selection, or FPS provenance.

This agrees with the prior [Experiment 6I provenance audit](./exp6i-temporal-sampling-provenance-audit.md) and [Experiment 6J schema design](./exp6j-preprocessing-timing-provenance-design.md): existing tensors preserve a nominal FPS field but not its source/fallback provenance or per-frame timestamps.

## Capability comparison

| Capability | Current OpenCV path | PyAV / FFmpeg API | Audit assessment |
|---|---|---|---|
| Per-frame PTS | OpenCV 4.11 documents `CAP_PROP_PTS`, read-only and FFmpeg-backend-only, for the most recently read frame. The project code does not call it. | PyAV documents `Frame.pts`; it is an integer presentation timestamp in `Frame.time_base` units. A frame's PTS can still be `None` for media that lacks it. | OpenCV is conditional on backend and binding; PyAV exposes a clearer per-frame value/time-base pair. Neither has been exercised here. |
| Timestamp time base | `CAP_PROP_PTS` documentation gives an FPS time base; no native stream time-base property is used by this code. | `Frame.time_base` is a `Fraction` in seconds per tick. | PyAV better matches the 6J integer-PTS-plus-rational-time-base schema. |
| Frame index | `CAP_PROP_POS_FRAMES` is documented as the zero-based frame index to be decoded/captured next; the application instead counts successful reads from zero. Neither proves original camera frame numbering after decoder drops/errors. | `Frame.index` is exposed, but the inspected API docs do not establish it as a stable original-file frame number. | Use an explicitly named decoder-output ordinal and preserve PTS for correspondence; validate semantics with fixtures. |
| Source duration and frame count | OpenCV exposes `CAP_PROP_FRAME_COUNT` and position properties. The current code reads the count but does not use or save it; a duration inferred from count/FPS is not a source timestamp. | PyAV documents `Stream.duration` in stream time-base units and `Stream.frames` (zero if unknown); the container also has duration metadata. These may be unavailable or metadata-derived. | Record a value only with its source and validity. Do not equate reported duration/count to decoded output count. |
| Frame-rate fields | `CAP_PROP_FPS` returns one backend-provided value. It does not expose separate average, base, and guessed rates in this code. | PyAV documents `average_rate`, `base_rate`, and `guessed_rate`; its docs warn that rates are not guaranteed accurate and recommend raw timestamps where possible. | Preserve distinct rate names and provenance; do not infer a VFR flag from a scalar. |
| Variable-frame-rate indication | No VFR indicator is queried by this pipeline. OpenCV's documented PTS property may show frame timing when the FFmpeg backend supports it, but that path is untested here. | No direct VFR boolean was found in the inspected stream API. Nonuniform valid PTS deltas can support a descriptive observation of nonuniform presentation intervals. | VFR should be assessed from validated per-frame timing, not guessed from nominal/average FPS. |
| Ordering and alignment | `read()` yields decoded images; PTS is not captured. OpenCV docs note nonzero `CAP_PROP_DTS_DELAY` can indicate B-frames and distinguish decode from presentation timing. | PyAV yields decoded frame objects that carry their own PTS/time base when present. | Frame/PTS correspondence is promising in PyAV; still test PTS ordering, duplicates, and image-to-PTS alignment. |
| Decode errors | `read()` returns success/failure, but the current loop treats all failures as loop termination. | PyAV exposes frame corruption status and FFmpeg-backed decode operations; exact error reporting depends on decode path and media. | A decode adapter must distinguish known errors from unknown termination where possible and report uncertainty otherwise. |
| Windows compatibility | The project pins OpenCV wheels, but the active build/backend is unavailable to inspect. OpenCV documents multiple backends; backend availability depends on the built binary. | Current PyAV project/PyPI metadata says binary wheels are provided for Windows with FFmpeg bundled, subject to supported Python versions. | PyAV is a plausible Windows option, not yet validated in this project's interpreter or deployment. Pin the version and test Windows CI before adopting. |
| CPU and dependency cost | No timing-specific cost is added by the current code; it already decodes through OpenCV. | PyAV adds a Python dependency and exposes more FFmpeg concepts; converting frames for existing OpenCV/MediaPipe consumers may add work. | No benchmark was run. Measure decode throughput and peak memory on synthetic fixtures before selecting a backend. |

### Documentation sources checked

- [OpenCV 4.11 Video I/O properties](https://docs.opencv.org/4.11.0/d4/d15/group__videoio__flags__base.html) lists `CAP_PROP_PTS` as FFmpeg-only, read-only, for the most recently read frame, and defines its units using an FPS time base. It also says property behavior depends on the device/backend and that `get()` returns zero for unsupported properties.
- [OpenCV 4.11 `VideoCapture` API](https://docs.opencv.org/4.11.0/d8/dfe/classcv_1_1VideoCapture.html) documents backend selection and `getBackendName()`. The current pipeline uses neither explicit backend selection nor backend reporting.
- [PyAV Frame API](https://pyav.org/docs/stable/api/frame.html) documents `Frame.pts`, `Frame.time`, `Frame.time_base`, and `Frame.is_corrupt`.
- [PyAV Stream API](https://pyav.org/docs/stable/api/stream.html) documents stream time base, start time, duration, frame count, and average/base/guessed frame rates. It cautions that frame-rate values may not be accurate and recommends raw timing.
- [PyAV project installation notes](https://github.com/PyAV-Org/PyAV#readme) state that its PyPI binary wheels include FFmpeg for Windows. The current PyPI release metadata has a Python-version requirement; select a compatible, pinned release rather than assuming it fits this project.

These references establish documented API surfaces, not runtime behavior for this repository's installed decoder. No third-party package was installed.

## Which fields can be populated?

### From the current code without changing its decoder behavior

- **Decoded-output count:** yes; count successful `cap.read()` calls. This is the app's output count, not the source-declared count.
- **Decoder-output ordinal:** yes; the current local counter can be persisted with carefully defined semantics. It is not guaranteed to be an original source-frame number.
- **Raw OpenCV FPS/count properties:** the code reads them, but it does not retain raw FPS separately, validate it, or persist the source frame count. These values should be recorded as API-reported values with backend and validity—not as verified acquisition facts.
- **Processing FPS/fallback provenance:** can be populated after adding explicit selection logic and recording the raw property, chosen value, and fallback reason.
- **Source PTS and native time base:** no. The current code does not read PTS or a stream time base.
- **Source/average/nominal FPS as distinct fields, VFR status, and exact source duration:** no. The current path obtains one FPS scalar and one frame-count property and does not expose a documented VFR classification.

### With OpenCV `CAP_PROP_PTS`

PTS is **conditionally available** only when the installed OpenCV binding exposes `CAP_PROP_PTS` and the selected capture backend is FFmpeg. The current `CAP_ANY` call does not guarantee that backend. OpenCV 4.11 documentation's FPS-time-base definition is not the same as preserving the source stream's rational time base, especially when evaluating nonuniform frame intervals. An explicit FFmpeg backend and successful timestamp/frame alignment tests would be prerequisites; a zero, repeated, or unsupported value must not be interpreted as a valid timestamp.

### With PyAV

PyAV's documented frame PTS and rational time base can be retained as exact integer ticks plus a rational scale when both are present. This is the strongest candidate for the 6J representation, but availability, monotonicity, alignment, frame corruption, and missing-PTS behavior still require fixture validation. Stream duration and frame-rate descriptors remain optional metadata, not guarantees about acquisition timing.

## Safe validation strategy

Use only generated synthetic files in an isolated temporary directory; do not use or enumerate any corpus paths. If synthetic fixtures cannot be generated without installing dependencies, defer execution until a separately approved test environment has the required tools. No fixtures were generated or decoded in this audit.

1. **Record environment:** Python version, OpenCV/PyAV version, OpenCV build information, selected backend name, FFmpeg version, OS, and decoder options. Fail the audit setup if the requested backend/property is unavailable rather than silently switching.
2. **CFR fixture:** encode frames with unique visible frame IDs and known PTS/time base. Compare each decoded image ID and reported timestamp against the fixture's known sequence.
3. **VFR fixture:** encode a sequence with deliberately unequal PTS intervals and retain a reference PTS listing from the encoder or an independent FFmpeg probe. Verify that the decoder preserves unequal deltas rather than mapping them to `index / FPS`.
4. **Missing/invalid timestamp cases:** use generated streams with absent PTS where supported, then fixtures with duplicate and decreasing PTS. Confirm missing remains absent, duplicate/non-monotonic timing is flagged, and no repair or nominal-FPS reconstruction occurs.
5. **Decode failure:** create a truncated/corrupted copy of a synthetic file. Confirm the number of successfully decoded frames, error/termination status, and whether the backend distinguishes error from EOF. Do not assume every backend does.
6. **Alignment and ordering:** compare pixel frame IDs, decoder-output ordinal, PTS, and native time base for every output frame. Include B-frame content to check presentation versus decode ordering and property timing relative to `read()`.
7. **Independent comparison:** where feasible, compare OpenCV output with PyAV/FFmpeg `ffprobe` metadata. Pin the tool versions and retain fixtures and expected metadata as test artifacts.
8. **Windows check:** run the same fixtures on the actual Windows deployment interpreter, confirm the required wheel/backend is present, and verify backend selection. A Linux-only pass does not establish Windows behavior.
9. **Cost check:** measure wall time and peak memory for both candidate decode paths over the same small synthetic fixture; no performance conclusion should be drawn from API documentation alone.

## Implications for Experiment 6J

1. **Can current pipeline populate timing schema?** It can add counts, raw property values, selected processing FPS, fallback reason, decoder-output ordinals, and backend/version fields. It cannot populate source PTS/time base from current behavior because it never reads per-frame timestamps.
2. **Which fields remain optional?** Source PTS, native time base, stream duration, frame count, rate descriptors, and any source-index mapping must remain optional when unavailable or invalid. Average/base/guessed FPS must remain distinct and optional if a decoder supplies them.
3. **Can exact PTS be preserved?** Potentially. PyAV exposes integer frame PTS and rational time base; OpenCV's 4.11 property exposes a timestamp in an FPS time base, not the native stream time base. Exact preservation has not been tested in this project.
4. **Do timestamps align to decoded frames?** PyAV's PTS is attached to each returned frame, which is an appropriate mapping design; actual media may still lack PTS. OpenCV documents its PTS property as applying to the most recently read frame, but alignment and ordering are not verified here.
5. **Is decoder replacement required?** Not necessarily if OpenCV 4.11's FFmpeg backend is explicitly selected, the Python property is present, and synthetic CFR/VFR tests establish adequate timestamp semantics. If native PTS/time-base fidelity or reliable VFR intervals are required and those tests fail, replace or augment the decode path with a pinned PyAV/FFmpeg adapter. Keep backend and decoder versions in the manifests.
6. **Is the 6J schema sufficient?** Yes, with one refinement: distinguish source/native PTS plus its time base from OpenCV's FPS-time-base PTS and from generated MediaPipe timestamps. Store their source/API and units separately. Preserve `null`/validity for unavailable data and never synthesize source timestamps from FPS.

## Recommendation

Proceed with decoder-independent 6J schema and serialization work, but do not claim reliable PTS or start timing-dependent feature calculations yet. First validate OpenCV 4.11 with an explicitly selected FFmpeg backend on isolated CFR/VFR/error fixtures in the target Windows environment. If its PTS values do not preserve and align the required frame times, use a pinned PyAV/FFmpeg adapter and repeat the tests.

Until that evidence exists, set source timestamps and native time base to unknown/unavailable. Keep any nominal FPS-derived MediaPipe timestamps clearly labeled as generated processing inputs, not source PTS or actual capture times.

## Scope and safeguards

This audit used source inspection, dependency declarations, installed Python API availability checks, and official API documentation only. The terminal environment had no importable `cv2` or `av` module and no `ffmpeg` executable; no package was installed. No synthetic or corpus video was decoded. No dataset was enumerated, opened, rewritten, or processed; no Signer 7 or test partition was accessed. No checkpoint was loaded, and no training or inference was run. Experiment 6F was not inspected, modified, or interfered with.
