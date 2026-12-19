# Experiment 6N — Guarded PyAV Timing-Aware Preprocessing Prototype

## Result and scope

**The isolated synthetic prototype passed the exercised decoder, timestamp-validation, archive, and legacy-shape checks. It is not production-ready.** No original SignBridge video or tensor was read. The existing preprocessor, dataset loader, training scripts, 6B outputs, dependencies, and checkpoints were not changed.

The implementation is deliberately limited to an isolated PyAV decoder, a version-2 timing metadata/archive utility, and synthetic-only tests. It does not invoke MediaPipe or extract landmarks. To exercise archive compatibility, tests serialize explicitly synthetic placeholder arrays of shape `(T, 229)` and `(T, 4)`; those are not SignBridge features.

The [6M integration plan](./exp6m-timing-aware-preprocessing-integration-plan.md) requires the decoder clock to remain distinct from the existing generated MediaPipe processing clock. This prototype does not create that processing clock and never synthesizes source PTS. It provides a BGR frame callback for a future isolated consumer.

## Implementation

[`exp6n_timing_aware_preprocessing.py`](../scripts/exp6n_timing_aware_preprocessing.py) exposes:

- `decode_video`: opens the explicitly supplied video with PyAV, selects the first video stream, and captures each frame's PTS and time base from the same decoded frame. A callback can receive the converted BGR frame and zero-based decoder-output ordinal.
- `FrameTiming` and `validate_frame_timings`: preserve nullable source PTS, rational time bases, exact rational timestamps, missing/invalid status, duplicates, decreasing timestamps, and nonuniform intervals.
- `write_feature_archive` / `read_feature_archive`: write/read JSON metadata and optional sparse timing arrays alongside the existing `features`, optional `presence_mask`, and `metadata` keys. The reader uses `allow_pickle=False`, leaves absent timing arrays absent, and enforces 229D features.
- `run_synthetic_validation`: makes small FFV1/Matroska fixtures in a temporary directory outside the repository, records actual outcomes, then removes the media.

PTS arrays contain only values actually present; separate decoder-output-index arrays identify their frames. No placeholder PTS or FPS-derived timestamp is stored. The source-file frame index remains `null`/unavailable: the prototype records the distinct decoder-output ordinal and does not mislabel it as an original frame number.

The metadata records PyAV and bundled FFmpeg versions, stream rate candidates, source-frame-count API value and normalized status, decoded/processed counts, PTS/time-base validation, warnings/errors, and decode-completion status. The stream's `average_rate` is identified as a container/stream-reported rate, not camera-acquisition telemetry. PyAV's reported `stream.frames == 0` remains raw `0` with normalized count `null`/unknown.

### Decode-completion safeguard

Iterator exhaustion alone is **never** treated as verified completion. `complete_verified` requires an explicitly supplied trusted expected frame count and an exact decoded-count match. A known mismatch is `known_partial` or `count_mismatch` and is quarantined. Without trusted evidence, clean exhaustion is `completion_unverified` and `review_only`.

This is conservative by design: the trusted count in these tests comes from the independently known synthetic fixture definition. For ordinary source video, the caller must not assert a trusted count merely because PyAV exposes a stream count. The prototype cannot independently prove source completeness for general files.

## Runtime and isolation

- Windows 11, CPython 3.12.10.
- PyAV 19.1.0 in a disposable virtual environment under the system temporary directory; NumPy and pytest were added to that same temporary environment for archive/test execution.
- PyAV bundled FFmpeg versions: libavutil 61.19.100, libavcodec 63.24.100, libavformat 63.16.100, libavdevice 63.5.100, libavfilter 12.8.100, libswscale 10.5.100, and libswresample 7.6.100.
- No project dependency, lockfile, environment, or production source was changed.
- The Experiment 6F process was observed running at the initial process check. Its results were not inspected, and its process/files were not touched. Work remained limited to new 6N files and small synthetic fixtures.

The isolated environment can be reproduced without changing project dependencies:

```powershell
py -3.12 -m venv <TEMP>\signbridge-exp6n\venv
<TEMP>\signbridge-exp6n\venv\Scripts\python.exe -m pip install --only-binary=:all: av==19.1.0 numpy==1.26.4 pytest==9.2.0
<TEMP>\signbridge-exp6n\venv\Scripts\python.exe -m pytest -q tests\test_exp6n_timing_preprocessing.py
<TEMP>\signbridge-exp6n\venv\Scripts\python.exe scripts\exp6n_timing_aware_preprocessing.py --output-json reports\exp6n_timing_preprocessing_results.json --overwrite
```

## Validation outcomes

The authoritative per-case observations are in [`exp6n_timing_preprocessing_results.json`](../reports/exp6n_timing_preprocessing_results.json). **PASS** means the stated synthetic or unit-level check passed; **NOT TESTED** means the decoder-level case was not produced or a source index was unavailable. No NOT TESTED item is reported as a decoder success.

| Case | Status | Observed result |
|---|---|---|
| CFR PTS and frame alignment | **PASS** | 10/10 frames; PTS `0, 40, …, 360` at 1/1000 s; marker-to-output-index mapping exact; timestamps strictly increasing. |
| VFR intervals | **PASS** | 8/8 frames; exact assigned PTS retained; unequal intervals were preserved rather than reconstructed from the 25 FPS stream summary. |
| Irregular intervals | **PASS** | 6/6 frames; the 160 ms and 280 ms gaps remained visible in per-frame PTS. |
| Duplicate PTS | **PASS** | 5/5 frames; duplicate at output index 2 preserved and marked non-strictly-increasing/timing-ineligible. |
| Stream FPS provenance | **PASS** | PyAV `average_rate` was retained as the exact rational 25/1 with `pyav_stream_average_rate` provenance; it is not labeled camera-acquisition FPS. |
| Unknown source frame count | **PASS** | PyAV reported raw frame count `0`; normalized source count remained `null`/unknown. |
| Missing-PTS decoder fixture | **NOT TESTED** | The Matroska muxer rejected the `None` PTS fixture at frame 2 before decoder testing. |
| Missing-PTS adapter behavior | **PASS** | In-memory validation retained the missing index and timestamp as unknown; sparse arrays omit it rather than filling from FPS. |
| Decreasing-PTS decoder fixture | **NOT TESTED** | The muxer rejected the decreasing-PTS fixture at frame 2 before decoder testing. |
| Decreasing-PTS validation | **PASS** | In-memory validation identifies the decreasing output index and marks timestamps non-monotonic. |
| Invalid time base | **PASS** | In-memory invalid time-base record remains unconverted and is marked invalid. |
| Truncated video | **PASS** | A 10-frame CFR fixture truncated to 60% yielded 3 frames with iterator exhaustion and no exception; the trusted expected count forced `known_partial` and quarantine, never complete. |
| Invalid-container decode failure | **PASS** | Synthetic non-video bytes produced an explicit `open_failed` error and `reject` handling. |
| Trusted frame-count mismatch | **PASS** | 10 decoded against a deliberately trusted expected count of 11 was classified `known_partial`/quarantine. |
| Mid-stream decode exception | **NOT TESTED** | The invalid-container fixture fails at open; no reliable synthetic mid-stream exception was generated. |
| Camera-acquisition FPS | **NOT TESTED** | Synthetic container rate metadata does not establish camera acquisition cadence. |
| MediaPipe feature parity | **NOT TESTED** | No MediaPipe processing or landmark extraction was run. |
| New metadata serialization | **PASS** | Version-2 JSON, sparse PTS/index arrays, rational time bases, presence mask, and features round-tripped through `.npz`. |
| Legacy metadata compatibility | **PASS** | A synthetic legacy archive containing only features, presence mask, and unversioned JSON metadata loaded with timing absent. |
| 229D preservation | **PASS** | Both archive paths retained `(T, 229)` features and `(T, 4)` masks; no 458D representation was created. |
| Original source-file frame indices | **NOT TESTED** | PyAV did not provide a validated source-file frame number in the prior 6L run; this prototype records decoder-output ordinals only. |
| Mid-stream decode-error behavior | **NOT TESTED** | The tested invalid-container failure occurs at open; no reliable synthetic mid-stream decoder exception was produced. |
| MediaPipe feature parity | **NOT TESTED** | No MediaPipe processing or landmark extraction was run. |

Focused test command, run with the disposable environment:

```powershell
<temporary-venv>\Scripts\python.exe -m pytest -q tests\test_exp6n_timing_preprocessing.py
```

Result: **15 passed, 2 skipped**. The two skips are the missing-PTS and decreasing-PTS decoder-fixture tests, because the muxer rejected both fixtures before they could reach the decoder. Their validator behavior is separately tested and passed.

## Limits and readiness

- The PTS evidence covers only synthetic 64×48 FFV1/Matroska media with PyAV 19.1.0 on this Windows environment.
- Stream rate summaries are not used to reconstruct timestamps or VFR intervals. A reported 25 FPS is not evidence of acquisition FPS.
- A source frame index, missing-PTS decoder behavior, decreasing-PTS decoder behavior, and mid-stream decode errors remain unestablished.
- `complete_verified` depends on a trustworthy expected-count source. The prototype has not established such a source for real videos.
- No dataset paths, source videos, Signer 7, or test partitions were enumerated or accessed. No checkpoint, training, or inference was used.
- No Experiment 6F results were read; its running process was not interfered with.

**Decision:** Suitable as a bounded research prototype and as evidence that PyAV preserves PTS/time-base values for the tested synthetic cases. Not production integration and not evidence that real-source video completion, frame indices, or capture timing are reliable. Keep timing unknown or review-only unless the source provides tested completeness evidence.

## Related research

- [6I timing provenance audit](./exp6i-temporal-sampling-provenance-audit.md)
- [6J metadata schema design](./exp6j-preprocessing-timing-provenance-design.md)
- [6K decoder feasibility audit](./exp6k-decoder-timestamp-feasibility-audit.md)
- [6L PyAV timestamp POC](./exp6l-decoder-timestamp-proof-of-concept.md)
- [6M integration plan](./exp6m-timing-aware-preprocessing-integration-plan.md)
- [Existing preprocessing tests](../backend/tests/test_preprocessing.py)
- [6N focused tests](../tests/test_exp6n_timing_preprocessing.py)
