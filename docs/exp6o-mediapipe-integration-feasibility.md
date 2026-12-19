# Experiment 6O — PyAV and MediaPipe Landmark Extraction Integration Feasibility

## Verdict

**A guarded, isolated integration prototype is technically feasible; production integration is not yet justified.** The current preprocessing flow can be adapted without changing the 229D feature layout, but PyAV-to-OpenCV pixel parity, MediaPipe landmark parity, runtime impact, and decode completeness on representative source formats have not been tested. This investigation was source-only: it did not decode video, invoke MediaPipe, load a model asset or checkpoint, or access dataset media.

The central design rule is to keep **source presentation timing** separate from the **MediaPipe processing clock**. The first compatibility prototype should retain the existing processing-clock policy and store PyAV PTS as separate source metadata. A future PTS-driven MediaPipe clock is a distinct behavior change.

## Current preprocessing flow

The existing path in [`preprocess_isl_csltr.py`](../scripts/preprocess_isl_csltr.py) performs these operations for each clip:

1. Opens the video with OpenCV `VideoCapture`; reads FPS, declared frame count, and dimensions. FPS is selected with `CAP_PROP_FPS or FPS_EXPECTED`, but the chosen value's provenance is not recorded. The declared frame count is read locally; the shown per-clip output does not preserve it or compare it with the number of decoded frames.
2. Applies an existing metadata- and dimension-gated orientation correction, when applicable, before landmark extraction. No explicit resize is performed in this routine.
3. Creates fresh Hand Landmarker and Pose Landmarker tasks per clip. Both use MediaPipe Tasks `VIDEO` mode and 0.50 detection/presence/tracking thresholds; the hand task allows two hands and pose segmentation masks are disabled.
4. Reads frames in decoder order. For each successful `VideoCapture.read()`, it generates `timestamp_ms = int(frame_idx * (1000.0 / fps_declared))`, converts BGR to RGB with OpenCV, wraps the RGB array as an `mp.Image` with `SRGB`, and sends the same timestamp and image to both tasks.
5. Associates hand detections with left/right slots using MediaPipe handedness labels and uses the first returned pose. Missing landmark groups are zero-filled. The normalization helper uses shoulders, then hips, then a bounded prior-frame anchor, then a frame-center fallback.
6. Assembles each frame as 63 left-hand + 63 right-hand + 99 pose + four indicators (`m_left`, `m_right`, `m_pose`, `m_norm`) = **229 values**. It appends a row for each successfully read frame even when detections are absent or a detector call raises. The companion `presence_mask` is `(T, 4)`.
7. Saves `features`, `presence_mask`, and JSON metadata to an `.npz`. Metadata preserves the selected `fps_declared` and actual `frames_extracted`, but not per-frame PTS, a time base, or a source-frame index.

The current `while` loop treats any failed `read()` as loop termination, so normal EOF and a read/decode failure are not distinguished. Detector exceptions are caught separately but discarded (`pose_res` or `hand_res` becomes `None`), making a detector error indistinguishable from a genuine no-detection event in the feature row. Errors in other processing steps do not have a per-frame recovery/status record, and normal resource cleanup is not protected by a `finally` block.

The existing preprocessing tests cover topology dimensions, normalization fallbacks, missing-hand zero fabrication, and orientation-related behavior. They do not test PyAV/MediaPipe alignment or compare decoder backends.

## Proposed PyAV-to-MediaPipe architecture

Keep the current production path unchanged. Implement any integration as a separately named, versioned research path:

1. Reuse the isolated PyAV adapter in [`exp6n_timing_aware_preprocessing.py`](../scripts/exp6n_timing_aware_preprocessing.py). It obtains frame timing from the same decoded `VideoFrame` that it converts to a BGR array. Its zero-based `decoder_output_index` is the yielded-frame ordinal, **not** a validated source-file frame number. The 6N report documents synthetic timestamp checks and also the limits on completion evidence.
2. Create one frame envelope per yielded frame before MediaPipe work. It should carry:
   - `decoder_output_index`;
   - `source_frame_index` only when genuinely exposed and validated, otherwise `null`;
   - raw nullable `pts`, rational `time_base`, and exact/converted timestamp when valid;
   - `mediapipe_timestamp_ms` (the separately named compatibility clock);
   - `feature_index`, equal to the decoder ordinal when the one-row-per-frame invariant holds;
   - image-conversion, pose, hand, and feature-assembly statuses.
3. Convert the PyAV frame to BGR once, then apply the same orientation rule and BGR-to-RGB conversion used by the current pipeline. Pass RGB `SRGB` images to both tasks, in decoder-output order, with fresh VIDEO-mode tasks per clip.
4. Keep raw source PTS and time bases as metadata. For the first parity prototype, calculate MediaPipe timestamps with the existing selected-FPS/index rule and record the selected rate and its provenance separately. Do not copy that generated clock into source timing fields or reconstruct PTS from FPS.
5. Persist `decoder_output_indices`, sparse PTS/time-base mappings, `processed_decoder_output_indices`, `mediapipe_timestamp_ms`, and per-frame status information in an additive, versioned archive. Require all array lengths and mappings to validate before marking the clip usable.
6. Preserve the existing metadata fields needed by the current dataset loader, including labels and QC/suitability fields. Keep timing access opt-in; do not make a new timing array part of the model input.

This follows the separate-clock, same-frame conversion, and index-mapping principles in the [6M integration plan](./exp6m-timing-aware-preprocessing-integration-plan.md). If adding integration fields changes the meaning or contract of the 6N schema, use a new schema version rather than silently redefining existing fields.

## Frame/timestamp alignment design

| Value | Meaning | Required behavior |
|---|---|---|
| `decoder_output_index` | Ordinal assigned to a frame yielded by PyAV | Always record; never label it as a source-file frame number |
| `source_frame_index` | Original stream/file frame index, if the decoder exposes one reliably | Optional; otherwise `null` |
| `source_pts` and `source_time_base` | Per-frame presentation timestamp in decoder-native units | Preserve from the same `VideoFrame`; preserve missing values as missing |
| `source_timestamp_seconds` | `PTS × time_base` when both are valid | Derive only from valid PTS and rational time base; otherwise `null` |
| `mediapipe_timestamp_ms` | Timestamp passed to MediaPipe VIDEO mode | Keep separate from source PTS; use the legacy clock for initial parity work |
| `feature_index` | Row position in the serialized `(T, 229)` array | Map explicitly to the decoded frame; no silent drops or compaction |

The 6N adapter's `processed_decoder_output_indices` already provides a mapping for successfully processed rows, and its archive writer checks that the mapping has one entry per feature row. The 6N decoder does not establish a source-file frame index. In the integrated design, the preferred invariant is one output row per yielded frame, including frames with validly absent landmarks. If a frame cannot produce a trustworthy feature row, retain its index and error status in a diagnostic/quarantine record; do not delete the row and shift subsequent timestamps. A clip with such a failure must not be eligible for default training or temporal analysis.

Missing PTS does not prevent the compatibility-clock MediaPipe call, but it makes that frame unavailable to timing-based analysis. Duplicate, decreasing, partial, or invalid-time-base PTS must remain unchanged and cause timing eligibility to fail; do not sort, repair, or fill them. PTS is presentation timing, not evidence of camera sensor acquisition time.

### MediaPipe clock considerations

The current `frame_idx / fps_declared`-derived timestamp is an application processing clock, not a source timestamp. Passing source PTS directly to `detect_for_video` could alter VIDEO-mode tracking behavior and may fail when timestamps are missing, duplicated, decreasing, or collapse to the same millisecond after conversion. No such PTS-driven MediaPipe behavior was run or validated here.

For a decoder-only parity comparison, both backends should receive the same compatibility timestamp sequence keyed by matched output ordinal. If source-PTS-driven tracking is later studied, it should be a separate arm with explicit monotonicity checks and its own results; it must not be conflated with pixel-decoder parity.

## Feature parity strategy

**Status: NOT TESTED.** No parity experiment was run. The following controlled test is recommended before any production proposal:

1. Use independent synthetic CFR, VFR, and irregular-interval videos with unique visible frame markers, generated and stored outside the repository. Do not use any SignBridge video.
2. Decode each fixture through OpenCV and PyAV. Compare decoded counts, order, dimensions, marker identity, and corresponding RGB arrays. Report exact-equality rate plus per-frame pixel-difference summaries (for example, maximum and mean absolute difference); do not assume two codec paths yield identical pixels.
3. For an explicitly authorized MediaPipe test, use identical pinned task assets and settings in fresh per-clip sessions. Match frames by verified synthetic marker/decoder ordinal, preserve orientation handling, and pass the same legacy processing-clock values to isolate decoder-image effects.
4. Compare per-frame pose landmarks; compare hands by handedness rather than result-list order; compare detection/presence indicators; then run the same normalization and topology assembly and compare finite 229D rows and their four indicators. Record all missing, failed, or unmatched frames rather than dropping them.
5. Only as a separate experiment, compare legacy-clock and validated-source-PTS-clock MediaPipe runs to measure any tracking/feature differences. Source timing remains metadata even if the PTS clock is rejected.
6. Measure decoder conversion, MediaPipe calls, normalization, and total wall time separately over repeated runs on the same hardware and software versions. Report warm-up and repeat policy. No performance number should be inferred from code inspection.

Expected sources of differences include FFmpeg/PyAV versus OpenCV decoder implementations, YUV-to-BGR conversion and color-range/chroma rounding, orientation metadata handling, frame drops/concealment/order, image dimensions, timestamp sequence, and MediaPipe tracker state. Even small image or timing differences can change detections near model thresholds. Therefore a PyAV output must not be described as feature-identical without the paired test.

## Failure-handling policy

| Condition | Recommended behavior |
|---|---|
| Video open failure, no stream, or no decoded frames | Reject; record the explicit error and do not write a success-shaped feature archive. |
| Iterator exhaustion with no trusted completion evidence | Mark `completion_unverified`; review-only and not eligible for default training or timing analysis. Clean exhaustion alone is not proof of completeness. |
| Trusted decoded/source count mismatch or mid-stream decoder error | Mark partial/incomplete, quarantine, and set training suitability false. Do not promote partial output to complete. |
| Genuine missing hand or pose result | Preserve the frame row and existing zero-filled group/presence indicator behavior. This is a detection result, not a decoder failure. |
| MediaPipe task exception | Record which task and frame failed. Do not silently convert the exception to an ordinary no-detection. The other task may still be recorded, but the clip is quarantined by default. |
| Image conversion, normalization, assembly, or non-finite-feature failure | Preserve the affected frame index and failure status; if a placeholder row is emitted, it must be all-zero with zero indicators and the clip must be excluded from default loading. Prefer failing/quarantining the clip over treating it as a valid missing-landmark observation. |
| Missing or invalid PTS/time base | Keep raw available values and explicit nulls; process using the separate compatibility clock if otherwise valid. Mark timing ineligible; never infer PTS from FPS. |
| Duplicate or decreasing PTS | Preserve raw values, mark timing invalid, and prohibit PTS-based rates. Do not reorder or repair. |
| Frame count / index / feature-row mapping mismatch | Reject or quarantine before serialization; validate all lengths and mappings. Do not silently compact arrays. |
| Invalid normalized coordinates or frame-to-row association | Fail closed; do not expose the clip to default training or temporal consumers. |

The current loader filters records with `qc_pass == false` when its default suitability filtering is enabled, but it does not read or validate the optional timing arrays. A research writer must set QC fields conservatively, and timing-aware consumers need a dedicated validator/opt-in reader rather than relying on legacy loader behavior.

## Performance considerations

The current code processes one frame at a time and calls both MediaPipe tasks sequentially. An isolated PyAV adapter can preserve that bounded-memory pattern. PyAV's BGR array conversion and the existing BGR-to-RGB conversion may add CPU work; OpenCV and FFmpeg may also use different conversion paths. MediaPipe inference likely remains the dominant work, but this was not benchmarked and is not asserted as a measured result.

**Status: NOT MEASURED.** PyAV is not in [`backend/requirements-ml.txt`](../backend/requirements-ml.txt); that file pins MediaPipe 0.10.21, OpenCV 4.11.0.86, and NumPy 1.26.4. The 6N PyAV dependency was isolated, not added to project dependencies. Windows wheel availability, pinned FFmpeg behavior, packaging size, and runtime overhead need a bounded prototype measurement before dependency adoption.

## Backward-compatibility assessment

- Preserve the exact existing `(T, 229)` feature topology, coordinate normalization, missingness indicators, and existing `.npz` keys (`features`, `presence_mask`, `metadata`).
- Store timing and per-frame processing status as additive optional arrays/metadata in a new versioned output path. Never rewrite existing tensors or backfill timestamps.
- The current [`ISLLandmarkDataset`](../backend/app/ml/dataset.py) reads features, optional presence masks, and JSON metadata; it ignores extra arrays. The [`SequenceBatchCollator`](../backend/app/ml/collate.py) continues to collate `(B, T, 229)` features, lengths, `(B, T, 4)` presence masks, padding masks, and metadata. It does not carry timing arrays into batches.
- The existing training loop consumes `features` and `lengths` and invokes the model with those values. An additive timing archive therefore need not change existing model dimensions or interfaces, provided invalid clips are excluded by QC and optional timing remains opt-in.
- Existing default dataset filtering depends on `qc_pass`, `suitability_for_training`, and verified signer metadata. A research archive must preserve these existing fields; the 6N synthetic archive helper alone does not demonstrate production-dataset loader compatibility.
- Do not introduce the 458D temporal-difference representation or change the current production preprocessing, loader, collator, model, or checkpoint interface in this feasibility task.

## Unresolved risks and unverified items

- OpenCV/PyAV frame-count, ordering, orientation, and RGB pixel parity on the same synthetic fixtures: **not tested in 6O**.
- MediaPipe landmarks, handedness, presence indicators, and normalized 229D parity: **not tested**; no MediaPipe inference was run.
- PyAV source-frame-index recovery: **unavailable/not established** in the 6N prototype; retain `null` unless independently demonstrated.
- Decode completeness for actual source containers/codecs: **not established**. 6N shows that a truncated synthetic file may yield partial frames without an exception; its `complete_verified` state requires trusted expected-count evidence.
- Missing-PTS and decreasing-PTS decoder behavior for the tested container: **not established** by 6N media fixtures; adapter-level validation exists, but muxer rejection prevented decoder-level cases.
- MediaPipe behavior with source PTS, especially missing/duplicate/non-monotonic values or millisecond rounding collisions: **not tested**.
- CPU throughput, memory use, Windows deployment packaging, and PyAV installation impact: **not benchmarked**.
- A new per-frame failure/status contract and a timing-aware loader/validator still need implementation and tests.

## Implementation readiness

**Ready for a bounded, isolated integration prototype only**, provided it uses synthetic fixtures, preserves the existing 229D vector and compatibility clock, records errors and mappings explicitly, and does not touch production datasets. The architectural boundary and validation plan are sufficiently specified to start that separate prototype.

**Not ready for production adoption.** Production consideration requires successful synthetic backend/feature parity tests, a fail-closed completeness policy, verified per-frame array mappings, Windows dependency validation, and measured performance. Any future real-media pilot requires separate authorization and must avoid held-out/test data. No production changes are part of Experiment 6O.

## Scope and verification

This report was prepared from source and existing research artifacts only. No original dataset video, tensor, held-out signer data, or test partition was enumerated or accessed. No checkpoint or MediaPipe task asset was loaded; no training, inference, or video decoding was run. No production source, dependency, dataset, checkpoint, or Experiment 6F file/process was accessed or changed. The 6F process state was not checked.

The machine-readable summary is [`exp6o_mediapipe_integration_feasibility.json`](../reports/exp6o_mediapipe_integration_feasibility.json).

## References

- [6I — Temporal sampling and FPS provenance audit](./exp6i-temporal-sampling-provenance-audit.md)
- [6J — Preprocessing timing provenance design](./exp6j-preprocessing-timing-provenance-design.md)
- [6K — Decoder timestamp feasibility audit](./exp6k-decoder-timestamp-feasibility-audit.md)
- [6L — Isolated PyAV timestamp proof of concept](./exp6l-decoder-timestamp-proof-of-concept.md)
- [6M — Timing-aware preprocessing integration plan](./exp6m-timing-aware-preprocessing-integration-plan.md)
- [6N — Guarded PyAV preprocessing prototype](./exp6n-timing-aware-preprocessing-prototype.md)
- [6N decoder source](../scripts/exp6n_timing_aware_preprocessing.py)
- [6N tests](../tests/test_exp6n_timing_preprocessing.py)
- [Existing preprocessing source](../scripts/preprocess_isl_csltr.py)
- [Existing preprocessing tests](../backend/tests/test_preprocessing.py)
- [Dataset loader](../backend/app/ml/dataset.py)
- [Sequence collator](../backend/app/ml/collate.py)
- [ML requirements](../backend/requirements-ml.txt)
