# Experiment 6J — Preprocessing Timing Provenance Improvement Design

## Status and scope

This is a design-only investigation. No preprocessing code, datasets, model checkpoints, or Experiment 6F files were changed. No training or inference was run, and no Signer 7 or test-partition data was accessed.

**Design decision:** Adopt an additive, versioned timing schema in new tensor archives and manifests. Keep the existing 229D feature representation and existing archives unchanged. Use source presentation timestamps only when a decoder exposes them reliably; never treat timestamps synthesized for MediaPipe as source timing.

The schema and backward-compatibility plan are ready for implementation. A timing-dependent experiment must remain gated until the selected decoder's timestamp behavior is validated on representative constant- and variable-frame-rate media. If reliable timestamps cannot be obtained, persist that they are unavailable and do not claim actual per-frame intervals.

## Current pipeline behavior (verified)

The active implementation is [`preprocess_isl_csltr.py`](../scripts/preprocess_isl_csltr.py):

- It reads `CAP_PROP_FPS` and `CAP_PROP_FRAME_COUNT` from OpenCV. `fps_declared` is currently `cap.get(CAP_PROP_FPS) or FPS_EXPECTED`, where `FPS_EXPECTED` is 25.0. This handles falsey values but does not validate all truthy values as finite and positive or record why a value was chosen.
- It synthesizes the timestamp passed to MediaPipe as `int(frame_idx * 1000 / fps_declared)`. This is a processing timestamp derived from a frame ordinal and the selected FPS, not a decoder-provided presentation timestamp.
- The decode loop appends one feature row per successful `cap.read()`, increments `frame_idx` only for successfully decoded frames, and stops when `read()` returns false. It does not distinguish end-of-stream from a decode error when the backend cannot do so.
- The source-declared frame count is read into `frames_declared` but is neither saved nor compared with decoded output. `frames_extracted` records the successful output count. The current preprocessing path does not temporally resample frames.
- Each compressed `.npz` contains `features`, `presence_mask`, and JSON-serialized `metadata`. Metadata contains `fps_declared` and `frames_extracted`, but no schema version, FPS provenance, source-declared count, source PTS/timestamps, or frame-index mapping.
- The main CSV manifest includes the extracted frame count but omits FPS. A separate manifest-row helper supplies 25.0 when `fps_declared` is absent, which can conceal missing information in that export.

The [`ISLLandmarkDataset`](../backend/app/ml/dataset.py) reads metadata and feature shape while indexing, then loads `features`, optional `presence_mask`, and metadata when retrieving a sample. It does not validate timing fields or load timestamp arrays. The [`SequenceBatchCollator`](../backend/app/ml/collate.py) pads features, keeps sequence lengths and padding masks, and passes metadata through as a list; it does not collate timestamps.

Existing [`test_preprocessing.py`](../backend/tests/test_preprocessing.py) coverage focuses on extraction, normalization, orientation, and related metadata. It does not currently specify the timing-provenance cases in this proposal. The prior [Experiment 6I audit](./exp6i-temporal-sampling-provenance-audit.md) reports that all permitted saved train/validation records had `fps_declared=25.0`, but their source-versus-fallback provenance and per-frame timestamps were not retained.

## Proposed metadata schema

Add `metadata_schema_version: 2` to newly generated archives. Keep current top-level fields, including `fps_declared` and `frames_extracted`, for existing consumers; document them as compatibility aliases for the selected processing FPS and processed frame count when those values are known. Do not silently substitute values when information is missing.

Add a nested `timing` object. The following is illustrative; unavailable values are `null`, never zero or an invented estimate:

```json
{
  "metadata_schema_version": 2,
  "fps_declared": 25.0,
  "frames_extracted": 120,
  "timing": {
    "source_fps": {
      "raw_value": 25.0,
      "value": 25.0,
      "units": "frames_per_second",
      "provenance": "video_metadata",
      "validity": "valid"
    },
    "dataset_declared_fps": null,
    "processing_fps": {
      "value": 25.0,
      "units": "frames_per_second",
      "provenance": "video_metadata",
      "fallback_reason": null
    },
    "source_frame_count": {
      "raw_value": 120,
      "value": 120,
      "validity": "valid"
    },
    "decoded_frame_count": 120,
    "processed_frame_count": 120,
    "decode_status": "end_of_stream",
    "timestamp_status": "unavailable",
    "timestamp_source": null,
    "timestamp_time_base": null,
    "frame_index_semantics": "decoder_output_ordinal",
    "temporal_operations": ["decode_all"]
  }
}
```

Schema field rules:

- `source_fps.raw_value` preserves the API-reported value when available. `value` is populated only when it is finite and positive; otherwise it is `null`, with `validity` set to `missing` or `invalid`. Never serialize NaN or infinity as JSON numbers.
- `dataset_declared_fps` is a distinct optional value. It must not be conflated with video metadata. A `provenance` enum for the selected processing rate is `video_metadata`, `dataset_declaration`, `fallback`, or `unknown`. If a fallback is selected, record its reason and configured value explicitly.
- A fallback may be used for compatibility where processing requires a nominal rate, but it must be observable and must not be described as source timing. Timing-sensitive consumers should be able to reject or exclude fallback-timed samples.
- `source_frame_count` separates the raw reported value from the validated count. Unknown or invalid counts use `null`; zero is not a missing-value sentinel. `decoded_frame_count` counts successful decoder outputs, while `processed_frame_count` counts feature rows written.
- `decode_status` records what the decoder can establish (for example `end_of_stream`, `error`, or `unknown`). Do not label every failed `read()` as a decode failure or successful EOF without backend evidence.
- `timestamp_status` distinguishes `complete`, `partial`, `unavailable`, and `invalid`. Store the timestamp source and time base/units. Never manufacture timestamps to fill gaps.
- `frame_index_semantics` specifies what indices mean. Prefer zero-based decoder-output ordinals, not an unverified claim that they are original camera frame numbers. Preserve the exact source-to-output mapping when frames are selected or dropped.
- `temporal_operations` records operations such as `decode_all`, `select_frames`, or `resample`. If an operation selects frames, serialize the selected source ordinals in an optional per-output-frame array.

### Per-frame timing storage

Store per-frame data as optional arrays alongside the existing arrays in `.npz`, rather than embedding long vectors in JSON:

- `source_pts`: optional integer presentation timestamps, retained in the decoder's native tick units.
- `source_time_base`: rational numerator/denominator in metadata, so PTS can be interpreted without lossy unit assumptions.
- `source_frame_indices`: optional integer source/decoder-output ordinals aligned one-to-one with processed feature rows.
- A validity array may accompany partial PTS. Invalid entries remain explicitly invalid; do not replace them with a nominal interval.

If only floating-point presentation times are exposed, store them as seconds with the decoder/API and precision recorded. Preserve both the source-time representation and the processed-row mapping when a trustworthy conversion is available. The existing synthetic MediaPipe timestamp can remain an internal API input if required, but if persisted it must be named and marked as generated nominal timing; it must never populate `source_pts` or `source_timestamps`.

The emitted manifest should include the schema version, FPS provenance and validity, declared/decoded/processed counts, timestamp availability/validation summary, and temporal operation summary. Keep per-frame arrays in each tensor archive. Remove implicit FPS defaults from manifest construction; missing fields should remain missing/unknown.

## Timestamp strategy and limitations

Prefer a decoder interface that exposes each decoded frame's presentation timestamp (PTS) and time base, for example a tested FFmpeg/PyAV-backed path. Pin and record the decoder/backend version and relevant stream selection. Validate the chosen path before implementation is accepted. OpenCV `CAP_PROP_POS_MSEC` is backend-dependent and must not be presumed to expose exact per-frame PTS without comparison against a timestamp-capable reference on representative inputs.

For constant-frame-rate video, PTS may show a regular cadence, but that establishes encoded presentation timing—not independent camera sensor timing. For variable-frame-rate video, use each frame's PTS; a single FPS scalar cannot reconstruct unequal intervals. If timestamps are absent, do not calculate them from `frame_index / fps` and label them actual.

Preserve raw timestamps even when validation fails. Check finiteness, ordering, duplicates, and alignment with decoded/processed frame counts. A duplicate or non-monotonic timestamp should mark the timing data invalid and raise a visible QC issue; do not sort, interpolate, or silently repair it. For partial timestamps, retain a validity mask and mark the sample partial. Decoder-reported frame skipping and failures should be recorded when available. If the backend cannot distinguish clean EOF from decode failure or cannot report skipped frames, record that uncertainty rather than inventing counts.

PTS describes a video's presentation timeline. It does not by itself prove original acquisition cadence or physical motion timing. Any future coordinate differences should be described in the time units actually supported by validated PTS and normalized image coordinates—not as physical landmark velocities.

## Backward-compatibility plan

1. Do not rewrite existing `.npz` files or manifests and do not change the existing 229D `features` or four-channel `presence_mask`.
2. Keep the archive's existing keys and JSON metadata encoding. New archives add `metadata_schema_version`, the `timing` object, and optional timing/index arrays.
3. Treat metadata with no schema-version field as legacy/unversioned. Legacy timing fields remain unknown; do not infer provenance or timestamps from `fps_declared`.
4. Update the loader additively: continue to read old archives; validate and expose new timing arrays only when present. Missing arrays in old archives remain absent/`None`, not zero-filled.
5. If downstream batching needs timing, extend the collator additively with optional timestamp/index fields, preserving sequence lengths and a separate validity mask. Existing model paths should continue to consume only their current features and masks unless a future experiment explicitly opts into timing.
6. Preserve `fps_declared` and `frames_extracted` as compatibility aliases in new archives when their corresponding values are known. Make new timing-aware code consume the explicit `timing` fields instead. Do not let manifest helpers recreate the old 25 FPS fallback.
7. Write new outputs to a new dataset version/directory. Do not overwrite or migrate Experiment 6B artifacts, checkpoints, or historical tensors. Record preprocessing code revision, decoder/backend version, and schema version in the run/dataset manifest.

## Proposed validation tests

Add focused unit tests around small synthetic video/decoder fixtures and metadata round trips; do not require corpus access for these cases.

- **Source versus fallback FPS:** valid source FPS is retained with `video_metadata` provenance; absent FPS uses a configured fallback only when allowed and records its reason; dataset-declared FPS remains distinguishable from both.
- **Missing and invalid FPS:** missing, zero, negative, NaN, and infinity are represented as missing/invalid with `value: null`; no non-finite JSON numbers are emitted. Verify explicit fallback behavior and a no-fallback failure/QC outcome.
- **Frame-count mismatches:** source-declared, successfully decoded, and processed counts are separately serialized. Test fewer/more decoded frames, unknown/invalid source counts, and zero-frame output without treating zero as missing.
- **Decode failures:** distinguish clean EOF, known decode error, and unknown termination where the adapter provides those signals. Verify the count includes successful frames only and a mismatch is surfaced.
- **Timestamp ordering:** test strictly increasing PTS, duplicates, decreasing/non-monotonic PTS, missing PTS, and partial PTS with aligned validity masks; invalid values are preserved but never accepted as valid timing.
- **Variable-frame-rate handling:** provide nonuniform PTS and verify intervals remain nonuniform; ensure no fixed-FPS reconstruction replaces them.
- **Frame selection/resampling:** verify output indices and PTS map to the exact selected decoder outputs, including dropped frames. Record repeated selections explicitly if a future operation permits them.
- **Serialization/loading:** round-trip schema version, scalar metadata, PTS/time base, indices, validity, and operation history through `.npz` and manifest serialization.
- **Legacy compatibility:** load archives with only `features`, `presence_mask`, and old metadata; preserve their original 229D features, identify timing as unknown, and verify no fabricated timestamp or new required key is introduced.
- **Loader/collator compatibility:** confirm old samples still batch identically; optional timing fields align with sequence lengths and padding masks without confusing landmark-presence indicators.

## Risks and limitations

- Decoder metadata quality varies by container, codec, and backend. PTS may be absent, malformed, or represent a presentation timeline rather than capture time.
- Adding a PTS-capable decoder may introduce a dependency, alter decode behavior, or change which frames are emitted. Keep backend selection explicit and test feature-frame parity before adopting it.
- `CAP_PROP_FRAME_COUNT` may be an estimate or unavailable; a mismatch is evidence to investigate, not proof by itself that frames were lost.
- Storing per-frame PTS and indices adds archive size and creates alignment invariants that the loader and collator must preserve.
- The current synthetic MediaPipe timestamp behavior may still be needed operationally. Keeping that separate from source timing is essential to avoid a false provenance claim.
- Existing archives cannot be retroactively assigned source timing from their scalar `fps_declared`; their provenance remains unknown.

## Recommended implementation sequence

1. Define and review the schema, null/invalid semantics, and manifest columns; add decoder-independent schema/serialization tests.
2. Prototype the timestamp-capable decode adapter on synthetic CFR, VFR, missing-PTS, duplicate-PTS, and decode-error fixtures. Compare against an independent media probe. Do not use restricted corpus partitions for this step.
3. Select and pin the decoder path only after the timestamp tests pass. Capture raw FPS/count properties and their validity separately from any processing fallback.
4. Add per-frame PTS/index collection aligned with successful decoded frames; serialize versioned metadata, optional arrays, and explicit temporal-operation records.
5. Update manifest generation and add backward-compatible optional loading/collation. Keep the existing 229D model input unchanged.
6. Run focused preprocessing/loader regression tests and a small permitted-data metadata-only validation. Write all new tensors to a new versioned output location; verify old archives remain byte-for-byte untouched.
7. Only then consider timing-dependent feature work. Gate any claim of actual frame intervals on complete, validated PTS; samples with unavailable/invalid timing must be excluded from that analysis or analyzed under a separately named nominal-time protocol.

## Data isolation and Experiment 6F

This design used source-code inspection and the existing Experiment 6I audit only. No Signer 7 or test partition data, videos, or tensors were opened or enumerated. No checkpoint was loaded, and no training or inference was run. Experiment 6F scripts, checkpoints, reports, outputs, and process were not modified or interfered with.

## Final recommendation

The **provenance schema and implementation plan are ready to implement** as an additive change. The pipeline should not claim reliable per-frame timing until a tested decoder path supplies aligned timestamps. If it cannot, record timestamps as unavailable and retain the current nominal processing behavior only as explicitly labeled fallback timing. Existing tensors and Experiment 6B results remain unchanged.
