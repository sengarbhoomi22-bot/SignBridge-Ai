# Experiment 6M — Timing-Aware Preprocessing Integration Plan

## Status and recommendation

This is an implementation plan only. **The architecture is ready for a guarded, versioned prototype; it is not ready for default production adoption.** The 6L synthetic tests support PyAV PTS/time-base capture and frame alignment for the tested FFV1/Matroska cases. They do not establish reliable handling of missing/decreasing PTS, all source containers, or complete decoding: a truncated fixture yielded only three frames without an exception.

The implementation must therefore preserve unknowns, separate PTS from MediaPipe's processing clock, and fail closed for incomplete or unverified decoding. Do not generate timing-derived features or label a clip complete until the acceptance gates below pass.

## Evidence and current pipeline

- The [6I audit](./exp6i-temporal-sampling-provenance-audit.md) found 317 permitted train and 66 validation metadata records with `fps_declared=25.0`, but no FPS-source/fallback field, per-frame PTS, or persisted original frame count. These are stored metadata observations, not proof of capture cadence.
- The [6J schema design](./exp6j-preprocessing-timing-provenance-design.md) proposes additive versioned metadata, optional per-frame arrays, and no dataset rewrites.
- The [6K feasibility audit](./exp6k-decoder-timestamp-feasibility-audit.md) found OpenCV PTS conditional on a selected FFmpeg backend. PyAV has a better per-frame PTS/time-base API, but the production source formats still require validation.
- The [6L POC](./exp6l-decoder-timestamp-proof-of-concept.md) decoded CFR, VFR, irregular-gap, and duplicate-PTS synthetic fixtures with exact PTS and marker alignment. The muxer rejected missing and decreasing PTS fixtures before decode. A truncated file returned three frames without a decode exception; its stream frame count and duration were unknown.
- The [6L structured results](../reports/exp6l_decoder_timestamp_results.json) report PyAV 19.1.0 and the exact synthetic parameters. In that run, PyAV's `frame.index` was unavailable, while the application-created output sequence index was available.

The current [`preprocess_isl_csltr.py`](../scripts/preprocess_isl_csltr.py) opens `cv2.VideoCapture` using the default backend, reads `CAP_PROP_FPS` with a falsey 25 FPS fallback, and generates MediaPipe timestamps from frame ordinal and that rate. It reads but does not persist or compare `CAP_PROP_FRAME_COUNT`. A feature row is appended for each successful read. Each `.npz` currently contains `features`, `presence_mask`, and JSON `metadata`, including `fps_declared` and `frames_extracted`; the CSV manifest omits FPS and a helper defaults missing FPS to 25.

The [`ISLLandmarkDataset`](../backend/app/ml/dataset.py) reads features and metadata and ignores optional timing arrays. The [`SequenceBatchCollator`](../backend/app/ml/collate.py) pads the existing 229D features, preserves lengths/masks, and passes metadata through; it does not collate timestamps. Existing [`test_preprocessing.py`](../backend/tests/test_preprocessing.py) has no timing-provenance tests.

The corrected [6B protocol](./exp6b-corrected-cross-signer-report.md) uses five outer folds over Signers 1–5, four inner signer splits per outer fold, encoders fitted on inner training signers, and the median of four independently selected epochs (half ties rounded up) for a fresh outer model. Outer signers do not affect selection. The new metadata must not change its existing 229D inputs or historical results.

## Proposed architecture

1. **Keep the existing path frozen.** Do not rewrite current tensor archives, manifests, checkpoints, or completed Experiment 6B results.
2. **Add a separately versioned decoder adapter.** Use a pinned PyAV version and explicitly select the intended video stream. Record PyAV and bundled FFmpeg library versions, stream index, codec, container, and available stream properties. If PyAV cannot open or decode a frame, surface the per-clip error; do not switch silently to OpenCV.
3. **Convert each decoded `VideoFrame` once.** Convert the same frame object to the existing BGR/RGB representation for the orientation and MediaPipe/landmark code. Capture that frame's PTS and time base in the same iteration, before any transformation, so image and timing records cannot drift through a separate read.
4. **Maintain separate clocks.** Store source PTS exactly as received. Keep the existing MediaPipe processing timestamp policy as an explicitly generated compatibility clock for the first 229D prototype; it is not source timing and must never populate the PTS fields. Any future change to MediaPipe's clock is a separate, versioned behavior change requiring feature-parity tests.
5. **Track counts and mappings independently.** Count yielded decoder frames, feature rows successfully processed, and any failures/drops separately. Give each yielded frame a zero-based `decoder_output_index`. Record `processed_decoder_output_indices` for feature rows. Do not claim this ordinal is an original file frame number.
6. **Write to a new dataset version and manifest.** Use a new output root such as `isl_csltr_tensors_v3_timing`; leave the existing v2 tensors and manifests byte-for-byte unchanged. No production model input dimension changes are part of this plan.
7. **Load timing only by opt-in.** Legacy loader behavior remains the default. A future timing-aware dataset option may read the new arrays and a future collator may pad them with an explicit validity mask. Existing checkpoints and training scripts continue to receive only 229D features, lengths, and current masks.

### Source FPS and processing FPS

Record each PyAV stream rate separately and under its actual API name: `average_rate`, `base_rate`, and `guessed_rate`, as rational numerator/denominator values when present. These are FFmpeg/PyAV stream-rate descriptors, not independent camera sensor measurements. Keep any external dataset declaration in a separate field. If no genuine source/container rate is exposed, record `null`/`unknown`; never infer one from frame count and duration.

The selected rate used by the legacy MediaPipe processing clock is a different field with a provenance such as `stream_average_rate`, `dataset_declaration`, `fallback`, or `unknown`, plus any fallback reason. Retain top-level `fps_declared` only as a compatibility alias for that processing rate in new metadata. Timing consumers must use the explicit source PTS fields, not that alias.

### Proposed schema version 2

Schema version 2 is the 6J proposal refined for sparse PTS and explicit decoder completion. It is not present in the existing dataset. Keep current archive keys and add timing arrays only in new versioned outputs.

Illustrative serialized metadata:

```json
{
  "metadata_schema_version": 2,
  "fps_declared": 25.0,
  "frames_extracted": 120,
  "timing": {
    "decoder": {
      "name": "PyAV",
      "version": "pinned-at-run-time",
      "ffmpeg_libraries": {},
      "video_stream_index": 0,
      "codec": "reported-or-null"
    },
    "reported_stream_rates": {
      "average_rate": {"numerator": 25, "denominator": 1},
      "base_rate": {"numerator": 25, "denominator": 1},
      "guessed_rate": {"numerator": 25, "denominator": 1},
      "dataset_declared_fps": null
    },
    "processing_rate": {
      "value": 25.0,
      "units": "frames_per_second",
      "provenance": "fallback",
      "fallback_reason": "No validated processing rate was available"
    },
    "source_frame_count": {
      "raw_value": 0,
      "value": null,
      "source": "av.VideoStream.frames",
      "status": "unknown"
    },
    "decoded_frame_count": 120,
    "processed_frame_count": 120,
    "decoder_output_index_semantics": "zero_based_yielded_frame_ordinal",
    "source_frame_index_status": "unavailable",
    "pts_status": "complete",
    "pts_time_base_status": "consistent",
    "source_pts_array": "source_pts",
    "source_pts_decoder_indices_array": "source_pts_decoder_indices",
    "source_pts_time_base_array": "source_pts_time_base",
    "processed_decoder_indices_array": "processed_decoder_output_indices",
    "decode_iterator_status": "exhausted",
    "decode_completion_status": "completion_unverified",
    "completion_evidence": [],
    "decode_warnings": [],
    "decode_errors": []
  }
}
```

In this example, `source_frame_count.raw_value=0` is the PyAV API's unknown sentinel; the normalized `value` remains `null`. The example's 25 FPS processing rate is a fallback and does not imply source FPS or provide timestamps.

Suggested optional `.npz` arrays:

- `decoder_output_indices`: one ordinal per decoded frame.
- `source_pts`: only PTS values actually present; no placeholder values for missing PTS.
- `source_pts_decoder_indices`: the decoder-output ordinal corresponding to each `source_pts` value. This sparse mapping preserves missing PTS without confusing zero PTS with missing.
- `source_pts_time_base`: exact per-PTS rational numerator/denominator pairs. A stream-level common time base may be summarized in metadata, but frame-level values are retained if they differ.
- `source_frame_indices` and `source_frame_indices_decoder_indices`: optional, only when a source-file index is genuinely exposed and validated. PyAV's 6L POC did not provide `frame.index`, so this field is `null`/unavailable by default; never substitute `decoder_output_indices`.
- `processed_decoder_output_indices`: one decoder-output ordinal per written feature row. Its length must equal `features.shape[0]`.

If no PTS is available, omit the PTS arrays and set `pts_status` to `unavailable`. If only some frames have PTS, persist only those values and mappings, set `pts_status` to `partial`, and list missing decoder-output indices in metadata. Do not interpolate, extrapolate, or reconstruct PTS from FPS. Invalid time bases are retained as raw metadata when possible but are not used for conversion.

## Timestamp and decode validation

For each frame with non-null integer PTS and valid positive rational time base, compute exact presentation time as:

`t_i = PTS_i × time_base_i`

Keep the rational representation for validation and calculations; convert to floating-point seconds only at an explicit downstream boundary. Check that the time base is present, finite/valid, and consistent or recorded per frame. Validate that each PTS maps to the image and decoder-output index yielded in the same iteration.

Track two independent statuses:

- **Extraction status:** whether frames were yielded and feature rows were produced, and whether their counts/mappings agree.
- **Decode-completion status:** whether the whole source is verified complete, known partial, or cannot be verified complete.

A normal iterator end is not sufficient proof of completeness. The 6L truncated fixture yielded three frames without an exception. Set `decode_completion_status=complete_verified` only when there is no decode error and a tested, trustworthy completion criterion is satisfied (for example, an independently validated expected source count matches the decoded count). If count/duration evidence is absent or not trusted, use `completion_unverified`; do not promote it to complete based only on iterator exhaustion.

### Status and handling policy

- **Reject/open failure:** no video stream, file-open failure, zero usable frames, or an unrecoverable decode/conversion error before a valid feature sequence exists. Record the exception and source identity in the manifest; do not write a success-shaped result.
- **Quarantine/known partial:** decode exception after frames, known source-count mismatch, feature/PTS/index length mismatch, or other verified incomplete decoding. Preserve partial artifacts only for audit in a quarantine location. Set training suitability false and exclude from default loaders.
- **Retain with warning, timing-ineligible:** complete decoding is verified, but PTS are missing, partial, duplicated, non-monotonic, or have invalid/inconsistent time bases. Preserve valid 229D features if existing QC passes, but mark timing unreliable and exclude the clip from any rate-feature experiment.
- **Completion unverified:** the iterator ends normally but no tested completeness evidence exists, as with the 6L truncation behavior. Retain only for review; do not include in default training or temporal analysis until completion is established.
- **Timing eligible:** only a verified-complete clip with one valid PTS/time-base mapping for every processed row, strictly increasing timestamps, and a verified one-to-one row mapping may be used for time-based features.

For source-frame-count comparisons, distinguish a reliable expected count from an API sentinel or estimate. PyAV can report `stream.frames == 0` when the count is unknown. An unknown count is `null`, not zero. A mismatch against an untrusted estimate is a warning requiring review, not automatic proof of dropped frames; a mismatch against a validated expected count is known partial.

Do not sort frames, repair timestamps, treat duplicate/decreasing PTS as valid, or silently switch decoder backends. Preserve warnings/errors and raw values. The POC's duplicate-PTS fixture demonstrates that duplicate values can be retained; its missing/decreasing fixtures were rejected by the muxer, so decoder behavior for those inputs remains an explicit test gate.

## Backward compatibility and Experiment 6B

- Existing v2 archives, manifests, 229D tensors, and checkpoints are read-only and remain unchanged.
- New archives retain `features`, `presence_mask`, `metadata`, top-level legacy aliases, and the exact 229D feature dimension. Missing schema version means legacy/unversioned; all timing is unknown.
- Write all PyAV outputs and manifests to a new versioned dataset root. Never backfill old tensors with guessed PTS/FPS or rerun preprocessing over existing paths.
- Keep timing loading opt-in. The default loader and collator path must continue to produce the same features, lengths, masks, and labels for legacy archives. New timing-aware loaders validate array/mapping lengths and expose explicit validity.
- The existing corrected 6B results continue to use their original tensors. If a future study uses the new dataset, it must independently follow corrected nested LOSO: Signers 1–5 only; four inner signer splits; encoder fitted on each inner training set; median of four selected epochs with half-up rounding; fresh final training on four development signers; outer evaluation only after training. No preprocessing metadata or outer-fold metric may influence model/epoch selection.

## Future temporal-rate feature rules

No temporal feature is implemented here. A later experiment may calculate a coordinate rate only when all of the following hold for adjacent processed rows:

1. Both rows map to adjacent decoder outputs, with no dropped/failed feature row or unaccounted frame-selection operation between them.
2. Both PTS values and their time bases are valid; `dt = t_i - t_(i-1)` is finite and strictly positive.
3. The relevant modality/presence indicator is valid in both frames. A missing observation invalidates the interval; never bridge over it or infer missingness from zero coordinates alone.
4. Both rows are within the true sequence length. Padded rows are excluded before rate calculation.
5. Decode completion and timestamp alignment are verified. Fallback FPS, partial/unavailable PTS, invalid time bases, or unverified completion produce no rate.

With the current modality-level presence indicators, validity is at the hand/pose/normalization modality level; this is not a guarantee of per-landmark visibility. Rates describe normalized-coordinate units per PTS second, not physical landmark velocity.

## Test plan

Use the isolated synthetic approach from [6L](./exp6l-decoder-timestamp-proof-of-concept.md): PyAV-created FFV1/Matroska fixtures with unique frame markers, known PTS schedules, exact time bases, and temporary files outside the repository. No original dataset video is needed.

- **CFR, VFR, irregular intervals:** decoded PTS/time bases match known inputs, marker-to-PTS mapping is exact, and unequal deltas are not normalized to FPS.
- **Duplicate timestamps:** raw values remain preserved, strict monotonicity fails, the clip is timing-ineligible, and no sort/repair occurs.
- **Missing PTS:** unit-test adapter handling with a frame object whose PTS is `None`; also seek a valid container fixture. If no container fixture can be generated, keep the decoder-level acceptance gate explicitly open.
- **Decreasing PTS and invalid/mixed time bases:** inject adapter fixtures and test a real container case if one can be safely encoded. Preserve values/status and reject temporal eligibility.
- **Truncation/incomplete decode:** include the 6L case where the iterator returns partial frames without exception; verify it is not marked complete merely because iteration ended.
- **Frame-count mismatch:** test known reliable and unknown/estimated source counts separately, including zero as unknown; assert correct partial versus unverified status.
- **Frame alignment and row accounting:** marker, PTS mapping, decoder output indices, processed row indices, and counts match exactly; injected conversion failures produce a visible count mismatch/quarantine status.
- **Serialization:** round-trip schema version, rational rates/time bases, decoder versions, errors/warnings, sparse PTS/index mappings, and null/unknown values through `.npz` and manifest.
- **Legacy metadata:** load an archive with only existing keys and unversioned metadata; timing remains unknown, features remain `(T, 229)`, and existing labels/masks/length behavior is unchanged.
- **Backward compatibility:** compare default loader/collator outputs for legacy archives before and after the future additive loader implementation. Add tests for opt-in timing arrays and padding validity masks without changing model dimensions.

The 6L POC already passed synthetic CFR, VFR, irregular-gap, and duplicate-PTS alignment checks. Its missing/decreasing fixtures did not reach the decoder, and its truncated fixture showed partial output without an exception; those are not considered passed tests.

## Risks and limitations

- PTS is encoded presentation timing, not independent camera acquisition telemetry.
- 6L validates one Windows/PyAV/FFV1/Matroska combination only. Source containers/codecs and actual deployment backends remain untested.
- PyAV's stream rates and frame duration did not represent VFR intervals in the POC; use per-frame PTS, not those summaries, for temporal differences.
- PyAV did not expose a frame index in the POC. Source-file frame indices may remain unavailable; decoder-output ordinal is not an equivalent substitute.
- Incomplete decode may be silent. A tested completeness criterion is a hard prerequisite for `complete_verified`.
- Per-frame arrays increase archive size and introduce alignment invariants across decoded, processed, and timing rows.
- PyAV requires a pinned compatible wheel and Windows CI validation; no dependency was added in this planning task.
- Switching decoder or MediaPipe clock can alter extracted features. Keep the existing path frozen until parity and QC are demonstrated on approved data.

## Implementation sequence and acceptance criteria

1. Freeze the schema, status vocabulary, and sparse-array mapping contract; implement serializer/validator unit tests without video data.
2. Prototype a PyAV decoder adapter in isolation. Pin PyAV/FFmpeg and verify the intended Windows interpreter and stream selection.
3. Extend the synthetic fixture suite from 6L, including missing/decreasing PTS paths and the truncated partial-decode case. Do not claim completion where the fixture cannot prove it.
4. Verify same-frame alignment and extracted-frame parity against the existing decoder using synthetic media. Keep the MediaPipe compatibility clock separate and unchanged for the first prototype.
5. Add new-version serialization and manifest fields; test every output count and sparse mapping. Never write into existing v2 directories.
6. Add opt-in loader/collator support and legacy regression tests. Confirm default model inputs remain 229D and existing checkpoints remain loadable without timing dependencies.
7. Only after tests and review, request approval for a limited permitted-data pilot. Restrict any future evaluation to approved training/validation data, never Signer 7 or a test partition. Any temporal-feature performance study must use corrected nested 6B LOSO.

Implementation acceptance requires: all supported synthetic timing cases pass; unsupported cases remain explicitly unknown; partial decode cannot be marked complete; no fabricated PTS/FPS/source indices are emitted; exact frame-to-row maps and counts reconcile; legacy loading is unchanged; new output paths are isolated; and no test/training/inference partition is accessed during this plan.

## Scope and safeguards

This plan used source code and existing research artifacts only. No original video or dataset directory was enumerated or opened, no tensor was rewritten, no checkpoint was loaded, and no training or inference was run. Experiment 6F files, outputs, and process were not accessed or interfered with. No production code or dependency file was modified.

## Final recommendation

Implement only as a new, opt-in, versioned PyAV prototype after the synthetic acceptance gates are met. Preserve source PTS exactly when available; otherwise keep timing unknown. Mark incomplete or unverified decoding visibly and exclude it from default temporal use. Production integration remains blocked until source-format validation and a trustworthy decode-completion criterion are demonstrated.
