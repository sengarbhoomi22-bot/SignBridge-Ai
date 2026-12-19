# Experiment 6I — Temporal Sampling and FPS Provenance Audit

## Research question and scope

Does the current ISL-CSLTR video-to-tensor pipeline preserve enough trustworthy timing information to express the proposed Experiment 6H coordinate differences using the actual interval between frames?

This was a read-only audit. Source code and existing reports were inspected; lightweight metadata-only checks were performed on the permitted `train` and `validation` tensor directories. No feature arrays, source videos, checkpoints, or model outputs were loaded. No training or inference was run.

## Executive conclusion

**The saved tensors have consistent nominal FPS metadata, but the pipeline does not preserve per-frame source timestamps or FPS-fallback provenance.** In the permitted tensor metadata audit, all 317 training entries and all 66 validation entries had a finite positive `fps_declared` of 25.0; none was missing or invalid. These are stored metadata facts, not proof that every tensor's source acquisition timing was independently verified.

An existing corpus inspection report says the MP4 stream cadence is 25.00 FPS based on MP4 `mvhd` timescale and `stts` sample deltas. That supports a 25 FPS container cadence for the source material covered by that report, but it does not establish camera sensor timing for every clip or recover a clip-specific source timestamp sequence. The preprocessing code also substitutes 25 FPS when OpenCV returns a falsey FPS and does not record whether substitution occurred.

**Experiment 6H is not ready to implement as currently specified if “actual frame interval” is required.** It may use `1/25` seconds as a *nominal* interval only if the experiment explicitly accepts that assumption and does not call the result physical velocity. To satisfy actual per-frame timing robustly, preprocessing must preserve timestamp/provenance information and validate it first. No such changes were made here.

## Three different timing concepts

| Concept | Meaning in this project | Audit finding |
|---|---|---|
| **Original video acquisition rate** | The rate at which the camera captured images. This is a property of the capture process; a video container can preserve a nominal stream cadence, but that is not independent sensor telemetry. | The existing [corpus inspection report](./isl-csltr-inspection-report.md#L27) describes source MP4s as exactly 25.00 FPS using `mvhd`/`stts` timing. The current audit did not reopen source videos or verify camera-level acquisition timing per clip. |
| **Processed tensor sampling rate** | The spacing in time between consecutive feature rows after video decoding and preprocessing. | The current preprocessor appends one row for every successfully decoded frame and does not temporally resample. Its effective rate is therefore assumed to follow the decoded source stream. Dropped/corrupt frames or variable frame rate could make actual intervals differ; per-frame source timestamps are not saved. |
| **Declared/substituted nominal rate** | The scalar used by code to assign nominal times to decoded frames and saved as `fps_declared`. | Read from `cv2.CAP_PROP_FPS`, or replaced by `FPS_EXPECTED = 25.0` when the returned value is falsey. The 383 permitted tensor metadata records all say 25.0, but the metadata does not say whether a value was read from the video or substituted. |

These rates can differ. The acquisition process may differ from the container's nominal time base; a decoder can return a different number of frames than the container's declared count; variable-frame-rate media can have nonuniform presentation intervals; and a fallback rate can assign timestamps that were not present in the source.

## FPS and frame-count flow

1. **Original labels and video discovery:** The preprocessing script loads a sentence-to-gloss CSV mapping; the mapping itself is not an FPS source. Video metadata such as FPS is obtained later by opening each video with OpenCV ([gloss mapping](../scripts/preprocess_isl_csltr.py#L86), [video discovery](../scripts/preprocess_isl_csltr.py#L102)).
2. **Container properties:** `preprocess_video` reads `CAP_PROP_FPS` and `CAP_PROP_FRAME_COUNT`. The FPS expression is `cap.get(cv2.CAP_PROP_FPS) or FPS_EXPECTED`; `frames_declared` is assigned from `CAP_PROP_FRAME_COUNT` ([property reads](../scripts/preprocess_isl_csltr.py#L416)).
3. **Fallback and validation:** `FPS_EXPECTED` is 25.0. The fallback handles falsey values such as zero, but there is no explicit finite-positive validation or source/provenance flag. A truthy invalid value is not replaced by this expression. The subsequent timestamp calculation can fail or provide unsuitable timestamps rather than producing a recorded FPS-validation error ([fallback constant](../scripts/preprocess_isl_csltr.py#L62), [FPS use](../scripts/preprocess_isl_csltr.py#L485)).
4. **Per-frame timestamps:** The code synthesizes `timestamp_ms = int(frame_idx * 1000 / fps_declared)` for MediaPipe. It does not retrieve or save the source video's per-frame presentation timestamps. These synthetic timestamps are based on the same FPS value whose provenance is in question.
5. **Frame sampling:** The decode loop appends each successfully decoded frame's feature vector and increments `frames_read`; there is no fixed-length temporal resampling in this preprocessing path ([append](../scripts/preprocess_isl_csltr.py#L552), [processed count](../scripts/preprocess_isl_csltr.py#L556)).
6. **Counts in saved artifacts:** `frames_declared` is read but not persisted or compared. `frames_extracted = frames_read` is included in each tensor's metadata, and the feature array is assembled from the appended frames. Thus the processed count is retained, but the source-declared count and any discrepancy are not ([saved metadata](../scripts/preprocess_isl_csltr.py#L671)).
7. **Tensor metadata:** Each `.npz` contains `features`, `presence_mask`, and serialized `metadata`, including `fps_declared` and `frames_extracted`. It contains no per-frame timestamp array, FPS source/fallback flag, or source-declared frame count. The current preprocessing-design example uses the older key `native_fps`; the active implementation writes `fps_declared`, so consumers must follow the actual tensor schema rather than assume the example key ([design example](./preprocessing-design.md#L374), [current serialized fields](../scripts/preprocess_isl_csltr.py#L671)).
8. **Manifest and loading:** The preprocessing CSV manifest row includes `frames_extracted` but omits `fps_declared`; a separate manifest-row helper defaults missing `fps_declared` to 25.0, which can conceal missing provenance in that export ([manifest row fields](../scripts/preprocess_isl_csltr.py#L775), [manifest fallback](../scripts/preprocess_isl_csltr.py#L1187)). The dataset loader reads the tensor metadata but does not validate FPS. The collator carries per-sample metadata as a list; the model training call uses features and lengths, not timing metadata ([dataset loader](../backend/app/ml/dataset.py#L67), [collator metadata](../backend/app/ml/collate.py#L50), [training inputs](../backend/app/ml/training/train.py#L231)).

### Historical extraction helper

The older `test_mediapipe_extraction.py` helper uses the same falsey fallback and synthetic timestamps. Unlike the current tensor preprocessor, its per-video metrics include both `total_frames_declared` and `frames_read`. It is a diagnostic helper, not evidence that these fields are persisted in the current training tensors ([helper FPS and frame-count reads](../scripts/test_mediapipe_extraction.py#L153), [helper metrics](../scripts/test_mediapipe_extraction.py#L276)).

## Metadata-only audit of permitted tensors

The audit opened only the `data/processed/isl_csltr_tensors_v2/train` and `validation` split directories. It read each `.npz`'s serialized `metadata` member and did not access the `features` or `presence_mask` members. No other split directory was enumerated or opened.

| Permitted split | Metadata records checked | `fps_declared` values | Missing/invalid FPS fields | FPS source/fallback provenance | Per-frame timestamps | Original declared frame count |
|---|---:|---|---:|---|---|---|
| Train (Signers 1–5) | 317 | 25.0 only | 0 | Not recorded | Not recorded | Not recorded |
| Validation (Signer 6) | 66 | 25.0 only | 0 | Not recorded | Not recorded | Not recorded |

The saved Experiment 6C.1 aggregate independently reports a unique `fps_declared` value of 25.0 for the 298 usable training clips and 61 usable validation clips ([6C.1 training aggregate](../reports/exp6c1_landmark_representation_investigation.json#L105), [6C.1 validation aggregate](../reports/exp6c1_landmark_representation_investigation.json#L197)). The metadata-only scan covered the saved records in those two permitted directories, including records that may not pass the report's QC/suitability filters. All scanned records had signer metadata consistent with the permitted split.

**Interpretation:** No missing, non-finite, non-positive, or differing `fps_declared` values were found in the saved permitted tensor metadata. This does **not** show that fallback was never used: fallback provenance is absent, and a substituted 25.0 is indistinguishable from a video-reported 25.0. Nor does a constant metadata value prove every decoded frame was actually spaced by 40 ms.

## Resampling behavior

- The tensor-generation loop processes decoded frames in order; it does not resample every clip to a fixed length.
- The collator pads variable-length clips to the batch maximum and supplies each original sequence length. Padding is not temporal resampling.
- Optional temporal speed-scaling augmentation selects whole frames using nearest-neighbour indices, potentially dropping or repeating source frames. It is disabled in the corrected 6B configuration. A 6H implementation must keep it disabled unless it also defines and audits how timestamps change under augmentation ([augmentation resampler](../backend/app/ml/augmentation/temporal.py#L96), [6B flags](../scripts/exp6b_loso_evaluation.py#L372)).
- The older preprocessing design contains a proposal to resample or pad to 60 frames; that proposal is not the behavior of the current tensor-generation loop ([design proposal](./isl-csltr-inspection-report.md#L219)).

## Implications for Experiment 6H

For a clip whose frames are uniformly sampled at a verified constant rate \(F\), a numerical feature

\[
\Delta x_t^{nominal} = \frac{x_t-x_{t-1}}{1/F}
\]

can be described as **normalized-coordinate units per nominal second**. It cannot be described as physical landmark velocity: coordinates are normalized image-landmark values, their normalization anchor/scale can change over time, and camera geometry is not calibrated.

The current tensor metadata can reconstruct a *nominal* interval \(\Delta t=1/25=0.04\) seconds for all scanned permitted records, conditional on uniform source cadence and no omitted decoded frames. It cannot reconstruct arbitrary actual intervals \(t_i-t_{i-1}\), prove whether the FPS value was substituted, or measure source-to-tensor frame-count discrepancies. Therefore:

> **6H cannot satisfy its literal “actual frame interval” requirement without a preprocessing/metadata change or an explicitly approved relaxation to nominal 25 FPS.**

If the research question accepts nominal coordinate units per second, the existing consistent 25.0 metadata and source-stream audit provide a reasonable fixed-cadence assumption for a carefully labeled exploratory comparison. That would be a protocol change, not evidence of per-frame timestamps. Experiment 6F was still running when checked for this audit; no result was inspected or assumed. Experiment 6H must wait for Experiment 6F to finish and freeze one pooling method.

## Required changes before implementing 6H as specified

1. Preserve each decoded frame's source presentation timestamp (or a validated per-frame interval) alongside the feature tensor. Do not reconstruct “actual” timestamps solely from `frame_idx` and a possibly substituted FPS.
2. Store separate fields for the video-reported FPS, the rate selected for processing, and whether/how a fallback was applied. Keep units and provenance explicit.
3. Persist the source-declared frame count, successfully decoded frame count, and any known dropped/failed-frame count; compare counts and surface discrepancies.
4. Validate FPS as finite and positive and timestamps as finite and strictly increasing. Fail visibly on invalid timing rather than silently using 25 FPS.
5. Include timing provenance in the emitted manifest; remove the manifest helper's implicit 25 FPS default for missing metadata.
6. Reconcile the documented `native_fps` schema with the implementation's `fps_declared` field.
7. Add focused preprocessing/metadata tests for absent, zero, negative, non-finite, and inconsistent FPS; missing/non-monotonic timestamps; and declared-versus-decoded frame-count discrepancies.
8. Keep temporal augmentation disabled for the first 6H comparison. If later enabled, preserve or transform timestamps consistently with repeated/dropped frames.

These are recommendations only. This experiment did not modify preprocessing or production code.

## Limitations and data isolation

- The original 25 FPS conclusion is taken from an existing repository inspection report, not a new inspection of source video files in this task.
- `fps_declared` is a container/API value or a fallback, not a sensor-level recording log.
- The metadata scan establishes values in the saved training/validation tensors, not the provenance of each value or the timing of any unprocessed source video.
- No Signer 7 or test partition was enumerated, opened, loaded, or evaluated. The scan was confined to the permitted train and validation directories; the observed validation metadata matched Signer 6.
- No model checkpoint was loaded, and no training or inference was run.
- Experiment 6F was not modified or interrupted; its process and outputs were left untouched.
