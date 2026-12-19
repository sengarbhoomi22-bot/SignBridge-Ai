# Experiment 6P — PyAV + MediaPipe Feature Parity Protocol and Test Design

## Readiness verdict

# READY FOR ISOLATED PROTOTYPE

This verdict authorizes only a future, isolated, synthetic-media prototype under the prerequisites below. It does **not** mean that the proposed decoder path has passed feature-parity tests or is ready for production. The 6N work demonstrated selected PyAV timestamp behaviors on synthetic fixtures, and 6O found the integration architecture feasible; neither ran MediaPipe parity or measured end-to-end performance.

## Objective and scope

Design a reproducible paired experiment comparing:

- **Arm A — control:** existing OpenCV frame decoding followed by the existing MediaPipe extraction and 229D feature assembly.
- **Arm B — candidate:** PyAV frame decoding followed by the same MediaPipe extraction and 229D feature assembly.

Use the same independently generated synthetic source videos for both arms. Preserve the existing feature ordering, coordinate transforms, missingness semantics, and `(T, 229)` representation. Do not implement the integration or generate media in this protocol-design task.

This document defines proposed tests and acceptance thresholds. All values marked **proposed** are pre-registered experimental gates, not achieved measurements. No video, tensor, model asset, or checkpoint was loaded; no decoding, preprocessing, training, or inference was run.

## Background and current architecture

The existing [`preprocess_isl_csltr.py`](../scripts/preprocess_isl_csltr.py) uses OpenCV `VideoCapture`, reads FPS and frame count, applies the existing gated orientation correction, converts BGR to RGB, and creates a MediaPipe `SRGB` image. It creates fresh Hand Landmarker and Pose Landmarker tasks per clip in `VIDEO` mode. Both receive the same image and an application timestamp derived from frame ordinal and selected FPS. Hand and pose calls use the existing 0.50 detection/presence/tracking thresholds; the hand task allows two hands and pose segmentation masks are disabled.

The current path zero-fills missing landmark groups and appends a feature row for each successfully read frame. Detector exceptions are currently treated like absent results without preserving the exception. The `6O` report recommends that a future research adapter record failures explicitly, preserve frame mappings, and keep source PTS separate from the compatibility clock.

The isolated [6N decoder](../scripts/exp6n_timing_aware_preprocessing.py) captures PTS and time base from the same PyAV frame that is converted to BGR. Its `decoder_output_index` is the yielded-frame ordinal, not a validated source-file frame number. The [6N report](./exp6n-timing-aware-preprocessing-prototype.md) records synthetic CFR, VFR, irregular, duplicate-PTS, and truncation results; missing-PTS and decreasing-PTS decoder fixtures were not established. The [6O report](./exp6o-mediapipe-integration-feasibility.md) records MediaPipe parity and performance as untested.

### Frozen 229D feature contract

The paired test must use the current code's assembly order:

| Feature indices | Block | Width | Existing semantics |
|---|---|---:|---|
| `0:63` | Left hand | 63 | 21 ordered `(x, y, z)` landmarks |
| `63:126` | Right hand | 63 | 21 ordered `(x, y, z)` landmarks |
| `126:225` | Pose | 99 | 33 ordered `(x, y, z)` landmarks |
| `225:229` | Indicators | 4 | `[m_left, m_right, m_pose, m_norm]` |

This order follows `assemble_topology_vector` in the preprocessor, even though the prose list in the [ML README](../backend/app/ml/README.md) begins with pose. The comparator must assert the code-level index contract, not infer feature order from prose.

The separate `presence_mask` is `(T, 4)` and duplicates the indicator block. A missing hand or pose is represented by its zero-filled coordinate block and a zero indicator. Conversely, an observed landmark coordinate can legitimately equal zero; **never infer missingness from coordinate values**. `m_norm` records the normalization-validity result, not a fourth detected landmark group. The existing normalization uses shoulder, hip, bounded temporal-anchor, then frame-center fallbacks; the exact shared code/configuration must be held fixed in both arms.

## Comparison methodology

### Paired arms and controls

1. Generate each fixture once and give the exact same video file bytes to both decoders. Store source media and generated manifests outside the repository. Do not use any SignBridge video or tensor.
2. Record the generation command, codec/container, dimensions, pixel format, nominal rate, intended frame markers, requested PTS/time base, and trusted synthetic frame count. Separately record the actual timeline retained by the muxed file; do not assume the encoder preserved requested timestamps.
3. Use a lossless or otherwise controlled codec for decoder pixel checks. Place a unique machine-readable frame marker in a border region outside the simulated signing area. Check marker survival and correspondence before comparing landmarks.
4. Pin and record OpenCV, PyAV, FFmpeg, MediaPipe, Python, model-asset hashes, and all task options. Both arms must use the same MediaPipe assets, options, delegate, thread policy, orientation rule, task call order, and image dimensions. Create fresh VIDEO-mode Hand and Pose tasks per clip per arm. Record initialization time separately.
5. Convert both paths to the same BGR→RGB→`SRGB` contract. Do not add a resize or silently normalize one arm differently. Record any backend-specific pixel format or color conversion.
6. Pass the **same legacy compatibility timestamp sequence** to MediaPipe in both arms, keyed by matched decoded-frame ordinal. Preserve PyAV source PTS/time bases as separate metadata. This isolates decoder/image changes from timestamp-driven tracker changes. A source-PTS-driven MediaPipe clock is a separate optional study, not part of this acceptance run.
7. Process each decoded frame in presentation/decode output order. For each frame, retain the decoder ordinal, optional source frame index, PTS/time base, MediaPipe timestamp, feature row index, and per-stage status. Do not drop missing detections or compact failed rows.
8. Compare decoder parity first, then landmark-feature parity. Do not describe a feature match as proof of PTS correctness, or PTS preservation as proof of feature parity.

### Decoder parity

For matched synthetic frame markers, compare decoded frame count, marker order, dimensions, channel semantics, and RGB image differences. Require a one-to-one marker-to-output-frame map for complete fixtures. Record unmatched, duplicate, or dropped markers explicitly.

PyAV PTS and rational time bases can be compared exactly with the fixture's **validated muxed timeline**. Calculate time as the exact rational `PTS × time_base`; use floating-point seconds only for presentation and check it against the rational result. The current OpenCV path does not preserve per-frame source PTS. Therefore:

- Do not report OpenCV's `frame_idx / fps` timestamp as source PTS.
- Compare the generated compatibility timestamps across the two MediaPipe arms exactly.
- Report source PTS validation as PyAV-versus-fixture evidence, not OpenCV-versus-PyAV timestamp parity.
- Preserve duplicate/missing/invalid PTS as found and mark source timing ineligible when validation fails.

### MediaPipe and feature parity

Use `VIDEO` mode for the primary comparison because that matches the current pipeline's tracking behavior. Do not substitute static-image results for VIDEO results. A separate static-image diagnostic may help isolate per-frame image effects, but it is not an acceptance arm.

Compare frame-by-frame results in this order:

1. Verify the input frame marker, decoded ordinal, dimensions, RGB channel order, and identical MediaPipe timestamp.
2. Compare pose detections and hand detections; match hands by handedness label rather than result-list order.
3. Compare `m_left`, `m_right`, `m_pose`, and `m_norm` exactly. Report each indicator mismatch and full indicator-vector mismatch separately.
4. For each landmark block, compare coordinates only on frames where that modality's indicator is present in **both** arms. Do not turn a missing block into coordinate agreement merely because both arrays contain zeros; report presence disagreements separately.
5. Compare complete 229D vectors and `(T, 4)` masks for shape, order, finite values, exact indicator equality, and coordinate error metrics. Record all dropped, failed, or unmatched frames.

The synthetic no-hand, one-hand, both-hand, and missing-pose fixtures must be qualified against a predeclared expected detection pattern using the pinned baseline configuration. Do not select or discard fixtures based on whether PyAV happens to produce a favorable result. If the expected pattern cannot be reliably produced, report that case as **NOT TESTED**, not as a parity pass.

## Test matrix

Every case below is **NOT RUN** in Experiment 6P. “Mandatory” means it is a gate for the future prototype; “optional” means a decoder-level or spontaneous failure variant may remain untested if its generator cannot be validated, with that limitation explicit.

| # | Case and input | Expected behavior | Metrics and pass/fail condition | Synthetic / priority |
|---:|---|---|---|---|
| 1 | Normal CFR video with unique frame markers | Both arms decode the trusted count in identical marker order and dimensions; the same compatibility timestamps reach MediaPipe. | Exact count/order/dimensions/marker map; feature criteria below. Any missing or extra frame fails. | Synthetic video; mandatory |
| 2 | VFR video with known, unequal presentation intervals | Preserve the PyAV PTS/time-base schedule; process matched frames in order; do not derive PTS from FPS. | Exact marker-to-PyAV-PTS map; rational timestamp checks; exact compatibility-clock equality between arms. | Synthetic video; mandatory |
| 3 | Irregular frame intervals | Retain each actual interval, including long/short gaps; no resampling or timestamp reconstruction. | Exact source PTS mapping and order; report interval sequence. Any inferred/repaired timestamp fails. | Synthetic video; mandatory |
| 4 | Duplicate PTS | Preserve the duplicate at its original frame; mark source timing invalid for temporal-rate use. | Duplicate indices and values exact; no sorting/repair; frame-feature mapping remains intact. | Synthetic video if muxer permits; mandatory adapter test |
| 5 | Missing PTS | Keep PTS/time as null for that frame; continue only on the separate compatibility clock; mark timing ineligible. | Missing index recorded; zero synthesized timestamps; no row shift. | Adapter injection mandatory; media fixture optional |
| 6 | Truncated video with independently known synthetic frame count | Do not call partial output complete, even if iteration ends without an exception. Quarantine the result. | Decoded count versus trusted count, error/warning, completion status, partial marker map. Any “complete” status on mismatch fails. | Synthetic truncation; mandatory |
| 7 | Invalid container bytes | Reject at open with explicit error; do not write a valid-sample archive. | Open status, error type, no success-shaped output. | Synthetic invalid bytes; mandatory |
| 8 | Synthetic scene with no detectable hands | Keep both hand blocks zero and both hand indicators zero; do not fabricate landmarks. | Expected hand indicators and zero-filled blocks; pose/m_norm checked separately. | Synthetic rendered scene; mandatory after fixture qualification |
| 9 | Synthetic scene with one detectable hand | Assign the detected hand to the correct handedness slot; other hand remains absent/zero. | Exact side indicators and side-specific block; no left/right swap. | Synthetic rendered scene; mandatory after fixture qualification |
| 10 | Synthetic scene with both detectable hands | Preserve left/right slot assignment and both presence indicators. | Exact hand indicators; per-side coordinates and handedness association. | Synthetic rendered scene; mandatory after fixture qualification |
| 11 | Synthetic scene or injected result with missing pose | Pose block zero and `m_pose=0`; normalization fallback remains marked invalid (`m_norm=0`) unless the unchanged implementation says otherwise for the supplied case. | Exact pose and normalization indicators, frame mapping, coordinate finiteness. | Synthetic scene or adapter injection; mandatory |
| 12 | Injected MediaPipe task exception on a known frame | Record task, frame index, and exception status; do not disguise it as normal no-detection. Quarantine the clip by default. | Error record, row/ordinal mapping, no silent row compaction, QC outcome. | Fault injection mandatory; spontaneous model failure optional |
| 13 | Deliberate trusted frame-count mismatch | Mark known partial/count mismatch and quarantine; never promote on normal iterator exhaustion. | Expected/decoded counts, completion status, quarantine flag. | Synthetic fixture plus altered trusted count; mandatory |
| 14 | Invalid image dimensions/channels at adapter boundary | Reject before MediaPipe; explicit frame error and no valid sample output. | Width/height/channel/type validation, error status, no shifted rows. | Synthetic adapter injection; mandatory |
| 15 | Color-channel conversion mismatch using primary-color chart | Both arms deliver RGB `SRGB` with the expected channel identity; detect BGR/RGB reversal. | Exact primary-channel identity; record per-channel pixel differences. For controlled lossless chart pixels, proposed maximum difference is 1 intensity level. | Synthetic color chart; mandatory |
| 16 | Injected mid-stream decoder exception after valid frames | Preserve partial count and error; quarantine, never claim complete. | Error frame/ordinal if available, decoded versus expected count, completion status, no success archive. | Fault injection mandatory; real codec failure optional |

## Quantitative acceptance criteria

All thresholds in this section are **proposed experimental criteria requiring validation**. They are not measurements from 6N, 6O, or 6P.

### Exact structural and semantic requirements

- Every successful feature row has exactly 229 `float32` values in the index order `left[0:63]`, `right[63:126]`, `pose[126:225]`, indicators `[225:229]`.
- Every clip mask has shape `(T, 4)` and equals the four embedded indicator values for the same frame.
- All feature values are finite. The comparator reports NaN/Inf counts; any non-finite value fails.
- For each accepted complete fixture, each decoded frame marker maps to exactly one output ordinal and one feature row. Counts, order, and mappings must agree exactly; no silent duplication, omission, or compaction.
- Dimensions and the RGB channel contract must agree exactly. Do not resize or reorder channels to make a post-hoc comparison pass.
- Presence and normalization indicators are categorical facts: exact equality for every matched frame is required for a parity pass. A mismatch is a parity failure, not a floating-point tolerance.
- Missing groups retain the existing zero-fill and indicator semantics. Zero coordinates alone never determine presence.

### Proposed coordinate tolerances

Compare left hand, right hand, and pose separately, in normalized-coordinate units, on frames where that modality is present in both arms. For **each** block, propose all of:

- median absolute coordinate difference `≤ 0.002`;
- root-mean-square coordinate difference `≤ 0.005`;
- 95th percentile absolute difference `≤ 0.01`;
- maximum absolute difference `≤ 0.05`.

These are initial research gates, not known MediaPipe repeatability limits. Before interpreting a failure, measure same-arm repeatability under the pinned runtime. If same-arm repeatability exceeds a proposed bound, mark the comparison inconclusive and revise the protocol prospectively rather than relaxing thresholds after seeing Arm B results. Also report per-frame/per-landmark errors and the number of jointly present coordinates; do not hide outliers in a pooled average.

### Timing criteria

- For PyAV frames with valid PTS/time base, preserve the integer PTS, rational time base, and marker association exactly against the validated synthetic timeline.
- Compute `PTS × time_base` as an exact rational; a floating-point seconds view must differ by no more than `1e-12` seconds from that rational conversion.
- The legacy MediaPipe timestamp sequence must be byte-for-byte/equality identical between arms for corresponding frames.
- Missing PTS remains null; duplicate/decreasing PTS remains unchanged and makes source timing ineligible. Never reconstruct any source timestamp from FPS.
- Do not claim OpenCV source-PTS parity: the current OpenCV path does not preserve per-frame source PTS. Report PyAV-versus-fixture PTS validation separately.

### Reliability criteria

- All deterministic fixture outcomes are accounted for. The mandatory test matrix must have no unreported failures or hidden skips.
- `complete_verified` is allowed only when decoding has no error and decoded count equals an independently trusted synthetic expected count. Iterator exhaustion, a stream-reported count alone, or a nominal duration alone is insufficient.
- Any trusted-count mismatch, decoder error, invalid image, MediaPipe task exception, non-finite feature, or feature-index mismatch makes the clip rejected/quarantined and ineligible for default training or temporal analysis.
- A media-level missing-PTS or spontaneous decoder/model failure that cannot be generated is **NOT TESTED**, not PASS. Its adapter/fault-injection counterpart remains mandatory.

### Proposed performance criteria

Under a fixed host, CPU/delegate/thread policy, pinned versions, identical fixtures, and no competing workloads, propose:

- PyAV/OpenCV median decode-only time ratio `≤ 1.25`;
- PyAV/OpenCV median end-to-end time ratio (decode + conversion + both MediaPipe tasks + normalization/assembly) `≤ 1.10`;
- PyAV/OpenCV p95 end-to-end latency ratio `≤ 1.15`;
- PyAV/OpenCV peak resident-memory ratio `≤ 1.20`.

Report absolute milliseconds, frames/second, CPU time, and peak resident memory for both arms, plus ratios. These are provisional budget gates and need confirmation against repeatability and target hardware. A performance pass cannot compensate for feature or reliability failures.

## Failure and quarantine policy

| Failure | Required action |
|---|---|
| Invalid container, no usable stream, or zero decoded frames | Reject with explicit decoder error; do not create a success-shaped feature archive. |
| Decode exception or truncated/incomplete stream | Record the error/counts; mark partial or completion-unverified; quarantine. Never infer completeness from iterator exhaustion. |
| Missing, duplicate, decreasing, or invalid-time-base PTS | Preserve raw values/nulls; mark timing ineligible. The compatibility-clock arm may proceed only if frame processing itself is valid. Never repair or synthesize PTS. |
| Frame-count mismatch | Compare only against trusted expected counts; quarantine known mismatch. Do not treat unknown/estimated stream counts as proof. |
| Genuine missing hand or pose | Preserve the frame row; zero-fill the relevant group and set the existing indicator to zero. Do not fabricate coordinates or drop the timestamp. |
| MediaPipe task exception | Record task and frame status; do not encode it as an ordinary no-detection. Preserve mapping and quarantine the clip by default. |
| Invalid dimensions, color conversion, or non-finite normalized feature | Fail closed before publishing a valid sample; record the frame and explicit error. |
| Feature/timestamp/decoder index mismatch | Reject or quarantine before serialization. No sorting, compaction, or implicit row repair. |
| Placeholder feature row used for diagnostics | It must be all-zero with zero indicators, have an explicit error status, and remain in quarantined output only. Existing training loaders must not consume it as a valid missing-landmark frame. |

No timestamp or landmark coordinate may be fabricated to repair a failed case. A decoder error is not equivalent to a missing landmark, and a missing landmark is not equivalent to a padded batch frame.

## Performance measurement methodology

Performance is a separate objective from parity. Use a fixed synthetic benchmark profile (for example, controlled 720p CFR and VFR clips), the same frames, same number of tasks, and same host. Record CPU model, RAM, OS, power mode, runtime/library versions, MediaPipe model hashes, delegate, and thread settings.

- Use at least 2 warm-up runs and 10 timed paired repetitions per fixture and arm.
- Alternate/counterbalance arm order across repetitions; do not run both arms concurrently.
- Measure task initialization, decode-only, color conversion, MediaPipe hand, MediaPipe pose, normalization/assembly, end-to-end wall time, CPU time, and peak resident memory separately.
- Use a monotonic high-resolution wall timer and an OS-level process working-set/RSS measurement that includes native decoder and MediaPipe allocations. Python-only allocation tracing is insufficient for peak memory.
- Report median, p95, min/max, and raw per-run observations. Keep errors and slow runs; do not remove outliers without a predeclared rule.
- Synthetic performance results characterize only the chosen codec, dimensions, host, and model configuration; they do not prove throughput on production media.

## Risks and limitations

- PyAV's synthetic timestamp behavior is validated only for the formats/cases documented by 6N; a real-source completeness criterion is not established.
- The current OpenCV preprocessing path does not expose a source PTS series. This protocol can validate PyAV timestamps against synthetic fixture timing, but cannot claim direct OpenCV-versus-PyAV PTS parity.
- Pixel differences may result from decoder, YUV/RGB conversion, color range, orientation, or codec behavior and can change MediaPipe detections.
- Identical task configuration does not guarantee identical outputs when decoded pixels or tracker timestamps differ.
- Synthetic hands/pose may not be detected reliably by MediaPipe. Such a case must remain NOT TESTED if it cannot be qualified, rather than being presented as a parity success.
- Proposed coordinate and performance thresholds have not been empirically calibrated.
- No benchmark here establishes Windows packaging compatibility, performance on deployment hardware, or production-video completion.
- No 6F process state or resources were inspected; this protocol task made no interaction with them.

## Implementation prerequisites

Before a future isolated prototype begins:

1. Obtain explicit authorization for synthetic-only MediaPipe inference and identify the permitted task assets. Do not use SignBridge checkpoints or source data.
2. Pin the Python environment, OpenCV/PyAV/FFmpeg/MediaPipe versions, model-asset hashes, execution delegate, and task options. Keep PyAV isolated from project dependencies until separately approved.
3. Generate the 16 test cases or adapter fault injections in an external temporary directory; record generation metadata and actual muxed timestamps. If a pathological fixture cannot be produced, retain its NOT TESTED status.
4. Implement a separate adapter and output path; do not edit the production preprocessor, dataset, collator, model, training code, or existing tensor archives.
5. Enforce one frame envelope per decoder output, explicit feature-row mapping, separate source-PTS and MediaPipe clocks, explicit error statuses, and fail-closed archive/QC validation.
6. Run decoder parity before feature parity. Complete all mandatory matrix cases and same-arm repeatability checks before applying the proposed feature tolerances.
7. Preserve results, raw observations, deviations, versions, and synthetic fixture manifests in a separate experiment report. Do not claim production readiness from a synthetic prototype.

## Scope and verification for Experiment 6P

This deliverable is a protocol only. No videos were generated, no preprocessing was executed, no tensors were opened, and no MediaPipe inference, training, evaluation, or checkpoint loading occurred. No production code, project dependency, dataset, or model file was changed. No held-out/test data was accessed. No Experiment 6F resource or process was accessed or modified, and its process state was not checked.

The machine-readable equivalent is [`exp6p_feature_parity_protocol.json`](../reports/exp6p_feature_parity_protocol.json).

## References

- [6N PyAV prototype and synthetic outcomes](./exp6n-timing-aware-preprocessing-prototype.md)
- [6O MediaPipe integration feasibility](./exp6o-mediapipe-integration-feasibility.md)
- [Existing preprocessing and feature assembly](../scripts/preprocess_isl_csltr.py)
- [Existing preprocessing tests](../backend/tests/test_preprocessing.py)
- [6N decoder tests](../tests/test_exp6n_timing_preprocessing.py)
- [229D feature documentation](../backend/app/ml/README.md)
- [Dataset loader](../backend/app/ml/dataset.py)
- [Sequence collator](../backend/app/ml/collate.py)
