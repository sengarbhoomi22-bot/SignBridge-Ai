# Experiment 6C.1 — Landmark Representation Investigation

**Status:** Read-only descriptive investigation
**Conclusion:** The 229D representation is a reasonable baseline, but its adequacy for cross-signer sentence recognition is **not established**. The saved tensors are finite and structurally consistent, and all three coordinate blocks vary over time. At the same time, hand observations are sparse, two indicators are constant in the analyzed splits, coordinate blocks have different scales and depth semantics, and mean pooling has no explicit frame-position weighting. The available results do not isolate representation quality from limited signer/class coverage or the classifier.

## Scope and safeguards

The numeric audit read only QC-approved `.npz` features and masks from the explicit `train` and `validation` directories. Existing split documentation identifies these as Signers 1–5 and Signer 6, respectively. No other split directory, model, checkpoint, or raw video was opened. No training, inference, augmentation, or classifier ablation was performed. No labels were used to score a model in this investigation.

The companion machine-readable results are in [the JSON report](../reports/exp6c1_landmark_representation_investigation.json).

## Current representation and model

| Input indices | Block | Dimensions | Contents |
|---|---|---:|---|
| 0–62 | Left hand | 63 | 21 MediaPipe hand landmarks × x/y/z |
| 63–125 | Right hand | 63 | 21 MediaPipe hand landmarks × x/y/z |
| 126–224 | Pose | 99 | 33 pose landmarks × x/y/z |
| 225–228 | Indicators | 4 | `m_left`, `m_right`, `m_pose`, `m_norm` |

The active classifier uses a 229→128 linear projection, LayerNorm and GELU, then a one-layer bidirectional GRU with hidden size 128 per direction. It averages the 256D hidden outputs over valid sequence frames before the classifier head. Padding is excluded using packed lengths and a valid-frame mask; genuine frames with absent hands remain in the sequence. With one GRU layer, the configured internal/input-projection dropout paths are zero; the classifier head uses the configured dropout. See the [GRU implementation](../backend/app/ml/models/gru_classifier.py#L35) and [Experiment 6B configuration](../scripts/exp6b_loso_evaluation.py#L368).

The [preprocessor](../scripts/preprocess_isl_csltr.py#L193) assembles Candidate B as left hand, right hand, pose, then the four indicators. Missing articulator arrays are zero-filled, and the same frame indicators are stored both in the tensor and as a separate `presence_mask`. The [dataset loader](../backend/app/ml/dataset.py#L67) loads features and masks; the [collator](../backend/app/ml/collate.py#L18) returns a separate `presence_masks` tensor. The [training loop](../backend/app/ml/training/train.py#L230), however, calls the model with only `features` and `lengths`. The four embedded indicators remain model inputs, but no separate modality mask gates or removes absent-block coordinates inside the GRU.

## Verified measurements from permitted tensors

Counts below use the dataset's existing QC/suitability rules. Coordinate statistics use frames where the corresponding modality indicator and `m_norm` are both active. Hand-pattern shares are frame-weighted; clip-weighted hand presence is reported separately because the two averaging schemes are not interchangeable.

### Coverage and presence

| Split | Usable clips | Frames | Frames per clip (min / median / mean / max) | `m_left` frame mean | `m_right` frame mean | `m_pose` | `m_norm` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train (Signers 1–5) | 298 | 26,775 | 50 / 89 / 89.849 / 160 | 0.4169 | 0.5633 | 1.0000 | 1.0000 |
| Validation (Signer 6) | 61 | 5,993 | 62 / 98 / 98.246 / 146 | 0.3791 | 0.6543 | 1.0000 | 1.0000 |

Frame-weighted hand-presence patterns:

| Split | Both present | Left only | Right only | Neither present |
|---|---:|---:|---:|---:|
| Train | 25.01% | 16.68% | 31.32% | 26.98% |
| Validation | 28.33% | 9.58% | 37.09% | 25.00% |

By clip-weighted means, left/right presence is 0.4582/0.5493 in train and 0.3737/0.6486 in validation. The left hand is entirely absent for 19 train clips and 7 validation clips; the right hand, pose, and normalization-valid indicator are never entirely absent in these QC-approved clips. These are descriptive split summaries, not evidence that signer identity caused the differences.

The indicators in feature columns 225–228 exactly match the saved masks in both splits. All selected tensors have 229 finite features per frame. Every absent hand frame has an exactly zero-filled hand block (15,612/15,612 left and 11,692/11,692 right in train; 3,721/3,721 left and 2,072/2,072 right in validation). In these selected tensors, the exact-zero fraction among present, normalization-valid coordinate scalars was 0.0. That observation does **not** make zero a safe missingness test: the [preprocessing unit test](../backend/tests/test_preprocessing.py#L184) verifies a present wrist depth of exactly zero, while missing blocks are also zero-filled. Missingness must be determined from the indicators, not coordinate values.

### Coordinate ranges, scaling, and motion

| Split / block | Active frames | Normalized coordinate min–max | Pooled scalar SD | Mean adjacent-frame per-joint displacement |
|---|---:|---:|---:|---:|
| Train / left hand | 11,163 | −2.891 to 3.295 | 0.639 | 0.0887 |
| Train / right hand | 15,083 | −2.865 to 3.210 | 0.519 | 0.1033 |
| Train / pose | 26,775 | −7.505 to 10.146 | 2.151 | 0.1480 |
| Validation / left hand | 2,272 | −2.332 to 3.343 | 0.970 | 0.1471 |
| Validation / right hand | 3,921 | −2.378 to 3.126 | 0.657 | 0.1349 |
| Validation / pose | 5,993 | −7.183 to 9.411 | 2.316 | 0.1561 |

Displacement is in normalized coordinate units, computed only for adjacent frames where the block and normalization-valid flags are active in both frames. All selected clips report 25 FPS. Motion is present in all three blocks, but these summaries do not distinguish signing motion from detector jitter or other body movement.

The pose block has 99 channels and a larger pooled coordinate spread than either 63-channel hand block in both splits. This is a verified scale difference, not proof that pose dominates the learned classifier. The model projects all channels together and has no separate per-block normalization before the linear projection; LayerNorm is applied after that projection. Whether this affects learning requires a controlled ablation.

## Preprocessing and information preservation

### Torso centering and scale

The preprocessor first uses the midpoint of pose shoulders 11 and 12 and their 2D distance as center and scale when the shoulder distance is at least 0.05. If that fails, it can use the hip midpoint and hip distance × 1.25, re-use the prior anchor for up to five frames, or fall back to image center `(0.5, 0.5)` and scale `0.20`. Only the shoulder-anchor path sets `m_norm=1`; the fallback paths set it to 0. A lower scale bound of `1e-4` is applied before division. In the analyzed QC-approved splits `m_norm` is 1 for every frame, but the code allows approximate fallback coordinates in other clips.

For x/y, each landmark is translated relative to the 2D torso center and divided by scale. Pose z is divided by scale but not translated; hand z is also divided by scale and retains its wrist-relative origin. Thus the representation does not place hand and pose depth in a common physical reference frame. The transformation reduces image translation and approximate body-size variation, but it does not by itself canonicalize camera viewpoint or body rotation.

The preprocessor records the normalization-valid ratio and expired-fallback ratio at clip level, but does not serialize the per-frame reference code (`shoulders`, `hips`, `temporal`, or `frame-center`) into the feature tensor. It also does not retain per-landmark confidence/visibility in the 229D representation. Hand/pose detector calls catch exceptions and replace the result with `None`; clip-level QC may detect low coverage, but the individual exception cause is not preserved in the feature sequence.

### Hand and pose feature roles

**Verified:** Both hand blocks have substantial missingness and vary over time; pose is present in every selected frame and varies over time. Missing hand blocks are exactly zero-filled while their indicators are available in the input. Pose has more channels and greater pooled scalar spread in these data.

**Not established:** No training or inference ablation was allowed, so this audit cannot say how much predictive value comes from the left hand, right hand, or pose, whether pose dominates the classifier, or whether explicit modality gating would improve accuracy. The prior [Exp6A diagnostic](./exp6a-data-model-diagnostic-report.md#L85) reports weak training leave-one-out accuracy for simple combined clip summaries (nearest centroid 8.78%, 1-NN 6.04%) and validation summary baselines of 29.51% and 27.87%. Those analyses combine the blocks; they are not block-specific ablations and are sensitive to very low per-class support.

## Temporal pooling

The GRU processes ordered frames in both directions. Mean pooling is applied to its context-bearing hidden outputs, not to the raw coordinates; consequently it does not erase all order information. However, the final aggregation weights every valid hidden output equally and has no explicit temporal position or phase weighting. Brief signing transitions may be diluted, and two sequences with differently placed motion can produce similar averages. Sequence length is used for packing and the pooling denominator but is not a separate learned duration feature.

The measured nonzero frame-to-frame displacement verifies temporal variation in the saved sequences. It does not prove that the current classifier uses that variation effectively. Historical Signer 6 validation results report mean pooling at 52.46% accuracy and attention pooling at 49.18%; this cautions against assuming attention is automatically better, but is not evidence that mean pooling is optimal. See the [prior Exp6A report](./exp6a-data-model-diagnostic-report.md#L174).

## Evidence from persistent-error and Experiment 6B reports

- The [persistent-error input analysis](./persistent-error-input-analysis.md#L69) compares 26 persistent errors with 33 correctly classified Signer 6 clips. It reports modest hand-presence differences, pose and normalization indicators fixed at 1.0, and descriptive differences in pose spread/displacement. The groups were selected by model outcome and contain one signer; the report explicitly treats the comparisons as exploratory, not causal.
- The [original Experiment 6B report](./exp6b-cross-signer-generalization-report.md#L266) reports 155/296 shared held-out clip predictions wrong in all five seeds and 17 shared classes with zero correct predictions. That experiment used the held-out signer for checkpoint selection/early stopping, so its scores are optimistic validation-style estimates.
- The [corrected nested Experiment 6B report](./exp6b-corrected-cross-signer-report.md#L335) reports pooled shared accuracy 250/1480 = 0.1689 and full held-out accuracy 250/1490 = 0.1678. This establishes a serious cross-signer performance concern for the current pipeline, but it cannot attribute the errors to the 229D representation rather than limited signers, class coverage, detector quality, optimization, or the classifier.

## Potential weaknesses and status

| Item | Status | Evidence and interpretation |
|---|---|---|
| Sparse hand observations | **Verified** | Left hand is absent in 58.3% of train frames and 62.1% of validation frames; right hand is absent in 43.7% and 34.6%, respectively. Neither hand is present in 26.98% and 25.00% of frames. Some clips have no left hand for their full duration. These could be detector misses, occlusion, signing style, or other factors; the aggregate data do not identify the cause. |
| Zero-fill ambiguity | **Verified design risk** | Missing blocks are zero-filled; a valid wrist z can also be zero. Indicators disambiguate this in principle, but the model has no explicit modality gating. |
| Constant indicators in these splits | **Verified for selected data** | `m_pose` and `m_norm` are 1 for every selected frame, so those two channels provide no within-split variation. They may still be useful under future capture conditions. |
| Coordinate block scale and dimension imbalance | **Verified measurement; effect is a hypothesis** | Pose has 99 channels and higher pooled scalar SD. No per-input-channel standardization is applied before projection. Learned contribution was not measured. |
| Depth-origin mismatch | **Verified preprocessing semantics; predictive harm is a hypothesis** | Hand z remains wrist-relative while pose z follows MediaPipe's separate pose-depth convention; both are scaled by shoulder distance. Their numeric values should not be interpreted as a shared physical depth coordinate. |
| Fallback provenance | **Verified implementation limitation** | `m_norm` separates shoulder-valid from approximate normalization, but per-frame fallback source is not stored. Clip-level fallback summaries cannot localize affected frames. |
| Missing confidence/visibility | **Verified implementation limitation** | Per-landmark confidence is not included; binary presence indicates detector output, not coordinate reliability. |
| Temporal compression | **Verified architecture; loss of useful information is a hypothesis** | Uniform mean over recurrent states has no explicit phase weighting. Earlier validation did not show attention to be better. |
| Cross-signer suitability | **Not established** | Corrected Exp6B is low, but the study has five development signers and sparse class support. It is not a representation-only experiment. |

## Prioritized recommendations for Experiment 6C.2 / 6D

1. **Run a controlled block ablation (6C.2):** full 229D, hands-only, pose-only, left-only, right-only, and selected combinations. Keep outer signer validation isolated using the corrected nested protocol over Signers 1–5; use the same seeds, epoch rule, and model budget. Fit all preprocessing statistics within each training fold. Do not select the winner on an outer signer.
2. **Test missingness explicitly:** compare current embedded indicators with structured block gating and report results by hand-presence pattern and normalization validity. If detector confidence/visibility is available, retain it as a separate measured feature. Never infer absence from zero coordinates.
3. **Audit normalization alternatives:** compare the current anchor with well-specified robust and orientation-aware variants. Preserve hand-z and pose-z semantics separately; log per-frame anchor source and validity so fallback behavior can be diagnosed.
4. **Test temporal representations conservatively (6D):** compare the current masked mean with low-capacity phase/temporal summaries or alternative pooling under matched folds. Track frame rate and duration explicitly. Prior attention results caution against assuming a more complex pooler will help.
5. **Prioritize signer/class coverage over model scale:** the prior diagnostic reports 298 training clips across 71 classes (about 4.2 clips/class) and one validation clip per active class. Add independent signers and repeated clips per class before escalating to a larger architecture.

## Scientific limitations

- This investigation is descriptive; it contains no newly trained or inferred model results and no causal feature attribution.
- The measured tensor set comprises 298 training clips and 61 validation clips. Validation is one signer, and class coverage differs across signers.
- The prior simple feature baselines use combined mean summaries; they do not prove that the raw representation is or is not sufficient for a recurrent model.
- Persistent-error comparisons are post-hoc and outcome-selected. Corrected 6B results diagnose system-level generalization, not a single component.
- Normalized coordinates are not physical distances or anatomical measurements; temporal displacement can include detector noise.
- No conclusions generalize to Signer 7, the test partition, or the full ISL population. Those data were not accessed.

