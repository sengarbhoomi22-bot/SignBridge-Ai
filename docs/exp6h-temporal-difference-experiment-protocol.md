# Experiment 6H — Position vs. Position + First Temporal Differences

## Status and scope

**Protocol proposal only.** No feature transform, training script, model code, checkpoint, or dataset was changed or executed. At the time this protocol was prepared, the separate Experiment 6F runner was still active. Therefore the 6H pooling choice is deliberately unresolved, and 6H must not start until 6F has completed and the pooling method is frozen.

This document uses source code and prior reports to specify an auditable comparison. It does not claim that adding temporal differences will improve recognition.

## Research question and hypothesis

**Question:** Does appending first-order, time-normalized coordinate differences to the existing 229D position representation improve sentence recognition on held-out Signers 1–5 under corrected nested LOSO?

**Hypothesis:** Explicit adjacent-frame coordinate rates may make local direction and transitions easier for the same Bi-GRU to use. They may instead amplify landmark noise and frame-dependent normalization changes, or increase overfitting. This is untested.

## Existing representation and protocol facts

- The stored frame vector is 229D: 63 left-hand coordinates, 63 right-hand coordinates, 99 pose coordinates, and four indicators ordered `[m_left, m_right, m_pose, m_norm]`. The indicators are also stored in a separate `presence_mask`; the model receives the indicators inside `features`, while the training loop passes `features` and `lengths` rather than the separate mask ([preprocessor layout](../scripts/preprocess_isl_csltr.py#L289), [indicator assembly](../scripts/preprocess_isl_csltr.py#L545), [training inputs](../backend/app/ml/training/train.py#L231)).
- Corrected 6B holds out one of Signers 1–5, uses the other four as development data, and runs four inner signer-validation splits. Inner encoders use only inner-training labels; unseen inner-validation labels are excluded from closed-set selection. Each inner best epoch is selected independently by validation macro-F1; the median is rounded to the nearest integer with half ties upward. A fresh final model trains on all four development signers for that duration, and outer evaluation happens only afterward ([6B protocol](./exp6b-corrected-cross-signer-report.md#L5), [epoch rule](../scripts/exp6b_corrected_loso_evaluation.py#L307)).
- The 6B seed set is `42, 7, 21, 123, 2026`; its mean-pooling configuration disables spatial and temporal augmentation ([seed constants](../scripts/exp6b_loso_evaluation.py#L74), [6B configuration](../scripts/exp6b_loso_evaluation.py#L368)).
- The current 229D features are normalized image-landmark coordinates, not calibrated physical positions. The preprocessor obtains `fps_declared` from the video, falling back to 25 FPS when unavailable, and synthesizes MediaPipe timestamps from frame index and that rate. Every successfully decoded frame is appended in order. The per-clip metadata stores `fps_declared` and frame count, not a per-frame timestamp series ([FPS source](../scripts/preprocess_isl_csltr.py#L416), [timestamp generation](../scripts/preprocess_isl_csltr.py#L485), [frame append](../scripts/preprocess_isl_csltr.py#L552), [saved metadata fields](../scripts/preprocess_isl_csltr.py#L671)).
- The 6C.1 report records 25 FPS for the selected clips and training lengths from 50 to 160 frames (median 89). It computed displacement only for adjacent frames with valid modality presence and normalization indicators. Those measurements are in normalized coordinate units and may include detector jitter ([6C.1 report](./exp6c1-landmark-representation-investigation.md#L33), [displacement method](./exp6c1-landmark-representation-investigation.md#L58)).
- The available training inventory has 298 clips from Signers 1–5 across 71 classes. Each observed signer/class cell has at most one clip, and only 41 classes have one clip from every training signer; this limits independent evidence about generalization ([6C.2 coverage](./exp6c2-signer-class-coverage-investigation.md#L7), [class support](./exp6c2-signer-class-coverage-investigation.md#L131)).
- The shared GRU accepts a configurable input dimension through its input projection. The generic constructor defaults to endpoint pooling; the effective 6B configuration explicitly uses mean pooling. The 6F comparison is still in progress, so this protocol does not select or assume a winner ([GRU input projection](../backend/app/ml/models/gru_classifier.py#L84), [6B effective pooling](../scripts/exp6b_loso_evaluation.py#L369), [6F runner](../scripts/exp6f_attention_vs_mean_evaluation.py)).

## Relationship to prior experiments

Experiment 6E recommended a controlled attention-versus-mean comparison under corrected LOSO; 6F is that separate pooling study. Experiment 6G proposed testing positions plus first differences after 6F. This protocol formalizes that representation comparison, keeps the original position channels intact, and makes the selected 6F pooling method identical in both arms ([6E roadmap](./exp6e-model-improvement-roadmap.md), [6G investigation](./exp6g-temporal-motion-representation-investigation.md), [6F protocol](./exp6f-attention-vs-mean-pooling.md)).

## Proposed feature definition

Let a valid, unpadded sample have frame vectors \(X_t \in \mathbb{R}^{229}\), for \(t=0,\ldots,L-1\). Split each vector into its coordinate and indicator parts:

\[
X_t = [P_t, M_t], \qquad
P_t = [P_t^L, P_t^R, P_t^{pose}] \in \mathbb{R}^{225}, \qquad
M_t = [m_t^L,m_t^R,m_t^{pose},m_t^{norm}] \in \{0,1\}^4.
\]

The added 229D block is **225 coordinate rates plus four difference-validity flags**. It does not differentiate the categorical presence indicators. The original 229D block, including its four indicators, is copied unchanged:

\[
Z_t = [X_t, D_t] \in \mathbb{R}^{458}.
\]

For \(t \ge 1\), let \(F\) be the per-clip declared frame rate in frames/second and let \(\Delta t_t=1/F\) seconds under the preprocessor's uniform-frame-spacing assumption. Define pair-validity flags:

\[
q_t^{norm}=m_t^{norm}m_{t-1}^{norm},
\]
\[
q_t^L=q_t^{norm}m_t^Lm_{t-1}^L,\quad
q_t^R=q_t^{norm}m_t^Rm_{t-1}^R,\quad
q_t^{pose}=q_t^{norm}m_t^{pose}m_{t-1}^{pose}.
\]

For each coordinate \(j\) in a modality block \(B\in\{L,R,pose\}\), define:

\[
v_{t,j}^{B} =
\begin{cases}
\dfrac{P_{t,j}^{B}-P_{t-1,j}^{B}}{\Delta t_t}, & q_t^{B}=1,\\
0, & q_t^{B}=0.
\end{cases}
\qquad
D_t=[v_t^L,v_t^R,v_t^{pose},q_t^L,q_t^R,q_t^{pose},q_t^{norm}].
\]

Thus `D_t` has \(63+63+99+4=229\) values. The four final values identify whether each rate block is valid; they are not rates or differences of the original indicator channels. These flags distinguish an invalid zero placeholder from a valid zero coordinate change.

### Boundary, missingness, and padding rules

1. **First frame:** \(D_0\)'s 225 rate entries and four validity flags are all zero. The rate is undefined at this boundary, not an observed zero-motion measurement. The zero validity flags make that distinction explicit; no wraparound or synthetic predecessor is used.
2. **Presence changes:** A modality's coordinate difference is valid only when that modality is present at both consecutive frames and normalization is valid at both endpoints. If either endpoint is absent or invalid, set that modality's rate block to zero and its `q` flag to zero. Do not subtract a zero-filled missing block, bridge an absent interval, or fabricate coordinates. The unchanged \(X_t\) still contains the original per-frame indicators and coordinate values.
3. **Zero coordinates:** A coordinate equal to zero is not itself missing. Validity comes from the explicit flags; a present normalized landmark can legitimately have a zero coordinate.
4. **Padding:** Build differences on each original sample before batching, using only its true length \(L\). Never compute a difference at \(t \ge L\), across batch padding, or between the end of one sample and another. The collator then pads the combined 458D sequence, and the unchanged lengths must be passed to packed-sequence processing. The existing collator derives lengths from each sample and marks padding separately ([collator lengths and mask](../backend/app/ml/collate.py#L50), [packed GRU input](../backend/app/ml/models/gru_classifier.py#L139)).
5. **Normalization:** Requiring `m_norm=1` at both endpoints follows the validity condition used in 6C.1's displacement analysis. Even then, normalized coordinates can change with the shoulder-derived scale and anchor; these are normalized-coordinate rates, not physical velocities.

### Frame-interval feasibility gate

The only frame timing saved with each current tensor is per-clip `fps_declared`; there is no per-frame presentation-timestamp array. The preprocessor synthesizes timestamps from frame index and FPS, and falls back to 25 FPS if the video FPS property is falsey. The 6C.1 inventory reports 25 FPS for all selected clips, so the proposed interval for those clips is the **nominal declared** \(\Delta t=1/25=0.04\) seconds. Dividing by this interval yields normalized-coordinate units per nominal second, not calibrated physical speed.

Before any implementation, verify every permitted training sample has finite positive FPS metadata and determine whether its 25 FPS value came from the video or the preprocessor fallback. The current metadata does not record that provenance, and it cannot represent variable frame intervals. If true per-frame timing or variable-frame-rate handling is required, the existing tensors are insufficient; timestamp/provenance capture must be designed separately before this experiment. Do not silently substitute 25 FPS for an unverified interval or describe the result as physical velocity.

## Input shape and model change

| Arm | Per-frame layout | Model input dimension |
|---|---|---:|
| Control | Original \(X_t\), unchanged | 229 |
| Experimental | Original \(X_t\) followed by \(D_t\) | 458 |

Both use the same one-layer bidirectional GRU, hidden size 128 per direction, classifier, selected pooling method, and training procedure. Only the added difference representation and the necessary input-layer width change. The existing first projection becomes `Linear(229, 128)` in control and `Linear(458, 128)` in the experimental model; this adds 29,312 input-weight parameters (the same 128 biases remain). GRU and classifier dimensions do not change.

For reproducible paired initialization, a future implementation should initialize the control model from the run seed, copy its shared model parameters and original-position input columns into the experimental model, and initialize the new difference columns by a documented, fixed rule. A zero initialization for the added columns would make the experimental model's initial forward function match the control while still allowing gradients to train the new weights. Restore a matched RNG state before data shuffling/training so both arms use the same sample order and stochastic training stream. Record and audit the initialization rule; do not rely on equal seeds alone when tensor shapes differ.

## Pooling dependency on Experiment 6F

Let \(p^*\) denote the one pooling method frozen after 6F completes. Both 6H arms must use this exact same \(p^*\); do not compare mean pooling in one arm with attention in the other.

- If 6F's final report supports one method under its predeclared comparison, record that method and its rationale before starting 6H.
- If 6F is inconclusive or establishes no meaningful advantage, retain the established corrected-6B masked-mean baseline as the conservative default.
- Save the final 6F report and the signed-off \(p^*\) decision with the 6H protocol/run configuration before any model initialization.
- As 6F selects pooling using the same five-signers evaluation framework, 6H should be described as a representation comparison **conditional on the 6F-selected pool**, not an independent evaluation of the entire architecture-selection process. Do not claim independent external generalization without additional signers.

The 6F runner was observed still running during this protocol preparation. No 6F result was inspected or assumed, and no 6F file, checkpoint, output, or process was changed. 6H remains proposal-only until 6F finishes.

## Fair comparison and corrected nested LOSO

After the 6F pooling choice and timing feasibility gate are resolved, use the corrected 6B design without changing its signer splits:

1. Use only permitted training data from Signers 1–5. For each of five outer folds, hold out one signer and use the other four as development signers.
2. For each outer fold and each seed `42, 7, 21, 123, 2026`, run four inner signer-validation splits. Each inner run trains on three development signers and validates on the fourth; the outer signer is excluded from all inner operations.
3. Fit each inner label encoder using only that inner training subset. Exclude inner-validation examples whose labels are absent from its training vocabulary from closed-set checkpoint selection.
4. For each arm, select each inner best epoch independently using the 6B validation macro-F1 rule. Compute the median of those four selected epochs and round to the nearest integer, with exact halves rounded upward. Apply the same rule to both arms; epoch counts may differ if their inner results differ.
5. Initialize and train a fresh final model for each arm on all four outer development signers for that arm's predetermined duration. No outer-signer data may influence epoch selection, training duration, checkpoint choice, or thresholds.
6. Evaluate the held-out outer signer only after final training. Preserve unseen-class handling and all metric definitions from corrected 6B.

This yields 25 outer evaluations and 100 inner fits per arm (250 fits total). Use the same signer splits, seed values, label rules, optimizer, batch size, loss, regularization, maximum epochs, early-stopping metric/patience, and run-selection logic. The feature-construction code is the sole planned data/model difference, plus the 229-to-458 input-layer width required to consume it. Keep augmentation disabled as in corrected 6B.

For fair paired summaries, report pooled shared-class and full-class accuracy, active-class macro-F1, support, per-fold/per-signer and per-seed results, and paired experimental-minus-control differences. Treat signer, not clip or seed-fold run, as the generalization unit. Five signers do not justify treating 25 runs or individual clips as independent evidence of statistical significance.

## Risks and limitations

- **Timing:** `fps_declared` is a clip-level nominal value; per-frame timestamps and FPS-fallback provenance are absent. Exact frame intervals cannot be independently recovered for variable-rate media from current tensors.
- **Coordinate semantics:** Coordinates are normalized and the anchor/scale can vary. Rates can include normalization movement and detector jitter; they are not physical velocities.
- **Missingness:** A hand may be absent in many frames. Pair gating avoids invented trajectories but reduces valid difference observations. Modality-level flags cannot expose every individual-joint failure.
- **Boundary sentinel:** The first-frame rate is undefined and represented by zero with validity flags off. This is distinguishable from a valid zero rate, but the model must learn that convention.
- **Capacity:** The experimental input projection adds 29,312 weights. Any difference in outcomes may reflect the added parameters as well as the new information; this is inherent in the requested 458D comparison.
- **Data limits:** There are only 298 training clips across 71 classes, with at most one clip for each signer/class cell. Performance estimates across five signers remain uncertain.
- **Pooling selection:** The chosen pooling is conditional on 6F. The 6H comparison does not independently validate that earlier choice.
- **Scope:** The current model is bidirectional and offline. These features/protocol do not establish causal streaming behavior.

## Acceptance criteria

Before training, record a minimum practically meaningful improvement threshold for the primary metric and any secondary-metric guardrails; do not select them after viewing outer-fold results. Treat the representation as promising only if:

- The experimental arm improves pooled shared-class accuracy by at least the predeclared threshold.
- Paired fold/signer results are reasonably consistent and the apparent gain is not driven solely by one signer.
- Full-class accuracy and active-class macro-F1 do not show a material, unexplained regression.
- Feature-validity, timing, split-isolation, and output audits pass.

Otherwise conclude that improvement is not established (or that results are inconclusive), retain the simpler 229D representation, and seek evidence from additional independent signers before adoption. Do not force a positive conclusion or claim statistical significance from clips/seeds alone.

## Data-isolation and execution safeguards

- The planned evaluation uses only Signers 1–5 within the training partition.
- Do not enumerate, read, load, or evaluate Signer 7 or any test-partition material; do not use test data for selection.
- Do not use Signer 6 in the 6H comparison.
- Keep each outer signer out of all corresponding inner work and final training.
- Before any later run, audit canonical signer IDs, encoder class sets, sequence lengths, timing metadata, feature dimensions, and pair-validity flags without opening prohibited partitions.
- Do not begin 6H until Experiment 6F is finished, its result is documented, the pooling choice is frozen, and the frame-interval feasibility gate is satisfied.
- This task created no training code and performed no training, inference, or checkpoint loading.
