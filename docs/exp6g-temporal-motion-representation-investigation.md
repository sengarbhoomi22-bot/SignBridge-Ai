# Experiment 6G: Temporal Motion Representation Investigation

## Scope and evidence labels

This is a read-only investigation of the existing representation and code. No dataset tensors or partition files were opened, and no checkpoint was loaded. Statements below are marked as **verified** when supported by source or saved reports; proposed benefits and risks are **hypotheses**, not measured model effects.

## Research question

Does the current 229-dimensional, ordered landmark sequence explicitly represent movement, direction, speed, and transitions, or must the recurrent model infer those properties from successive positions?

## Findings

- **Verified:** Each frame contains 63 left-hand coordinates, 63 right-hand coordinates, 99 pose coordinates, and four presence/normalization indicators. The preprocessor assembles the 229D layout and normalizes coordinates relative to a torso anchor and scale ([preprocessing layout](../scripts/preprocess_isl_csltr.py#L243), [feature assembly](../scripts/preprocess_isl_csltr.py#L289)).
- **Verified:** The corrected Experiment 6B reference is a one-layer, bidirectional GRU with 128 hidden units per direction, 229D input, and masked mean pooling. The shared model class is configurable and defaults to endpoint pooling; this report describes the **effective corrected-6B mean-pooling configuration**, not every call site or the class default ([corrected 6B effective configuration](../scripts/exp6b_loso_evaluation.py#L368), [model implementation](../backend/app/ml/models/gru_classifier.py#L92)).
- **Verified:** Frame order is preserved. The GRU processes valid sequence lengths using packed sequences; the mean pool averages valid hidden states and excludes padded frames ([GRU sequence handling and mean pooling](../backend/app/ml/models/gru_classifier.py#L139), [padding and lengths from collate](../backend/app/ml/collate.py#L50)).
- **Verified:** No velocity, acceleration, explicit inter-hand displacement, or temporal phase feature is included in the 229D frame vector. Ordered positions can nevertheless let a GRU *learn* changes and temporal context; absence of explicit derivative channels does not establish that motion information is absent.
- **Verified:** The dataset/collator also carries a separate presence-mask tensor, but the training loop passes `features` and `lengths` to the model, not that separate tensor. The model receives missingness through the four indicator channels embedded in the 229D input ([collator masks](../backend/app/ml/collate.py#L50), [training inputs](../backend/app/ml/training/train.py#L231)).
- **Verified:** The preprocessing code takes each successfully decoded frame in order and appends its feature vector; it uses the video's declared FPS (falling back to 25 FPS) to calculate timestamps. The 6C.1 report says selected clips report 25 FPS; training sequence lengths range from 50 to 160 frames (median 89). The preprocessing path does not resample clips to a fixed temporal length ([FPS and timestamps](../scripts/preprocess_isl_csltr.py#L416), [frame processing](../scripts/preprocess_isl_csltr.py#L485), [feature append and tensor creation](../scripts/preprocess_isl_csltr.py#L552), [6C.1 measurements](./exp6c1-landmark-representation-investigation.md#L33)).
- **Verified:** Optional training-time speed scaling uses monotonic nearest-neighbour frame indices, preserving endpoints and copying whole frames without interpolation. The corrected 6B configuration disables both spatial and temporal augmentation ([resampler](../backend/app/ml/augmentation/temporal.py#L96), [whole-frame copy](../backend/app/ml/augmentation/temporal.py#L207), [6B augmentation settings](../scripts/exp6b_loso_evaluation.py#L369)).
- **Verified:** For adjacent frames where the landmark block and normalization-valid indicators are active, 6C.1 measured nonzero average displacement in normalized coordinate units for hands and pose. Its report cautions that these values may include detector jitter or other body motion; they do not prove that the model recognizes signing motion ([6C.1 displacement analysis](./exp6c1-landmark-representation-investigation.md#L51)).
- **Verified:** The available training inventory has 298 clips from Signers 1-5 across 71 classes, about 4.2 clips per class on average; no signer contributes more than one clip to an exact class. Only 41 classes meet the report's all-five-signers balanced criterion ([6C.2 inventory](./exp6c2-signer-class-coverage-investigation.md#L7), [class and signer coverage](./exp6c2-signer-class-coverage-investigation.md#L50)).
- **Verified:** Corrected 6B reports 16.89% pooled shared-class accuracy (250/1480) and 16.78% pooled full-class accuracy (250/1490). These results establish a conservative cross-signer reference, but do not identify representation as the cause of errors ([corrected 6B results](./exp6b-corrected-cross-signer-report.md#L335)).

### What the model receives versus what it may infer

| Information | Explicitly supplied | Potentially inferable from the ordered sequence |
|---|---|---|
| Landmark positions | Per-frame normalized hand and pose coordinates. | Not applicable; positions are directly represented. |
| Frame-to-frame displacement and direction | No derivative channels. | Signed coordinate changes can be learned from neighboring inputs and recurrent state. |
| Relative motion of both hands | No explicit pairwise displacement channel. Both hand blocks are present together. | The GRU can compare their simultaneous trajectories. |
| Hand-to-body movement | No explicit hand-to-shoulder distance feature. Hand and pose x/y coordinates use the same per-frame center and scale, including the selected fallback transform; a separate indicator records normalization validity. | A model can combine hand and pose coordinates to infer relative movement. |
| Temporal ordering | Frames are supplied in sequence order. | The forward and backward recurrent states encode ordered context. |
| Duration and signing speed | Sequence length is supplied to packing and pooling, but there is no separate duration or speed scalar. The current clips report 25 FPS. | Duration may be reflected indirectly in valid frame count and recurrent processing; speed may be reflected in how many frames transitions occupy. Neither is explicitly normalized or supervised. |
| Missing landmarks | Four per-frame indicators accompany the coordinates; absent landmark blocks are zero-filled by preprocessing. | The model can condition on the indicators. A zero coordinate alone is not a reliable missingness test. |

### Architecture interpretation and limitations

The bidirectional GRU processes each sequence in both chronological directions, so its frame states can use preceding and following context. This is an offline model: the backward direction uses future frames and is not, without a separate redesign, a causal real-time recognizer. The masked mean pool excludes padding but gives every valid hidden state equal pooling weight. Because those states are contextual, averaging them does not erase all order information; however, it does not explicitly preserve a separate ordered trajectory or a named transition summary.

The preprocessing normalization is frame-sensitive: it uses shoulder landmarks when available, with hip, bounded temporal-reference, and frame-center fallbacks. Differences between normalized coordinates can therefore include changes in the anchor or scale, not just signer movement. In addition, the code scales hand z and pose z without establishing a shared physical origin. Cross-modality 3D distances should not be treated as calibrated geometry without further validation ([anchor fallbacks](../scripts/preprocess_isl_csltr.py#L193), [coordinate normalization](../scripts/preprocess_isl_csltr.py#L243)).

**Verified limitations:** the inventory is small relative to 71 classes and has limited repeated signer/class observations; class coverage differs by signer. The model has no explicit derivative channels, graph, or duration input. The 6B result is weak in absolute cross-signer accuracy.

**Hypotheses, not established causes:** explicit motion features might make transitions easier to learn; added channels might instead amplify detector noise, normalization changes, and overfitting. Current results cannot separate these possibilities from signer variation, class coverage, capture conditions, or class difficulty. The 6B accuracy is not evidence that the representation itself is inadequate.

## Candidate representations

These are conceptual options only; none was implemented or evaluated in this investigation.

| Candidate | Potential benefit | Information loss / noise and missingness risks | Cost, data fit, and overfitting risk | Corrected nested-LOSO compatibility |
|---|---|---|---|---|
| **A. Existing 229D positions** | Keeps normalized pose and hand locations, frame order, and explicit presence indicators; the GRU can infer changes from ordered inputs. | No direct transition channel; normalization anchor/scale changes and landmark jitter remain in the coordinates. Zero-filled absent blocks must be interpreted using indicators. | Existing input and model; best-supported baseline. Limited independent signer/class observations remain a generalization risk. | Use as the control, with identical existing preprocessing and mean pooling. |
| **B. Positions + first differences** | Adds signed, local coordinate changes that could expose direction and transition strength more directly while retaining positions. | Differences amplify frame jitter and anchor/scale changes. A difference is valid only when both adjacent observations and normalization are valid. Do not bridge missing spans or compute through padding. A difference-only representation would lose static pose/hold information; concatenation avoids that loss. | Low arithmetic cost; concatenation roughly doubles coordinate channels before any validity flags and changes the input projection's parameter count. Plausible with the current dataset, but extra capacity and noise may overfit. | Strong candidate for one controlled ablation. Compute only over true lengths, mask invalid adjacent pairs, fit any feature scaling on inner-training data only, and keep outer signers untouched. |
| **C. Positions + first and second differences** | Could expose changes in transition rate as an acceleration-like descriptor. | Second differences amplify noise further and require three consecutive valid observations and a justified time base. They can overemphasize detection artifacts; retaining positions is necessary to preserve static holds. | Higher channel count and more input-projection parameters; least attractive at 298 training clips. | Technically compatible, but defer until first differences show stable value. Apply masks and training-only scaling inside every inner split. |
| **D. Relative landmark features** | Hand-to-shoulder or hand-to-torso relations may reduce some signer-specific translation/scale variation and make spatial relationships more direct. | Some x/y relations may be redundant with torso normalization. Magnitude-only distances discard signed direction. Missing landmarks invalidate relations. Hand and pose z are not demonstrated to share an origin, so cross-modality 3D distances are not justified by current preprocessing. | Low computation but additional features and design choices; limited data increases selection/overfit risk. | Compatible if relations are fixed in advance, based on valid landmarks only, and any learned normalization is fitted inside training folds. |
| **E. Normalized-time / phase representation** | Could align comparable signing phases and reduce variation in the number of frames used for the same sign. | Phase normalization can erase absolute duration and signing-speed cues, and can distort transition timing. Interpolating through missing landmarks would fabricate values. Nearest-neighbour resampling duplicates or drops frames and changes apparent speed. | Modest compute, but choice of temporal bins/warping adds tuning degrees of freedom; higher risk with few clips. | Compatible only if resampling uses valid sequence lengths, preserves missingness semantics, and is predeclared or tuned solely within inner folds. Keep duration as a separate feature if its loss is not intended. |

### Derivative and normalization safeguards

If a later experiment uses differences, define them as coordinate changes between adjacent valid frames, not as physical velocity by default. At the reported 25 FPS, the nominal interval is 0.04 seconds, but coordinates are normalized image-landmark values, not calibrated physical positions. Calling a change “per second” would additionally assume the declared frame interval is an adequate sampling clock and that normalization is stable. A safer initial feature name is **first difference per frame**.

For each modality, a pair is eligible only when both endpoints have that modality present and valid normalization. Do not subtract zero-filled missing blocks, bridge a missing span, compute differences across padded frames, or invent an initial derivative. Carry a validity indicator for undefined differences. Second differences would require three consecutive valid frames. These are design requirements for a future implementation, not changes made here.

## Recommended next experiment: 6G.1

After the separate Experiment 6F run has finished, compare **A: existing positions** against **B: positions plus first differences**. This isolates a small, interpretable representation change and avoids combining it with a new architecture or pooling method.

- **Research question:** Does adding masked, adjacent-frame first differences improve cross-signer classification over positions alone?
- **Hypothesis:** Explicit local changes may help the model identify direction and transitions; this remains untested and may be outweighed by noise or additional parameters.
- **Code changes, only in a future experiment:** Add a separate feature transform and validity handling; adjust input dimensionality as required. Do not change production inference or shared model code while 6F is active.
- **Control:** The corrected 6B mean-pooling configuration (one-layer bidirectional GRU, hidden size 128 per direction, same classifier, optimizer, loss, seeds, and training rules).
- **Evaluation:** Corrected nested LOSO across Signers 1-5. For each outer signer, use the other four as development signers; choose duration through four inner signer-validation splits; fit encoders and any feature statistics only on each relevant training subset; train a fresh final model on all four development signers; evaluate the outer signer only after training. Pair folds and seeds across arms. Do not use Signer 6, Signer 7, or the test partition.
- **Primary metric:** Pooled shared-class accuracy; also report full-class accuracy, active-class macro-F1, fold/signer results, seed results, support, and paired differences. Signers, not clips, are the independent generalization units; five outer signers do not support casual significance claims.
- **Decision rule:** Continue only if gains are reasonably consistent across outer signers and seeds, are not driven by one signer, and diagnostics do not reveal invalid/missingness artifacts. Predeclare any numerical acceptance threshold before training. Replication with more independent signers would still be needed before adopting the representation.
- **Main risks:** Derivative noise, changing normalization anchors, missing-pair bugs, additional input parameters, and confounding from the small class/signer inventory.

## Relationship to Experiment 6F

Experiment 6F studies temporal pooling (masked mean versus masked attention); this investigation studies the input's representation of trajectories. These are distinct questions. The 6F protocol and runner were left untouched, and this report assumes no 6F result ([6F protocol](./exp6f-attention-vs-mean-pooling.md), [6F runner](../scripts/exp6f_attention_vs_mean_evaluation.py)). The recommended 6G.1 control remains the corrected 6B mean-pooling baseline so that the representation comparison has a stable reference.

## Data isolation and verification

- This 6G investigation read source code and existing reports only. It did not enumerate or inspect dataset partition contents, load tensors or checkpoints, run inference, or train a model.
- No Signer 7 or test-partition material was accessed.
- No existing report, source file, 6F checkpoint, output, or running process was modified by 6G. The separate 6F process was left untouched.
- The only deliverables from 6G are this report and [`exp6g_temporal_motion_representation.json`](../reports/exp6g_temporal_motion_representation.json).
- The report's verified facts and proposed experiments are separated above; no performance improvement is claimed.
