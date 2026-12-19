# Experiment 6E — Model Improvement Research and Architecture Roadmap

**Status:** Read-only architecture audit and research plan
**Project task:** 71-class, sentence-level Indian Sign Language classification
**Recommendation:** First run a controlled attention-pooling versus mean-pooling comparison using the corrected nested signer protocol. Do not interpret the existing Signer 6 attention result as proof that attention is inferior or superior.

## Executive findings

- The active research baseline is a 229-input, one-layer bidirectional GRU with 128 hidden units per direction, 256-dimensional frame outputs, and masked mean pooling. The configurable training default is endpoint pooling; the Experiment 3A/6B mean-pooling configuration is explicit, not the config default.
- The code packs variable-length sequences and excludes batch padding from the mean. It does not remove genuine frames with absent hands. Presence flags are embedded in the 229D features, but the separate presence-mask tensor from the collator is not passed to the model.
- Torso centering and scale normalization reduce image translation and body-size variation, but do not canonicalize viewpoint or rotation. Hand depth remains wrist-relative while pose depth has a different origin; missing blocks are zero-filled and must be identified by the indicators, not coordinate values.
- Historical attention pooling scored below mean pooling on the single Signer 6 validation set (30/61 vs. 32/61). This is weak, single-signer evidence. In the corrected 6B nested LOSO evaluation, the pooled shared-class accuracy is 250/1480 (16.89%) and full accuracy is 250/1490 (16.78%), a stronger estimate of generalization to held-out members of Signers 1–5.
- The training metadata summarized in 6C.2 contains 298 clips across 71 classes and five training signers. The signer-coverage histogram is 2 classes with one signer, 6 with two, 9 with three, 13 with four, and 41 with all five. Each observed signer-class cell has one usable recording. This is a material limitation on what can be learned from architecture comparisons.
- The proposed sequence is: test the already implemented attention pool under corrected LOSO; expand signer/class recording diversity; then consider controlled representation, loss, and temporal-encoder ablations. Transformer and graph models should be deferred until data coverage and evaluation breadth improve.

## 1. Scope and evidence labels

This report inspects source code and permitted prior reports/results only. It does not train or run inference, load a model/checkpoint, access feature/prediction arrays, change defaults, or modify existing files. No Signer 7 or test-partition files were opened, enumerated, or analyzed.

Claims are marked as:

- **Verified:** directly visible in source code or present in an existing saved result.
- **Reasoned hypothesis:** plausible explanation or expected trade-off, not established by this project's experiments.
- **Proposal:** a future study design or decision criterion, not an observed result or universal scientific threshold.

## 2. Audit of the current Bi-GRU pipeline

### Input and preprocessing

The input has shape `(T, 229)`. The frame vector is assembled as follows:

| Indices | Values | Verified meaning |
|---|---|---|
| 0–62 | 21 × 3 | Left-hand landmarks |
| 63–125 | 21 × 3 | Right-hand landmarks |
| 126–224 | 33 × 3 | Pose landmarks |
| 225–228 | 4 | `m_left`, `m_right`, `m_pose`, `m_norm` |

The preprocessor uses shoulder midpoint and shoulder distance as the primary 2D torso anchor/scale when valid. Hip, previous-anchor, and frame-center fallbacks exist; these fallback paths mark `m_norm=0`. X/Y are centered and scaled. Pose Z is scaled but not translated; hand Z is also scaled and remains wrist-relative. Missing landmark blocks are zero-filled. Therefore, equal numeric coordinates do not imply equal observation status, and zero must not be used as the missingness test. See [normalization and fallbacks](../scripts/preprocess_isl_csltr.py#L201), [coordinate handling](../scripts/preprocess_isl_csltr.py#L242), and [feature assembly](../scripts/preprocess_isl_csltr.py#L289).

**Verified representation limitation:** the 229D vector preserves ordered joint slots but does not explicitly encode graph edges, per-landmark confidence, or the per-frame normalization-anchor source. A graph model could reshape the ordered coordinates into 75 nodes (21 left hand + 21 right hand + 33 pose), but would need an explicit topology and cross-body/hand edge design.

**Verified descriptive evidence:** the 6C.1 audit found substantial hand absence, higher pooled scalar spread in the 99-channel pose block than in either hand block, and distinct hand/pose depth conventions. Those are measured properties, not proof that pose dominates the classifier or that the representation causes the 6B errors. See the [6C.1 report](./exp6c1-landmark-representation-investigation.md).

### Model and temporal processing

The forward path is:

1. A `229 -> 128` linear projection, LayerNorm, GELU, and an input-projection dropout path.
2. A one-layer, batch-first bidirectional GRU with hidden size 128 in each direction.
3. Packed-sequence processing using true lengths, followed by unpacking.
4. For the active mean-pooling setup, a valid-length mask averages contextual 256D GRU outputs. Padded batch frames are excluded.
5. A dropout and classifier head map the pooled vector to 71 class logits in the current task.

For a one-layer configuration, the GRU's built-in inter-layer dropout is set to zero, and the input-projection dropout expression is also zero; the explicit dropout before/within the classification head remains active. The `TrainingConfig` default is `pooling_strategy="endpoint"` and `dropout=0.2`, while Experiment 3A uses mean pooling and dropout 0.4. These distinctions matter when reproducing a historical run. See the [model](../backend/app/ml/models/gru_classifier.py#L81), [packing and mean pooling](../backend/app/ml/models/gru_classifier.py#L139), [training defaults](../backend/app/ml/training/config.py#L19), and [6C.1 model/config summary](./exp6c1-landmark-representation-investigation.md#L20).

**Bidirectionality:** each valid output can use context from earlier and later frames. This suits offline whole-clip classification, where the full sequence is available. It is not a causal streaming model without a changed encoder.

**Mean pooling:** the pooled values are recurrent contextual states, not raw coordinate averages. Thus mean pooling does not erase every trace of order. However, the final uniform average has no explicit phase or event weighting; short discriminative events may be diluted. That possible loss is a **hypothesis**, not a demonstrated cause of errors.

### Variable lengths, missingness, loss, and checkpointing

- The collator pads feature sequences and creates lengths, a temporal padding mask, and a separate `(B,T,4)` presence-mask tensor. The train/evaluate loops pass only `features` and `lengths` to the model. The four indicators remain available as embedded feature channels, but the separate mask does not gate the GRU input.
- The mean pool uses sequence lengths to exclude padding; valid frames with missing hands still contribute.
- The training loop fits its label encoder on the training dataset labels, uses unweighted `CrossEntropyLoss`, AdamW, and gradient clipping. Standard training selects the checkpoint by validation macro-F1 and early-stops on that score. The corrected 6B protocol instead selects duration from inner signer validation and evaluates the outer signer only after fresh final training.
- Augmentation flags are disabled by default. Spatial jitter is applied only to present modalities in normalization-valid frames; temporal speed scaling copies whole frames in order and does not interpolate coordinates. These safeguards do not establish that either augmentation improves cross-signer results.

Code references: [collator](../backend/app/ml/collate.py#L45), [train label encoder and data loaders](../backend/app/ml/training/train.py#L102), [loss and optimizer](../backend/app/ml/training/train.py#L201), [model inputs and validation selection](../backend/app/ml/training/train.py#L231), [early stopping](../backend/app/ml/training/train.py#L305), [spatial augmentation](../backend/app/ml/augmentation/spatial.py#L71), and [temporal resampling](../backend/app/ml/augmentation/temporal.py#L124).

### Verified findings versus hypotheses

| Statement | Status |
|---|---|
| One-layer Bi-GRU, hidden size 128 per direction, 256D outputs, mean pooling in the active baseline | Verified in model/config and prior experiment records |
| Packed lengths and a valid-frame mean mask exclude padding | Verified in implementation |
| Separate collator presence masks are not passed through the current train/evaluate model call | Verified in call sites |
| Hand blocks are zero-filled when absent; indicators encode presence | Verified in preprocessing |
| Mean pooling may dilute brief events or phase-specific evidence | Hypothesis; no temporal-pooling causal analysis establishes this |
| Pose's greater measured scale or feature count causes it to dominate learning | Hypothesis; no block ablation or contribution analysis establishes this |
| The 6B performance is caused by signer-specific learning, small data, missing landmarks, or the GRU | Not established; 6B evaluates the whole pipeline, not isolated causes |
| High train fit in earlier work proves overfitting to signer identity | Not established; a train/Signer 6 gap is a warning but is confounded by signer and class support |

## 3. Historical evidence relevant to architecture changes

Metrics below are copied from saved experiment reports/results, not recomputed. Experiments 1, 2, 3A, and 4A–4C use the existing Signer 6 validation signer; a single clip changes accuracy by about 1.64 percentage points. The five-seed 5B/5C results are still repeated runs on that same signer, not independent signer replications.

| Saved result | Accuracy | Global 71-class macro-F1 | Active-class macro-F1 | Interpretation limit |
|---|---:|---:|---:|---|
| Exp 1, mean pool, dropout 0.2 | 52.46% (32/61) | 0.3751 | 0.4366 | One validation signer |
| Exp 2, learned attention pool | 49.18% (30/61) | 0.3545 | 0.4126 | One validation signer; attention is not automatically better |
| Exp 3A, mean pool, dropout 0.4 | 52.46% (32/61) | 0.3826 | 0.4454 | One seed in the original comparison |
| Exp 4A, spatial jitter | 52.46% (32/61) | 0.3850 | 0.4481 | Same number correct as 3A; small descriptive F1 difference |
| Exp 4B, temporal speed scaling, seed 42 | 54.10% (33/61) | 0.3920 | 0.4563 | One additional correct clip; single-seed result |
| Exp 4C, combined augmentation | 52.46% (32/61) | 0.3826 | 0.4454 | Its Signer 6 predictions matched 3A exactly |
| Exp 5C baseline, 5 seeds | 54.76% mean (SD 2.20 pp) | 0.4124 mean (SD 0.0215) | 0.4801 mean (SD 0.0250) | Mean of runs on the same validation signer |
| Exp 5B temporal, 5 seeds | 51.48% mean (SD 6.92 pp) | 0.3755 mean (SD 0.0612) | 0.4371 mean (SD 0.0713) | Not a consistent gain over matched 5C baseline |
| Corrected Exp 6B, 25 outer runs | 16.89% pooled shared (250/1480); 16.78% full (250/1490) | — | — | Nested LOSO; stronger cross-signer reference, but only five training signers |

The 4B seed-42 gain is not a stable augmentation conclusion: the matched 5B/5C report has lower five-seed means for temporal augmentation than its baseline. Similarly, the earlier attention result is a reason to run a stronger comparison, not a basis for discarding attention without a corrected cross-signer test. Sources: saved [Exp 1/2/3A/4A–4C JSON results](../reports), [matched multi-seed comparison](./exp5c-matched-multiseed-baseline-report.md#L56), [temporal multi-seed report](./exp5b-multi-seed-robustness-report.md#L42), and [corrected 6B report](./exp6b-corrected-cross-signer-report.md#L335).

### Data limits that constrain conclusions

From the saved 6C.2/6D results: 298 permitted training recordings, 26,775 frames, 71 classes, and Signers 1–5; Signer 6 has 61 validation recordings. Training class signer-coverage counts are 2 classes with one signer, 6 with two, 9 with three, 13 with four, and 41 with all five. Thus 17 classes are represented by **at most three** signers, while 15 are represented by exactly two or three. Every represented signer-class cell has one usable recording.

The 6D executive paragraph says “17 classes have only two or three signers”; that phrase conflicts with its own listed 15 such classes and the 6C.2 histogram. Its later “at most three” wording is consistent. This roadmap uses the structured counts: 15 classes with two or three signers; 17 with at most three, including two one-signer classes. This discrepancy is recorded here without changing the prior report.

These are coverage facts, not proof that imbalance caused the corrected 6B results. With five training signers, nested LOSO offers only five distinct held-out signer identities. Seeds measure optimizer/run sensitivity; they do not create more independent signers. See [6C.2](./exp6c2-signer-class-coverage-investigation.md) and [6D](./exp6d-data-sufficiency-and-collection-strategy.md).

## 4. Architecture comparison

Qualitative implementation and data-risk assessments below are reasoned predictions, not results from SignBridge experiments. CPU feasibility means feasibility for this small dataset/model scale, not a benchmarked runtime guarantee.

| Candidate | Main principle | Strengths | Limitations and data needs | CPU feasibility | Complexity | Fit for this 71-class task | Main scientific risk | Priority |
|---|---|---|---|---|---|---|---|---|
| **Bi-LSTM** | Bidirectional LSTM cell states and gates encode the frame sequence | Familiar drop-in recurrent comparison; cell state may help preserve longer dependencies | More gates/parameters than a same-width GRU (roughly 4 vs. 3 gate transforms); benefit on this dataset is unknown; same limited signer diversity | Feasible, but likely more compute than same-width GRU | Low–medium | Plausible; keep input, pooling, and head matched | Added capacity may overfit without learning a useful longer-term representation | Later, after the pooling test |
| **Temporal convolutional network (TCN)** | 1D convolutions over time, often with dilation and residual blocks | Parallel computation across frames; dilation can provide broad temporal context; local patterns are explicit | Receptive field must cover the sequence; padding/masks and short sequences need careful handling; no direct SignBridge evidence | Likely feasible on CPU at modest widths | Medium | Plausible for ordered landmark sequences | Architecture changes may confound receptive field, normalization, and capacity | Medium |
| **Transformer encoder** | Self-attention relates frame representations, with positional information | Flexible long-range frame interactions; parallel sequence processing | Requires positional encoding and padding masks; quadratic attention cost in sequence length; many trainable interactions relative to 298 clips | A compact encoder is technically runnable; runtime is not the central risk | Medium–high | Possible, but not the first model to test | Overfitting and unstable estimates with very few independent signers | Defer |
| **Landmark graph network** | Spatial message passing on hand/pose joints, optionally followed by temporal graph processing | Encodes local anatomical relations and can separate spatial from temporal structure | Requires verified node order, hand/pose connections, modality masks/confidence handling, and temporal graph design; flattened input alone has no explicit edges | Likely feasible with a compact graph and modest channels | High | Plausible if graph topology and data quality are justified | Graph choices become extra degrees of freedom; may not solve data coverage | Defer until representation and data work |
| **Attention-pooled Bi-GRU** | Learned scalar weights aggregate valid contextual GRU outputs | Existing implementation; a low-scope pooling-only ablation; can emphasize selected frames | Prior Signer 6 attention result is lower than mean; attention weights can be unstable and should be inspected only as diagnostics | Similar recurrent cost plus a small scorer | Low | Strongest immediate controlled candidate | Mistaking one signer’s validation result or attention visualization for generalizable evidence | **First** |

For a TCN with one convolution per dilation level, a typical receptive field is `R = 1 + (k - 1) * sum(d_l)`; blocks with multiple convolutions have a correspondingly larger field. This is a design equation, not a recommended fixed architecture. For a Transformer, self-attention's sequence interaction cost scales quadratically with `T`; current sequence lengths are modest, but sample/signer scarcity remains the stronger concern.

## 5. Cross-signer generalization options

| Approach | Problem addressed and rationale | Drawbacks / sufficiency | Controlled evaluation |
|---|---|---|---|
| **More signer diversity and repeated recordings** | Adds independent motor styles and repeated examples; addresses the clearest dataset-level limitation | Recruitment, consent, annotation, and quality control are substantial. Existing five signers cannot establish population-wide benefit | Collect classes across each new signer, reserve entire signers, and evaluate repeatedly on unseen signers; report signer-level results |
| **Spatial normalization audit** | Torso centering reduces translation/scale differences; rotation/viewpoint and depth conventions remain potential sources of variation | More aggressive canonicalization can remove meaningful direction/location cues; existing metadata cannot establish which variant is better | Change one normalization choice at a time; estimate any learned scaling on training signers only; use corrected nested LOSO |
| **Explicit modality/missingness treatment** | Presence flags distinguish zero-fill from observed coordinates; gating could prevent missing blocks from being treated as ordinary coordinates | A missing hand may itself be informative, and gating can discard useful context; confidence channels are not currently present in this input | Compare unchanged 229D input with one specified mask-aware variant; do not infer missingness from zeros |
| **Temporal augmentation** | May expose the model to signing-speed variation | Existing seed-42 gain is not stable over five seeds; resampling duplicates/drops whole frames and can alter brief events | Keep disabled unless re-evaluated in a matched nested design; never interpolate missing landmarks or reorder frames |
| **Structured feature/landmark dropout** | Could regularize dependence on one articulation or simulate some occlusions | Artificially dropping a semantic hand or pose can change the sign; low data makes robust stochastic training uncertain | Only test a physically plausible, indicator-updated corruption; compare under nested LOSO and audit by presence pattern |
| **Domain generalization / signer disentanglement** | Attempts to reduce signer-specific representations | Signer labels exist, but only five training identities and sparse signer-class cells make disentanglement objectives underdetermined | Defer until more signers; if tested, train on development signers only and evaluate on entirely unseen signer groups |
| **Regularization** | Controls model capacity and may reduce train/validation gap | Higher dropout helped one Signer 6 macro-F1 comparison but did not change accuracy; seed and signer variance remain | Select one regularization parameter at a time inside inner signer splits; never tune on outer folds |
| **Class-balanced loss/sampling** | Could reduce domination by classes with more recordings | Class counts range from 1–5; reweighting singleton classes can amplify label noise and duplicate exposure | Compare unweighted CE with one predeclared fold-local weighting rule; fit weights only on each inner training split |

No augmentation or training default is changed in this read-only report. Any future augmentation must preserve semantic meaning, keep missingness indicators coherent, and avoid fabricating coordinate values for absent landmarks.

## 6. Literature review

These sources establish methods and task context; none proves that its reported model will improve SignBridge. Large-scale continuous sign recognition/translation and isolated/fixed-vocabulary sentence classification are different tasks.

1. **Sepp Hochreiter and Jürgen Schmidhuber, “Long Short-Term Memory,” Neural Computation 9(8), 1997, pp. 1735–1780.** [DOI](https://doi.org/10.1162/neco.1997.9.8.1735). Foundational LSTM memory/gating formulation. Relevant to the Bi-LSTM comparison; it is not sign-language evidence and says nothing about this dataset's data regime.
2. **Kyunghyun Cho et al., “Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,” EMNLP 2014.** [ACL Anthology](https://aclanthology.org/D14-1179/), [DOI](https://doi.org/10.3115/v1/D14-1179). Introduces a gated recurrent encoder-decoder used as a GRU reference. Machine translation differs from landmark sentence classification.
3. **İnci Meliha Baytaş and İpek Erdoğan, “Signer-independent sign language recognition with feature disentanglement,” Turkish Journal of Electrical Engineering and Computer Sciences 32(3), 2024, pp. 420–435.** [DOI](https://doi.org/10.55730/1300-0632.4078). The paper describes a CNN-LSTM/adversarial feature-disentanglement approach evaluated on two Turkish isolated-sign datasets. Relevant to signer invariance; its language, isolated-sign task, and datasets differ substantially from SignBridge.
4. **Shaojie Bai, J. Zico Kolter, and Vladlen Koltun, “An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling,” arXiv:1803.01271, 2018.** [arXiv](https://arxiv.org/abs/1803.01271), [arXiv DOI](https://doi.org/10.48550/arXiv.1803.01271). Evaluates generic temporal convolutions against recurrent models on sequence benchmarks and motivates TCNs. It is not an ISL study and does not establish a TCN advantage here.
5. **Ashish Vaswani et al., “Attention Is All You Need,” NeurIPS 2017.** [arXiv](https://arxiv.org/abs/1706.03762), [arXiv DOI](https://doi.org/10.48550/arXiv.1706.03762). Introduces the Transformer self-attention architecture. Its translation experiments do not establish data sufficiency for this small classifier.
6. **Necati Cihan Camgoz, Oscar Koller, Simon Hadfield, and Richard Bowden, “Sign Language Transformers: Joint End-to-End Sign Language Recognition and Translation,” CVPR 2020, pp. 10023–10033.** [CVF paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Camgoz_Sign_Language_Transformers_Joint_End-to-End_Sign_Language_Recognition_and_Translation_CVPR_2020_paper.html), [DOI](https://doi.org/10.1109/CVPR42600.2020.01004). Combines continuous sign recognition and translation with a Transformer/CTC formulation on PHOENIX14T. It is continuous sequence-to-sequence work, not a direct 71-class comparison.
7. **Cleison Correia de Amorim, David Macêdo, and Cleber Zanchettin, “Spatial-Temporal Graph Convolutional Networks for Sign Language Recognition,” ICANN 2019, Lecture Notes in Computer Science, pp. 646–657.** [DOI](https://doi.org/10.1007/978-3-030-30493-5_59). Applies spatial-temporal graph convolution to sign-language recognition. The record verifies the publication/title; transfer of its graph design to this feature layout and small split remains untested.
8. **Maria Parelli, Katerina Papadimitriou, Gerasimos Potamianos, Georgios Pavlakos, and Petros A. Maragos, “Spatio-Temporal Graph Convolutional Networks for Continuous Sign Language Recognition,” ICASSP 2022, pp. 8457–8461.** [DOI](https://doi.org/10.1109/icassp43922.2022.9746971). Studies graph convolution for continuous SLR. Continuous recognition and its data conditions differ from fixed-vocabulary sentence classification.
9. **Sijie Yan, Yuanjun Xiong, and Dahua Lin, “Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition,” AAAI 2018, 32(1).** [AAAI DOI](https://doi.org/10.1609/aaai.v32i1.12328). Establishes a general skeleton-action graph convolution approach. It is not a sign-language result; its relevance is the graph construction pattern, not a performance claim for ISL.
10. **Abhinav Joshi et al., “iSign: A Benchmark for Indian Sign Language Processing,” Findings of ACL 2024, pp. 10827–10844.** [ACL Anthology](https://aclanthology.org/2024.findings-acl.643/), [DOI](https://doi.org/10.18653/v1/2024.findings-acl.643). Provides ISL benchmarks spanning pose/video and text-related tasks. Its breadth and task definitions differ from this 71-class tensor classifier.
11. **Abhinav Joshi, Susmit Agrawal, and Ashutosh Modi, “ISLTranslate: Dataset for Translating Indian Sign Language,” arXiv:2307.05440, 2023; preprint notes acceptance at ACL 2023 Findings.** [arXiv](https://arxiv.org/abs/2307.05440), [arXiv DOI](https://doi.org/10.48550/arXiv.2307.05440). Introduces a continuous ISL-English translation dataset. Translation is not the current classification target; it is relevant to future resource expansion, not as direct model evidence.
12. **Amanda Duarte et al., “How2Sign: A Large-Scale Multimodal Dataset for Continuous American Sign Language,” CVPR 2021, pp. 2735–2744.** [CVF paper](https://openaccess.thecvf.com/content/CVPR2021/html/Duarte_How2Sign_A_Large-Scale_Multimodal_Dataset_for_Continuous_American_Sign_Language_CVPR_2021_paper.html). Documents the value of multimodal/multiview continuous-sign resources. It is ASL and is not directly interchangeable with ISL-CSLTR.

Bibliographic title, author, venue/year, and DOI/URL were cross-checked against the linked official ACL/CVF/arXiv or DOI metadata records. Where a publisher landing page was inaccessible, the stable DOI and independent publication metadata were used; no unverified performance result is repeated here.

## 7. Proposed experiment roadmap

All experiment IDs and acceptance thresholds below are **proposals**, not empirical findings. Do not run these during this 6E read-only phase.

| ID | Question / hypothesis | Changes and data | Cost | Evaluation / primary metric | Main risk and decision |
|---|---|---|---|---|---|
| **6E.1** | Does learned temporal attention pooling improve cross-signer performance over mean pooling when all else is held fixed? | Expose the existing pooling choice in the corrected evaluation runner; use the existing 229D inputs and Signers 1–5 | Medium–high: up to 100 inner + 25 outer fits for the attention arm; reuse saved mean results only after exact config/protocol match | Corrected nested LOSO; paired outer-signer mean shared-class accuracy difference, with per-signer results and full accuracy | Small n of signers; proceed only on a consistent, predeclared gain; otherwise retain mean |
| **6E.2** | Do added signers and repeat recordings improve the evidence base? | Recruit additional consented signers; collect several classes and repeats per signer; no architecture change | High collection/annotation cost; model cost later | Keep all evaluation signers unseen; repeated independent signer-level evaluation, class coverage and shared accuracy | Collection bias and uneven class difficulty; expand only with documented protocol/QC |
| **6E.3** | Does one input-block normalization or mask-aware representation improve robustness? | One controlled variant at a time; future changes may touch preprocessing and model input path; use only approved training/validation metadata/tensors | Medium–high; each variant requires nested evaluation and possibly tensor regeneration | Corrected nested LOSO; same folds/seeds; shared accuracy plus per-signer and presence-pattern diagnostics | Normalization can remove meaningful spatial cues; reject unless improvement is stable and integrity checks pass |
| **6E.4** | Does a predeclared class-balanced loss help sparse classes without harming common classes? | Add one fold-local weighting option; compute weights only from each training subset; current 298 clips | Medium; one matched nested variant | Corrected nested LOSO; shared accuracy plus per-class recall/F1 with support reported | Singleton over-weighting and noisy class metrics; reject if aggregate gain is driven by unsupported classes |
| **6E.5** | Does a modest TCN encode useful temporal patterns more efficiently than recurrence? | Add a separate temporal-convolution model; keep features, pooling/readout, loss, seeds and stopping protocol controlled | Medium–high on CPU; implementation and tuning complexity above 6E.1 | Corrected nested LOSO after coverage review; paired per-signer shared accuracy | Receptive-field and capacity confounds; require one frozen TCN design before evaluation |
| **6E.6** | Do explicit joint edges improve representation over a flattened input? | Build and validate a 75-node graph, including hand/pose links and modality-missingness handling | High; likely requires preprocessing/model changes | Corrected nested LOSO, with no outer-signer tuning; compare to the same-feature baseline | Edge design is a new inductive bias and can overfit; defer until more signer data |
| **6E.7** | Can a compact Transformer model long-range frame interactions on this task? | Separate compact encoder with positional encoding, true padding masks, and parameter budget documented | High relative to current baseline; CPU feasible only with a small design, not benchmarked | Corrected nested LOSO with architecture frozen before outer evaluation | Very low independent-signer sample count and overfitting; defer until data and simpler controls justify it |
| **6E.8** | Does a Bi-LSTM provide useful memory relative to the GRU? | Swap recurrent cell only; match hidden size, input projection, readout, dropout, seed and protocol | Medium; likely higher recurrent cost than same-width GRU | Corrected nested LOSO; paired per-signer shared accuracy | Added capacity can be mistaken for cell benefit; test only after pooling baseline |

## 8. Recommended next experiment: 6E.1

**Question:** With the 229D input, Bi-GRU, classifier head, loss, seeds, and training procedure fixed, does learned attention pooling improve performance over masked mean pooling on held-out training signers?

**Why first:** The current model already implements attention pooling, so this is a narrow ablation rather than a new architecture. Historical Signer 6 evidence does not favor attention, while 6B establishes a low corrected cross-signer baseline. Re-running the comparison under the corrected protocol directly tests whether the single-signer observation transfers to signer-held-out folds before adding model complexity.

**Future code/artifacts:** No changes are made now. A future study may need to expose `pooling_strategy` in `scripts/exp6b_corrected_loso_evaluation.py` (the model already accepts it), write new results to new 6E-specific JSON/report paths, and leave all existing 6B outputs untouched.

**Baseline and controls:** Use the corrected 6B mean-pooling run as baseline only if its model/training configuration, folds, and seeds are confirmed identical. Otherwise rerun both pooling arms as paired arms. Keep every other hyperparameter and data filter identical; fit encoders within each inner training split; exclude inner validation labels absent from that encoder; select inner epochs independently; take the median; train fresh outer models for that duration.

**Evaluation:** Five outer signer folds across the same five seeds; outer signers are never used for inner selection or duration. Primary metric: mean of the five per-signer shared-class accuracy differences, first averaging seeds within signer. Also report pooled shared and full accuracy, per-signer metrics, macro-F1 where the closed-set class definition is valid, and class coverage. Treat the five signers—not the 25 seed-fold runs—as the independent generalization units. No test partition is used.

**Proposed continuation rule:** Continue investigating attention only if the paired shared-accuracy difference is positive for at least four of five outer signers and the across-signer mean gain is at least 2 absolute percentage points; treat this 2-point value as a project screening threshold, not a scientific law. Report uncertainty and per-signer outcomes; even a pass is preliminary and needs confirmation on newly recruited unseen signers. A failure means retain mean pooling and prioritize data coverage rather than interpreting the result as proof that attention can never help.

## 9. Scientific limitations and verification summary

- Existing validation evidence comes from one signer. Corrected 6B improves protocol validity but has five outer signer identities and sparse per-class support.
- Existing recognition results are not an architecture-only comparison unless the experimental variable is isolated. Prior results do not prove causal benefits of dropout, augmentation, attention, or normalization.
- Literature methods have different signing languages, modalities, vocabulary/task definitions, dataset sizes, and evaluation protocols. No paper's accuracy is transferred to SignBridge.
- No empirical accuracy estimates are made for untested architectures.
- New signer diversity, recording quality, and repeated class coverage are prerequisites for stronger claims; additional data does not guarantee improvement.
- The 6D phrase discrepancy is preserved and disclosed; no earlier report was modified.

| Verification category | Status |
|---|---|
| Existing model/data/training descriptions checked against source | **PASS** |
| Prior experiment metrics checked against saved reports/results | **PASS** |
| Corrected 6B pooled metrics checked against saved JSON | **PASS** |
| Literature titles/authors/publication metadata/links checked against linked records | **PASS** |
| Unsupported accuracy prediction avoided; all proposed thresholds labeled | **PASS** |
| Signer 7/test files, models/checkpoints, tensors/predictions accessed; training/inference run | **PASS — none accessed or run** |
| Existing project files changed | **PASS — none changed** |
| 6D narrative coverage-count discrepancy disclosed | **PASS** |

The machine-readable evidence, comparison, citations, roadmap, and verification state are in [the Experiment 6E JSON report](../reports/exp6e_model_improvement_roadmap.json).
