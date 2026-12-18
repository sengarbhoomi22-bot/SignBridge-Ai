# SignBridge AI — Experiment 6A: Data, Class Separability and Model Diagnostics

**Date:** 2026-12-18  
**Status:** Completed (read-only diagnostic)  
**Training data used:** Signers 1–5 (298 usable clips)  
**Validation data used:** Signer 6 (61 usable clips)  
**Signer 7 / test partition:** Not accessed, enumerated, loaded, inspected or evaluated.  
**Models trained or modified:** None.

## 1. Scope, data isolation and reused artifacts

This is a descriptive diagnostic. It does not train, fine-tune or modify a model. It does not change original tensors, labels, checkpoints, source code or existing reports.

Only `data/processed/isl_csltr_tensors_v2/train` and `data/processed/isl_csltr_tensors_v2/validation` were read. The analysis reused the existing class-coverage report, Experiment 5A persistent-error input analysis, Experiment 5B multi-seed results, Experiment 5C matched comparison and Experiment 1/2/3A reports. Experiment 3A and 4B metrics are quoted from saved artifacts; they were not recomputed by training.

Reused source artifacts:
- `docs/isl-csltr-inspection-report.md`
- `docs/class-coverage-audit.md`
- `docs/class-wise-error-analysis.md`
- `docs/persistent-error-input-analysis.md`
- `docs/dropout-regularization-experiment-report.md`
- `docs/attention-pooling-experiment-results.md`
- `docs/exp5b-multi-seed-robustness-report.md`
- `docs/exp5c-matched-multiseed-baseline-report.md`
- `reports/class_coverage_summary.json`
- `reports/persistent_error_input_analysis.json`
- `reports/exp5b_multi_seed_results.json`
- `reports/exp5c_matched_multiseed_results.json`
- `reports/attention_pooling_experiment_results.json`

## 2. Dataset coverage and quality (measured)

The 71-class vocabulary is covered by the training split, but each class has only 1–5 usable clips.

- Training usable clips: **298**; classes: **71**.
- Validation usable clips: **61**; classes: **61**; validation samples per active class: **1**.
- Training support per class: min **1**, max **5**, mean **4.20**, median **5.0**.
- Classes absent from validation: **10**; absent from training: **0**.
- Validation clips per active class: all **61 active classes have 1 clip**; **10 classes have 0 clips**.

### Training support histogram

| Training clips for class | Number of classes | Share of classes | Training clips used |
|---:|---:|---:|---:|
| 1 | 2 | 2.8% | 2 |
| 2 | 6 | 8.5% | 12 |
| 3 | 9 | 12.7% | 27 |
| 4 | 13 | 18.3% | 52 |
| 5 | 41 | 57.7% | 205 |

Total: **298 training clips across 71 classes**.

### Classes absent from validation

`are you hiding something`, `how are things`, `i am in dilemma what to do`, `i am sitting in the class`, `i like you i love you`, `i was stopped by some one`, `we are all with you`, `what have you planned for your career`, `which collegeschool are you from`, `you do anything, i do not care`.

These 10 classes have training examples but no Signer 6 clip. Therefore the 71-class validation macro-F1 has a structural missing-class penalty even before errors: 10 classes cannot be recalled.

### QC and consistency checks

| Split | Raw `.npz` files | Usable | Excluded | Exclusion reasons (non-exclusive counts) |
|---|---:|---:|---:|---|
| train | 317 | 298 | 19 | qc_pass_false=19, suitability_for_training_false=19 |
| validation | 66 | 61 | 5 | qc_pass_false=5 |

- Duplicate usable clip IDs: **0**.
- Usable clips with conflicting sentence labels: **0**.
- Duplicate `(video, sentence)` pairs: **0**.
- Videos associated with multiple sentence labels in usable train/validation metadata: **0**.
- Labels differing only by case or whitespace: **0**.
- Existing class-coverage JSON train/validation counts match the indexed dataset counts: **True**.
- Documented source-archive anomalies (from the dataset inspection report): 687 MP4 videos physically present versus 700 stated; 97 sentence frame directories versus 101 indexed sentence/gloss categories; 13 omitted videos. These are not label conflicts inside the current processed usable train/validation split.

QC filtering removes unavailable or low-quality clips. It does not create more signer or class coverage. No duplicate clip IDs or usable label conflicts were detected; video-level duplicate checks use the video identifiers available in metadata (available).

### Sequence lengths

| Split | Clips | Min frames | Median | Mean | Max |
|---|---:|---:|---:|---:|---:|
| train | 298 | 50 | 89.0 | 89.8 | 160 |
| validation | 61 | 62 | 98.0 | 98.2 | 146 |

**Interpretation (measured):** With 298 clips and 71 classes, the average class has 4.2 clips from five signers. Two classes have one clip and six have two. This is a very small-support closed-set problem. Each clip must simultaneously teach the sign pattern and help separate it from 70 other classes. A single signer-specific variation can dominate a class centroid or decision boundary.

## 3. Feature representation audit (measured)

Features are 229-dimensional: left hand 0–62 (63), right hand 63–125 (63), pose 126–224 (99), indicators 225–228 (four). Coordinates are torso-centered normalized values; no physical units are assigned here.

Summary statistics use only frames where the articulator indicator is active and normalization validity is active. Missingness is determined from indicators, not from zero coordinates.

### Indicator and missingness checks

| Split | Left hand mean ratio | Right hand mean ratio | Pose mean ratio | Norm-valid mean ratio | Samples with absent left/right/pose/norm |
|---|---:|---:|---:|---:|---|
| train | 0.4582 | 0.5493 | 1.0000 | 1.0000 | left_hand=19, right_hand=0, pose=0, norm_valid=0 |
| validation | 0.3737 | 0.6486 | 1.0000 | 1.0000 | left_hand=7, right_hand=0, pose=0, norm_valid=0 |

### Coordinate ranges and constant dimensions

| Split / block | Valid frames | Min present coord | Max present coord | Mean coordinate | Mean dim std | Zero-variance dims | Present but norm-invalid frames | Missing frames exactly zero-filled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train / left_hand | 11163 | -2.8907 | 3.2950 | 0.2316 | 0.4222 | 0 | 0 | 1.0000 |
| train / right_hand | 15083 | -2.8651 | 3.2097 | -0.1073 | 0.3964 | 0 | 0 | 1.0000 |
| train / pose | 26775 | -7.5055 | 10.1460 | -0.1555 | 0.5370 | 0 | 0 | n/a |
| validation / left_hand | 2272 | -2.3316 | 3.3432 | 0.5214 | 0.5973 | 0 | 0 | 1.0000 |
| validation / right_hand | 3921 | -2.3780 | 3.1262 | -0.1092 | 0.5046 | 0 | 0 | 1.0000 |
| validation / pose | 5993 | -7.1828 | 9.4114 | -0.0622 | 0.3949 | 0 | 0 | n/a |

### Frame-to-frame variation (mean within-clip displacement per sqrt(dimension))

| Split | Left hand mean / median | Right hand mean / median | Pose mean / median |
|---|---:|---:|---:|
| train | 0.0630 / 0.0481 | 0.0597 / 0.0526 | 0.1067 / 0.1066 |
| validation | 0.0859 / 0.0720 | 0.0819 / 0.0648 | 0.1135 / 0.1118 |

### Redundancy and constant features

- Constant dimensions in the 229-dim training clip summary: **2** (indices: `[227, 228]`).
- Constant frame-level coordinate dimensions in training: left **0**, right **0**, pose **0**.
- Highly correlated training-summary dimension pairs: **399** pairs with |r| ≥ 0.99 and **961** pairs with |r| ≥ 0.95 out of **25651** pairs.
- PCA on standardized training clip summaries: **11** components explain 90% of variance; **16** explain 95%; **29** explain 99%.

**Interpretation (measured):** The pose and normalization indicators are constant 1.0 in every training and validation clip (summary dimensions 227 and 228), so those two dimensions add no sample separation. Left and right hand indicators vary and carry real missingness information. No coordinate dimension has zero training variance at frame level, but the clip summaries contain many highly correlated pairs and only a few PCA components capture most variance. The representation still varies over time and across clips, but the raw 229 dimensions are not equally informative.

## 4. Class separability (exploratory, training-fitted)

A 229-dim clip summary was built for every permitted clip: mean present + norm-valid coordinates for left, right and pose, plus four mean presence indicators. Standardization mean/std, PCA, centroids and nearest-neighbour references were fitted on **training data only**. Validation was transformed with those training statistics. Validation labels were used only to score the exploratory feature baselines.

| Quantity | Value |
|---|---:|
| Within-class mean pairwise distance (standardized) | 18.8508 |
| Between-class centroid mean distance (standardized) | 12.4597 |
| Between/within ratio | 0.6610 |
| Mean training silhouette (Euclidean) | -0.2605 |
| Training leave-one-out nearest-centroid accuracy | 0.0878 (26/296) |
| Training leave-one-out 1-NN accuracy | 0.0604 (18/298) |
| Validation nearest-centroid accuracy (centroids from all train clips) | 0.2951 (18/61) |
| Validation 1-NN accuracy (train reference clips) | 0.2787 (17/61) |

Reference model results from saved artifacts (not recomputed): Experiment 3A seed 42 = 52.46% accuracy, macro-F1 0.3826; Experiment 5C five-seed baseline = 54.76% ± 2.20% accuracy; Experiment 4B five-seed temporal = 51.48% ± 6.92%.

Top numerical class-centroid cosine-similarity pairs (training only):

| Class A | Class B | Cosine similarity |
|---|---|---:|
| `i am crying` | `i am feeling cold` | 0.8760 |
| `i do not like it` | `try to understand` | 0.8717 |
| `can i help you` | `do me a favour` | 0.8581 |
| `i am very happy` | `i promise` | 0.8457 |
| `do not make me angry` | `why are you angry` | 0.8381 |
| `do me a favour` | `i am very happy` | 0.8239 |
| `he is on the way` | `speak softly` | 0.8107 |
| `i am feeling cold` | `i got hurt` | 0.8069 |
| `he is on the way` | `you are good` | 0.7960 |
| `do me a favour` | `i promise` | 0.7882 |

**Important:** These are numerical similarity values in a clipped mean-feature space. They do not establish that two sentences have similar meaning or similar sign language. With only 1–5 clips per class, class centroids are unstable and within-class variation includes signer style and clip execution.

**Interpretation (measured):** The simple clip-summary feature space shows weak class separation. Training leave-one-out nearest-centroid accuracy is 8.78% and 1-NN is 6.04%; on validation, nearest-centroid from training centroids reaches 29.51% and 1-NN reaches 27.87%. Leave-one-out class centroids use only 1–4 clips and are noisy; validation centroids use all training clips, so the training and validation reference figures are not directly comparable. The learned five-seed baseline mean is 54.76%. Landmarks contain some class information, but a simple clip-mean summary separates classes only weakly. The GRU adds sequence modelling, yet many errors remain. No causal claim is made.

## 5. Model architecture audit

- Architecture: **1-layer bidirectional GRU**, input **229**, hidden **128** per direction, dropout **0.4**, pooling **mean**, output classes **71**.
- Total parameters: **270,151**; trainable: **270,151**.
- Parameter breakdown: input_proj=29,696, gru=198,144, classifier=42,311.
- Parameter storage (FP32): **1,080,604 bytes**; saved Exp3A checkpoint file: **3,283,565 bytes**.
- Forward path: Input features (B, T, 229) -> Linear(229->128) + LayerNorm(128) + GELU + Dropout(0.0 for one layer) -> pack_padded_sequence -> bidirectional GRU (hidden 128 each direction, output 256) -> Mask-aware mean over valid GRU outputs -> 256-dimensional sequence embedding -> Dropout(0.4) -> Linear(256->128) + LayerNorm(128) + GELU + Dropout(0.4) -> Linear(128->71).
- Sequence masking: `pack_padded_sequence` removes padding from GRU computation. Mean pooling uses a valid-timestep mask and divides by sequence length, so padded frames do not enter the average.

### Strengths

- Correctly handles variable-length sequences and padding.
- The bidirectional GRU sees both past and future context at each valid timestep.
- Mean pooling removes endpoint sensitivity: Experiment 2 reports endpoint accuracy 4.92% versus mean-pooling accuracy 52.46% (Experiment 1). Mean pooling is therefore essential relative to endpoint pooling.
- The model is small: 270,151 parameters. CPU training for five seeds took roughly 218–300 seconds per run in Experiment 5C.

### Limitations

- Mean pooling averages all valid GRU states with equal weight. It compresses order and timing into a single 256-dimensional vector; late, early and high-motion frames have no explicit prioritisation after the recurrent layer.
- Dropout is applied in the classification head; with one GRU layer, internal recurrent dropout and input-projection dropout are zero.
- The model has no explicit body-part separation in the classifier input or spatial graph encoding; all 229 features enter one projection.
- Training data has only 1–5 clips per class and five signers. The model can fit signer-specific motion patterns.

### Future directions (conceptual only, not implemented)

- **Attention pooling:** Could weight informative frames instead of uniform averaging. Experiment 2 already tested learned additive temporal attention and got 49.18% accuracy / 0.3545 macro-F1, below mean pooling 52.46% / 0.3751. This is evidence that attention is not automatically better in this low-data setting.
- **Temporal convolution:** Could model local motion patterns with fewer recurrent steps and parallel computation. It still needs enough signer-diverse examples to learn motion primitives; no evidence here shows it would fix the current errors.
- **Transformer encoder:** Could model long-range frame dependencies and use attention. It has more capacity and typically needs more data; with 1–5 clips per class, overfitting risk is high. It is not justified simply because it is newer.
- **Landmark-based spatial encoding:** Could encode hand/pose geometry explicitly instead of flattening coordinates. This is plausible because landmarks are structured, but current evidence does not separate spatial representation limits from data limits.
- **Hand and pose feature separation:** Could use separate branches for hands and pose, then combine. This is conceptually aligned with the indicator structure, but the audit shows pose is always present and hand presence varies; benefit is unproven.
- **Hierarchical sentence classification:** Could predict gloss/word components or groups before sentences. This might help share evidence across 71 sentences, but it requires reliable word-level labels, which are not present in this processed sentence dataset.

No more complex architecture is justified by the current evidence alone. The strongest measured limits are data coverage, single-signer validation and weak support per class.

## 6. Error analysis integration

- Experiment 5A persistent errors across four configurations: **26**.
- Experiment 5B temporal runs wrong in all five seeds: **17**.
- Experiment 5C clips wrong in all five seeds in both baseline and temporal configurations: **17**.
- Experiment 5B and 5C persistent sets are identical: **True**.
- All 17 consistently wrong clips are inside the 26 Experiment 5A persistent errors: **17/17**.

The 17 clips wrong in all 10 runs (5 baseline seeds + 5 temporal seeds) are:

| Clip ID | True class | Train support | Seq frames | Most common wrong prediction (out of 10) | Unique wrong classes (10 runs) |
|---|---|---:|---:|---|---:|
| `agree_4` | `i do not agree` | 5 | 110 | `it does not make any difference to me` (6/10) | 3 |
| `angry_4` | `why are you angry` | 5 | 99 | `try to understand` (5/10) | 3 |
| `become_4` | `what do you want to become` | 5 | 92 | `i somehow got to know about it` (8/10) | 2 |
| `crying_4` | `why are you crying` | 5 | 91 | `it does not make any difference to me` (4/10) | 7 |
| `dare_4` | `how dare you` | 5 | 79 | `This place is beautiful` (3/10) | 5 |
| `disappointed_4` | `why are you disappointed` | 5 | 99 | `i somehow got to know about it` (9/10) | 2 |
| `enjoy_2` | `i enjoyed a lot` | 5 | 83 | `This place is beautiful` (5/10) | 4 |
| `fine_thank_4` | `i am fine. thank you sir` | 5 | 102 | `it does not make any difference to me` (5/10) | 5 |
| `friend_3` | `he she is my friend` | 3 | 76 | `do me a favour` (5/10) | 5 |
| `happen` | `what happened` | 3 | 94 | `i am fine. thank you sir` (5/10) | 4 |
| `help_4` | `can i help you` | 5 | 92 | `i do not mean it` (6/10) | 2 |
| `pour_4` | `pour some more water into the glass` | 5 | 92 | `i am fine. thank you sir` (6/10) | 3 |
| `serve_4` | `serve the food` | 4 | 125 | `i promise` (4/10) | 4 |
| `softly_4` | `speak softly` | 4 | 84 | `you can do it` (4/10) | 3 |
| `tell_him_3` | `what did you tell him` | 3 | 106 | `you can do it` (10/10) | 1 |
| `tired_4` | `i am tired` | 5 | 74 | `i am feeling bored` (8/10) | 3 |
| `train_4` | `he came by train` | 5 | 106 | `which collegeschool are you from` (5/10) | 3 |

### Repeated prediction bias (descriptive)

Across all 61 validation clips and 10 model runs (610 predictions), the largest positive excess of predicted count over a perfect 10-per-active-class expectation is:

| Predicted class | Predicted count / 610 | Expected if perfect | Excess |
|---|---:|---:|---:|
| `you can do it` | 40 | 10 | +30 |
| `it does not make any difference to me` | 36 | 10 | +26 |
| `i somehow got to know about it` | 27 | 10 | +17 |
| `which collegeschool are you from` | 14 | 0 | +14 |
| `i do not mean it` | 23 | 10 | +13 |
| `try to understand` | 23 | 10 | +13 |
| `i promise` | 22 | 10 | +12 |
| `i am feeling bored` | 21 | 10 | +11 |
| `you are good` | 19 | 10 | +9 |
| `do not make me angry` | 17 | 10 | +7 |

Top wrong targets specifically on the 17 consistently wrong clips (170 wrong predictions = 17 clips × 10 runs):

| Wrong target class | Count / 170 |
|---|---:|
| `it does not make any difference to me` | 23 |
| `i somehow got to know about it` | 17 |
| `you can do it` | 15 |
| `i am fine. thank you sir` | 11 |
| `i am feeling bored` | 10 |
| `i promise` | 10 |
| `This place is beautiful` | 10 |
| `which collegeschool are you from` | 9 |
| `i do not mean it` | 8 |
| `try to understand` | 7 |

### Training support and error rate across 10 runs

| Train support of true class | Active validation classes | Consistently wrong in all 10 runs | Share of group consistently wrong | Error rate over 10 runs |
|---:|---:|---:|---:|---:|
| 2 | 4 | 0 | 0.000 | 0.500 |
| 3 | 6 | 3 | 0.500 | 0.817 |
| 4 | 11 | 2 | 0.182 | 0.300 |
| 5 | 40 | 12 | 0.300 | 0.460 |

Descriptive Pearson correlation between training support and persistent-error indicator: **0.070**; between training support and 10-run error rate: **-0.117**. These correlations are descriptive only; support ranges only 2–5 among active validation classes and each class has one validation clip.

### Sequence length, presence and stability: 17 persistent vs remaining 44

| Quantity | Persistent 17 (median / mean) | Remaining 44 (median / mean) |
|---|---:|---:|
| Sequence length (frames) | 92.0 / 94.4 | 100.0 / 99.8 |
| left_ratio | 0.494 / 0.4828 | 0.327 / 0.3315 |
| right_ratio | 0.643 / 0.6459 | 0.661 / 0.6497 |
| both_hands_ratio | 0.348 / 0.3507 | 0.264 / 0.2491 |
| neither_hand_ratio | 0.245 / 0.2219 | 0.243 / 0.2680 |
| Reused 5A left-hand frame displacement (mean) | 0.1349 (n=14) | 0.1468 (n=34) |
| Reused 5A right-hand frame displacement (mean) | 0.1378 (n=17) | 0.1340 (n=44) |
| Reused 5A pose frame displacement (mean) | 0.1652 (n=17) | 0.1521 (n=44) |

**Interpretation (measured):** The 17 persistently wrong clips are not explained by low sequence length or missing landmarks alone; the descriptive statistics above show whether group differences are small or large, and the overlap across baseline and temporal runs shows the difficulty is shared by both configurations. Repeated wrong targets indicate class-level bias, while persistent errors occur in both lower- and higher-support classes, so low training support alone does not explain them. These are associations in a single-signer, one-clip-per-class validation set.

## 7. Scientific limitations

- Only 298 usable training clips cover 71 sentence categories: mean 4.20 clips per class, range 1–5.
- Only five signers contribute training data (Signers 1–5). Signer-specific variation can dominate a small class sample.
- Validation uses a single signer (Signer 6) and only 61 clips: one clip per active class, 10 classes absent.
- Accuracy steps by about 1.64 percentage points per validation clip; small metric differences are unstable.
- Seed sensitivity is high in prior multi-seed experiments: baseline five-seed accuracy std 2.20 pp; temporal std 6.92 pp; paired seed differences range from +1.64 to −16.40 pp.
- Training support is low for every class (1–5 clips, mean 4.20). Persistent errors occur in classes with 3–5 clips as well as lower-support classes, and the descriptive support-error correlation is weak (-0.117) in this small validation set.
- The 229-dimensional summary and feature audit are exploratory. Numeric feature similarity does not establish semantic sentence similarity.
- This is a closed-set classifier over 71 sentence categories. It cannot reject an unseen sentence class or represent open-set input without additional design.
- Signer 7 remains sealed, so no conclusion about final test generalization is possible from this experiment.
- Diagnostic comparisons are descriptive and post-hoc; no statistical significance or causal claim is made.

### What can be concluded from current evidence

- The 71-class task has very small training support per class and a single-signer validation set with one clip per active class.
- The present 229-dim feature representation contains signal, but simple feature-space separation is weak and the learned model makes persistent errors across seeds and configurations.
- Temporal augmentation is not a reliable improvement: the matched five-seed mean difference is negative on accuracy and macro-F1.
- More complex architectures or additional augmentations are not supported as the next priority by the current evidence.

### What requires additional data or experiments

- Whether errors decrease with more signer-diverse training clips per class.
- Whether the 17 persistent errors are signer-specific execution differences, class ambiguity or model-capacity issues.
- Whether a richer architecture helps after coverage is improved.
- Generalization to an unseen signer beyond Signer 6. Signer 7 remains sealed.

## 8. Ranked recommendations (by evidence strength)

1. **Increase signer-diverse training data and class support before adding model complexity or augmentation.** — Evidence strength: **Strong for the limitation; prospective for the fix**. Strong: measured 298 clips / 71 classes, 1–5 clips per class, five training signers, single-signer validation, and negative mean temporal-augmentation effect across five matched seeds. The expected benefit of adding data is a reasoned recommendation, not yet measured.
2. **Build a stronger validation estimate using Signers 1–5 (for example, leave-one-signer-out diagnostics) without opening Signer 7.** — Evidence strength: **Strong for evaluation limitation**. Strong: current validation has only 61 Signer 6 clips and one clip per active class; one clip changes accuracy by 1.64 percentage points. A signer-held-out diagnostic can estimate variation without touching the sealed test signer.
3. **Audit and target the persistent error classes with matched examples and error analysis before changing the classifier.** — Evidence strength: **Moderate**. 17 clips fail in all 10 runs across baseline and temporal configurations and 21 other clips show mixed/partial changes. The repeated wrong targets are measurable, but the causes are not identified.
4. **Improve feature input efficiency: remove or compress constant/redundant dimensions and treat hand/pose blocks explicitly.** — Evidence strength: **Moderate for representation redundancy; weak for performance gain**. Measured constant dimensions and high correlations exist, and left/right hand presence varies. A performance benefit from compacting or separating features has not been tested.
5. **Try a lightweight temporal architecture change only after data coverage improves.** — Evidence strength: **Weak**. Mean pooling may suppress ordering, but learned attention was worse than mean pooling in Experiment 2. Temporal convolution or Transformer changes are plausible research options, not evidence-backed fixes yet.

### Direct answers to the required questions

**1. What is the most serious dataset limitation?** The combination of very small training support per class (298 clips for 71 classes; min 1, max 5, mean 4.20) and a single-signer validation set (61 clips, one clip per active class). This limits both learning and reliable measurement. Ten of 71 classes have zero validation support.

**2. Are 71 classes adequately supported?** No. Two classes have 1 training clip, 6 have 2, 9 have 3, 13 have 4, and 41 have 5. Validation has only one clip for each of 61 active classes and no clip for 10 classes. This is not enough to estimate stable per-class performance for 71 classes.

**3. Is the current 229-dimensional landmark representation informative enough?** It contains usable signal but is not clearly sufficient for reliable 71-class separation. In the training-fitted exploratory clip-summary space, validation nearest-centroid accuracy is 29.51% and 1-NN is 27.87%; training silhouette is -0.260 and between/within centroid distance ratio is 0.661. The learned baseline reaches 54.76% mean validation accuracy across five seeds, so sequence modelling extracts more information than simple clip means. The audit also finds constant or redundant dimensions, and missing hands are common. Evidence does not show that raw landmark representation alone is the bottleneck.

**4. Does mean pooling present a plausible architectural limitation?** Yes, as a plausible limitation on temporal order, but the evidence does not show it is the main bottleneck. Mean pooling averages all valid GRU states with equal weight and compresses order/timing into a 256-dim vector. Experiment 2 learned temporal attention scored 49.18% accuracy / 0.3545 macro-F1, below mean pooling's 52.46% / 0.3751. Attention was not better in this data regime.

**5. What do persistent errors suggest?** 17 clips are wrong in all five baseline seeds and all five temporal seeds. All 17 are inside the 26 persistent errors shared across the four prior configurations, and they are concentrated on shared wrong-target classes. 3 of the 17 have true-class training support ≤3 (out of 10 active validation classes with support ≤3). The support-error correlation across all 61 active classes is -0.117, so low support alone does not explain the pattern. These errors are stable across seeds and configurations and are consistent with class-level ambiguity, signer-specific execution or representation limits. They are not proof of any single cause.

**6. Which future architecture direction is most justified by the evidence?** No complex architecture is justified as the immediate next step. More data and stronger validation come first. If an architectural study follows, the most modest justified option is explicit hand/pose feature separation or landmark-aware input encoding, not an automatic move to a Transformer. Experiment 2 already found temporal attention worse than mean pooling; a Transformer has more capacity and no evidence here that capacity is the limiting factor.

**7. Would more signer-diverse training data likely be more valuable than another augmentation?** Yes, it is the stronger priority. The matched five-seed comparison found temporal augmentation changed mean accuracy by −3.28 percentage points and macro-F1 by −0.0369, with large seed variation. The dataset has only five training signers and 1–5 clips per class; validation is one unseen signer with one clip per class. More signer-diverse examples would directly address the measured coverage and signer-generalization limits. This is a well-supported recommendation, not a causal guarantee.

**8. What should Experiment 6B investigate?** Run a read-only-safe, signer-held-out diagnostic on the existing training signers (leave-one-signer-out over Signers 1–5) to estimate cross-signer variability without opening Signer 7, and produce a data-coverage plan that states how many additional signers and clips per class are needed before another architecture or augmentation experiment. Signer 7 stays sealed.

## 9. Proposed Experiment 6B

Run a read-only-safe, signer-held-out diagnostic on the existing training signers (leave-one-signer-out over Signers 1–5) to estimate cross-signer variability without opening Signer 7, and produce a data-coverage plan that states how many additional signers and clips per class are needed before another architecture or augmentation experiment. Signer 7 stays sealed.

- Reuse only Signers 1–5 train clips and Signer 6 validation; do not access Signer 7.
- Measure leave-one-signer-out performance on Signers 1–5 with the current baseline configuration to separate signer identity effects from class difficulty.
- Quantify minimum clips per class and number of additional signers needed so every class has validation support and stable per-class estimates.
- Recheck the 17 persistent error classes with any newly available permitted data before considering architecture changes.
- Define a pre-registered comparison protocol with multiple seeds and paired metrics before testing any new model.

## 10. Final audit

- **signer_7_never_accessed:** Verified: script reads only train and validation split directories; no test path exists in the script.
- **training_or_fine_tuning_occurred:** No. No optimizer, backward pass or training loop was run.
- **checkpoint_modified:** No. Checkpoints were only read for metadata/size context; the architecture audit instantiated the model class without loading or saving weights.
- **original_tensor_or_label_modified:** No. Input `.npz` files were opened read-only.
- **existing_source_or_report_overwritten:** No existing report or source file was modified.
- **all_results_reproducible_from_permitted_data:** Yes. The script recomputes diagnostics from train/validation only and reuses named JSON artifacts for prior experiment results.
- **json_parses_successfully:** Yes. The script parsed the JSON after writing it before generating this report.
- **report_json_agreement:** Yes. The report is generated from the same results dictionary as the JSON.
- **git_changes:** Only the three new Experiment 6A artifacts are added; verified with git status after generation.
- **tests_reported:** No test suite was run for this read-only diagnostic. Python syntax check and JSON parse were performed.

## 11. Files created

- `scripts/exp6a_data_model_diagnostics.py`
- `reports/exp6a_diagnostic_summary.json`
- `docs/exp6a-data-model-diagnostic-report.md`

No existing source, tensor, label, checkpoint or report was modified. No files were staged, committed or pushed.

*Experiment 6A is read-only diagnostics. Signer 7 remains sealed.*