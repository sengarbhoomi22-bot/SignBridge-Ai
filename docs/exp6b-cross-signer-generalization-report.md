# SignBridge AI — Experiment 6B: Cross-Signer Generalization and Data-Coverage Study

**Diagnostic only:** leave-one-signer-out (LOSO) evaluation of the current mean-pooling Bi-GRU baseline  
**Fold data:** Signers 1–5 training partition only  
**Signer 6:** separate reference from existing Experiment 5C/5B artifacts only  
**Signer 7 (test):** never accessed, enumerated, loaded or evaluated  
**Machine-readable results:** `reports/exp6b_loso_results.json`

> **Important interpretation note:** The unchanged existing `train_gru` pipeline requires a validation set for checkpoint selection and early stopping. For each fold, the shared-class subset of the held-out signer was used as validation. Therefore the LOSO shared-class metrics are optimistic validation-style estimates, not an unbiased test estimate. This is also why each fold reports best and stopping epochs.

---

## 1. Dataset and signer coverage

- Training partition raw files: **317**; excluded by QC rules: **19**; QC-approved usable clips: **298**.
- Usable training clips use only Signers 1–5. No test-partition path, file, label or metadata was read.
- Raw and QC-approved counts by signer:

| Signer | Raw train clips | Excluded | QC-approved usable clips |
|---:|---:|---:|---:|
| 1 | 61 | 4 | 57 |
| 2 | 70 | 7 | 63 |
| 3 | 62 | 2 | 60 |
| 4 | 58 | 0 | 58 |
| 5 | 66 | 6 | 60 |
| **Total** | **317** | **19** | **298** |

Each held-out signer has one QC-approved clip per represented sentence class. QC-approved usable training dataset: 298 clips, 71 sentence classes.

| Fold | Training signers | Held-out signer | Raw train / held-out | QC-approved train / held-out | Train classes | Held-out classes | Shared classes | Held-out classes absent from train | Train classes absent from held-out |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2, 3, 4, 5 | 1 | 256 / 61 | 241 / 57 | 71 | 57 | 57 | 0 | 14 |
| 2 | 1, 3, 4, 5 | 2 | 247 / 70 | 235 / 63 | 69 | 63 | 61 | 2 | 8 |
| 3 | 1, 2, 4, 5 | 3 | 255 / 62 | 238 / 60 | 71 | 60 | 60 | 0 | 11 |
| 4 | 1, 2, 3, 5 | 4 | 259 / 58 | 240 / 58 | 71 | 58 | 58 | 0 | 13 |
| 5 | 1, 2, 3, 4 | 5 | 251 / 66 | 238 / 60 | 71 | 60 | 60 | 0 | 11 |

Held-out classes absent from training:
- Fold 1 (Signer 1): none (0 clip(s)).
- Fold 2 (Signer 2): `are you hiding something`, `what have you planned for your career` (2 clip(s)).
- Fold 3 (Signer 3): none (0 clip(s)).
- Fold 4 (Signer 4): none (0 clip(s)).
- Fold 5 (Signer 5): none (0 clip(s)).

Training support histograms (fold-specific, QC-approved clips):

| Fold | Support 1 | Support 2 | Support 3 | Support 4 | Train-only class count |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 10 | 14 | 44 | 14 |
| 2 | 3 | 11 | 10 | 45 | 8 |
| 3 | 6 | 5 | 18 | 42 | 11 |
| 4 | 3 | 10 | 15 | 43 | 13 |
| 5 | 5 | 9 | 13 | 44 | 11 |

## 2. Five LOSO fold definitions and isolation

| Fold | Training signers | Held-out signer |
|---:|---|---:|
| 1 | 2, 3, 4, 5 | 1 |
| 2 | 1, 3, 4, 5 | 2 |
| 3 | 1, 2, 4, 5 | 3 |
| 4 | 1, 2, 3, 5 | 4 |
| 5 | 1, 2, 3, 4 | 5 |

- Every fold used only Signers 1–5.
- Every fold's training and held-out paths were verified disjoint.
- Held-out signer was absent from training labels, training files and label-encoder fitting.
- Held-out classes absent from training were identified before inference and were never mapped to a training class.

## 3. Training configuration and seed protocol

- Authoritative configuration: `models/checkpoints/exp3_dropout_04/training_config.json`.
- Model: 1-layer bidirectional GRU, hidden_dim=128, mean pooling, dropout=0.4; input dimension 229.
- Optimizer: AdamW, learning rate 0.001, weight decay 0.0001, batch size 16.
- Maximum epochs: 100; early-stopping patience: 10; gradient clip: 1.0.
- Mean pooling; spatial augmentation False; temporal augmentation False; attention pooling False.
- Seeds: `42, 7, 21, 123, 2026`; total runs: **25** (5 folds × 5 seeds).
- Fold-specific label encoder: fitted on the four training signers only; never fitted on the held-out signer.
- Fold 2 training vocabulary is 69 classes (two classes have no clip among Signers 1, 3, 4, 5); other folds have 71 classes.
- Early-stopping protocol: Existing train_gru requires a validation dataset. For each fold, the shared-class subset of the held-out signer was passed as val_dataset, so best-epoch checkpoint selection and early stopping use the held-out signer. This is reported as a scientific limitation; the primary shared-class LOSO metrics are optimistic.
- Runtime: device `cpu`, PyTorch `2.15.0+cpu`, worker torch threads `[3]` and interop threads `[1]`. Thread setting affects speed only.

## 4. Per-fold results

All metric values below use the stored best checkpoint for each fold/seed. `Shared acc` is calculated only on shared-class held-out clips. `Global-71 F1` is the global 71-class macro-F1 on shared evaluation records; `Active F1` is the mean F1 over represented shared classes (primary shared-class macro-F1). `Full acc` includes unseen-class clips as incorrect.

### Fold 1 — held-out Signer 1

Training signers: 2, 3, 4, 5. Training support histogram: `{'1': 3, '2': 10, '3': 14, '4': 44}`. Shared classes: 57; unseen held-out classes/clips: 0/0.

| Seed | Train clips | Held-out | Shared | Unseen | Shared acc | Active F1 | Global-71 F1 | Full acc | Best epoch | Stop epoch | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 241 | 57 | 57 | 0 | 0.1930 | 0.1544 | 0.1239 | 0.1930 | 44 | 54 | 388.87 |
| 7 | 241 | 57 | 57 | 0 | 0.1754 | 0.1242 | 0.0997 | 0.1754 | 27 | 37 | 262.06 |
| 21 | 241 | 57 | 57 | 0 | 0.1754 | 0.1386 | 0.1113 | 0.1754 | 44 | 54 | 306.44 |
| 123 | 241 | 57 | 57 | 0 | 0.1754 | 0.1070 | 0.0859 | 0.1754 | 21 | 31 | 202.51 |
| 2026 | 241 | 57 | 57 | 0 | 0.1579 | 0.1404 | 0.1127 | 0.1579 | 42 | 52 | 287.00 |

Five-seed mean ± sample std: shared accuracy **17.54% ± 1.24%**; active-class macro-F1 **0.1329 ± 0.0180**; global-71 macro-F1 **0.1067 ± 0.0144**; full held-out accuracy 0.1754 ± 0.0124.

### Fold 2 — held-out Signer 2

Training signers: 1, 3, 4, 5. Training support histogram: `{'1': 3, '2': 11, '3': 10, '4': 45}`. Shared classes: 61; unseen held-out classes/clips: 2/2.

| Seed | Train clips | Held-out | Shared | Unseen | Shared acc | Active F1 | Global-71 F1 | Full acc | Best epoch | Stop epoch | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 235 | 63 | 61 | 2 | 0.1475 | 0.0924 | 0.0794 | 0.1429 | 34 | 44 | 310.76 |
| 7 | 235 | 63 | 61 | 2 | 0.0820 | 0.0506 | 0.0435 | 0.0794 | 10 | 20 | 138.93 |
| 21 | 235 | 63 | 61 | 2 | 0.1639 | 0.1080 | 0.0928 | 0.1587 | 28 | 38 | 264.22 |
| 123 | 235 | 63 | 61 | 2 | 0.1475 | 0.0929 | 0.0798 | 0.1429 | 30 | 40 | 211.23 |
| 2026 | 235 | 63 | 61 | 2 | 0.1148 | 0.0762 | 0.0655 | 0.1111 | 17 | 27 | 174.74 |

Five-seed mean ± sample std: shared accuracy **13.11% ± 3.27%**; active-class macro-F1 **0.0840 ± 0.0218**; global-71 macro-F1 **0.0722 ± 0.0187**; full held-out accuracy 0.1270 ± 0.0317.

### Fold 3 — held-out Signer 3

Training signers: 1, 2, 4, 5. Training support histogram: `{'1': 6, '2': 5, '3': 18, '4': 42}`. Shared classes: 60; unseen held-out classes/clips: 0/0.

| Seed | Train clips | Held-out | Shared | Unseen | Shared acc | Active F1 | Global-71 F1 | Full acc | Best epoch | Stop epoch | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 238 | 60 | 60 | 0 | 0.3833 | 0.3167 | 0.2676 | 0.3833 | 72 | 82 | 559.56 |
| 7 | 238 | 60 | 60 | 0 | 0.4167 | 0.3670 | 0.3101 | 0.4167 | 60 | 70 | 397.01 |
| 21 | 238 | 60 | 60 | 0 | 0.4000 | 0.3411 | 0.2883 | 0.4000 | 59 | 69 | 401.93 |
| 123 | 238 | 60 | 60 | 0 | 0.4167 | 0.3539 | 0.2991 | 0.4167 | 57 | 67 | 304.04 |
| 2026 | 238 | 60 | 60 | 0 | 0.3667 | 0.2917 | 0.2465 | 0.3667 | 46 | 56 | 156.01 |

Five-seed mean ± sample std: shared accuracy **39.67% ± 2.17%**; active-class macro-F1 **0.3341 ± 0.0301**; global-71 macro-F1 **0.2823 ± 0.0254**; full held-out accuracy 0.3967 ± 0.0217.

### Fold 4 — held-out Signer 4

Training signers: 1, 2, 3, 5. Training support histogram: `{'1': 3, '2': 10, '3': 15, '4': 43}`. Shared classes: 58; unseen held-out classes/clips: 0/0.

| Seed | Train clips | Held-out | Shared | Unseen | Shared acc | Active F1 | Global-71 F1 | Full acc | Best epoch | Stop epoch | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 240 | 58 | 58 | 0 | 0.3621 | 0.3057 | 0.2498 | 0.3621 | 35 | 45 | 307.93 |
| 7 | 240 | 58 | 58 | 0 | 0.4138 | 0.3257 | 0.2660 | 0.4138 | 53 | 63 | 421.82 |
| 21 | 240 | 58 | 58 | 0 | 0.3103 | 0.2500 | 0.2042 | 0.3103 | 35 | 45 | 226.52 |
| 123 | 240 | 58 | 58 | 0 | 0.4310 | 0.3517 | 0.2873 | 0.4310 | 60 | 70 | 404.22 |
| 2026 | 240 | 58 | 58 | 0 | 0.4138 | 0.3305 | 0.2700 | 0.4138 | 42 | 52 | 243.77 |

Five-seed mean ± sample std: shared accuracy **38.62% ± 4.97%**; active-class macro-F1 **0.3127 ± 0.0387**; global-71 macro-F1 **0.2555 ± 0.0316**; full held-out accuracy 0.3862 ± 0.0497.

### Fold 5 — held-out Signer 5

Training signers: 1, 2, 3, 4. Training support histogram: `{'1': 5, '2': 9, '3': 13, '4': 44}`. Shared classes: 60; unseen held-out classes/clips: 0/0.

| Seed | Train clips | Held-out | Shared | Unseen | Shared acc | Active F1 | Global-71 F1 | Full acc | Best epoch | Stop epoch | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 238 | 60 | 60 | 0 | 0.1167 | 0.0800 | 0.0676 | 0.1167 | 13 | 23 | 152.96 |
| 7 | 238 | 60 | 60 | 0 | 0.3667 | 0.2997 | 0.2533 | 0.3667 | 65 | 75 | 488.52 |
| 21 | 238 | 60 | 60 | 0 | 0.2167 | 0.1497 | 0.1265 | 0.2167 | 36 | 46 | 244.06 |
| 123 | 238 | 60 | 60 | 0 | 0.1833 | 0.1372 | 0.1160 | 0.1833 | 20 | 30 | 172.28 |
| 2026 | 238 | 60 | 60 | 0 | 0.3000 | 0.2192 | 0.1853 | 0.3000 | 47 | 57 | 305.08 |

Five-seed mean ± sample std: shared accuracy **23.67% ± 9.82%**; active-class macro-F1 **0.1772 ± 0.0845**; global-71 macro-F1 **0.1497 ± 0.0714**; full held-out accuracy 0.2367 ± 0.0982.

## 5. Five-seed aggregate results

### Per-fold aggregate (mean ± sample std across 5 seeds)

| Fold / held-out signer | Shared accuracy | Shared active macro-F1 | Shared global-71 macro-F1 | Macro precision (global-71) | Macro recall (global-71) | Full held-out accuracy | Shared loss | Unique predicted classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 / Signer 1 | 17.54% ± 1.24% | 0.1329 ± 0.0180 | 0.1067 ± 0.0144 | 0.0970 ± 0.0170 | 0.1408 ± 0.0099 | 17.54% ± 1.24% | 3.7496 ± 0.1462 | 29.80 ± 3.35 |
| 2 / Signer 2 | 13.11% ± 3.28% | 0.0840 ± 0.0218 | 0.0722 ± 0.0187 | 0.0621 ± 0.0154 | 0.1127 ± 0.0282 | 12.70% ± 3.17% | 4.1445 ± 0.1054 | 18.80 ± 4.44 |
| 3 / Signer 3 | 39.67% ± 2.17% | 0.3341 ± 0.0301 | 0.2823 ± 0.0254 | 0.2622 ± 0.0287 | 0.3352 ± 0.0183 | 39.67% ± 2.17% | 2.6664 ± 0.1477 | 36.60 ± 2.07 |
| 4 / Signer 4 | 38.62% ± 4.97% | 0.3127 ± 0.0387 | 0.2555 ± 0.0316 | 0.2309 ± 0.0286 | 0.3155 ± 0.0406 | 38.62% ± 4.97% | 2.7751 ± 0.1418 | 34.80 ± 3.56 |
| 5 / Signer 5 | 23.67% ± 9.82% | 0.1772 ± 0.0845 | 0.1497 ± 0.0714 | 0.1330 ± 0.0682 | 0.2000 ± 0.0830 | 23.67% ± 9.82% | 3.3149 ± 0.3033 | 27.00 ± 5.96 |

**Aggregation method:** Per-fold means/stds use the five seeds. The overall fold-macro average gives each held-out signer equal weight and averages the five fold-level metric values; macro-F1 is not pooled across incompatible class sets. Pooled accuracy uses all shared out-of-fold clip predictions over all 25 runs. All-run mean/std is also shown and is descriptive only.

### Overall cross-signer aggregate

| Metric | Fold-macro mean ± std (equal weight per signer) | Pooled value across runs |
|---|---:|---:|
| Shared accuracy | 26.52% ± 12.12% | 26.49% (392/1480) |
| Shared active-class macro-F1 (primary shared macro-F1) | 0.2082 ± 0.1105 | not pooled across class sets |
| Shared global-71 macro-F1 | 0.1733 ± 0.0920 | not pooled across class sets |
| Shared macro precision (global-71) | 0.1570 ± 0.0862 | not pooled across class sets |
| Shared macro recall (global-71) | 0.2208 ± 0.1007 | not pooled across class sets |
| Full held-out accuracy | 26.44% ± 12.24% | 26.31% (392/1490) |

Primary cross-signer metrics are **shared-class accuracy** and **shared-class active-class macro-F1**. The global-71 macro-F1 is also reported for compatibility with Experiment 5C/3A; it includes unsupported classes as zero-support classes in the metric average.

### Seed sensitivity

| Seed | Mean shared accuracy across folds | Mean shared active macro-F1 across folds | Fold accuracy order (low to high) |
|---:|---:|---:|---|
| 42 | 24.05% | 0.1898 | [5, 2, 1, 4, 3] |
| 7 | 29.09% | 0.2334 | [2, 1, 5, 4, 3] |
| 21 | 25.33% | 0.1975 | [2, 1, 5, 4, 3] |
| 123 | 27.08% | 0.2085 | [2, 1, 5, 3, 4] |
| 2026 | 27.06% | 0.2116 | [2, 1, 5, 3, 4] |

Across-seed variation of the five-fold mean: shared accuracy 26.52% ± 1.92% (range 24.05%–29.09%); active macro-F1 0.2082 ± 0.0166.

## 6. Shared-class versus unseen-class analysis

| Fold | Held-out clips | Shared clips | Unseen clips | Unseen % of held-out | Shared accuracy | Full held-out accuracy | Unseen classes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 57 | 57 | 0 | 0.00% | 17.54% | 17.54% | none |
| 2 | 63 | 61 | 2 | 3.17% | 13.11% | 12.70% | `are you hiding something`, `what have you planned for your career` |
| 3 | 60 | 60 | 0 | 0.00% | 39.67% | 39.67% | none |
| 4 | 58 | 58 | 0 | 0.00% | 38.62% | 38.62% | none |
| 5 | 60 | 60 | 0 | 0.00% | 23.67% | 23.67% | none |

- Unseen held-out clip `are_you_hiding_something_2` (fold 2, Signer 2, true class `are you hiding something`): seed 42: `prepare the bed`, seed 7: `do me a favour`, seed 21: `prepare the bed`, seed 123: `i am tired`, seed 2026: `prepare the bed`. It cannot be correctly predicted by a model never trained on that class.
- Unseen held-out clip `what_have_you_planned_for_your_career_2` (fold 2, Signer 2, true class `what have you planned for your career`): seed 42: `do me a favour`, seed 7: `it does not make any difference to me`, seed 21: `let him take time`, seed 123: `are you free today`, seed 2026: `when will the train leave`. It cannot be correctly predicted by a model never trained on that class.

- Unseen-class samples are not placed in the shared-class denominator. They are always counted as incorrect in full held-out accuracy.
- Per-class precision, recall, F1, support and the full 71×71 confusion matrix per run are in the JSON (`per_run_results` includes per-class metrics; `confusion_matrices_by_run` stores each run's matrix; aggregate class results are in `persistent_failure_analysis.class_level_aggregate`).

## 7. Comparison with Signer 6 baseline

Signer 6 reference (existing Experiment 5C five-seed Experiment 3A baseline, not retrained here):

- Signer 6 samples: **61**; active classes: **61**.
- Five-seed baseline accuracy: **54.76% ± 2.20%**; global 71-class macro-F1 **0.4124 ± 0.0215**; active-class macro-F1 **0.4801 ± 0.0250**.
- Training composition: Signers 1-5, 298 usable clips, 71 classes; Signer 6 used as validation for checkpoint selection/early stopping.
- Experiment 5B seed-42 temporal 4B reference (not the baseline): accuracy 54.10%, global macro-F1 0.3920.

- LOSO five-fold macro mean: shared accuracy **26.52% ± 12.12%**, active macro-F1 **0.2082 ± 0.1105**.
- **Do not average Signer 6 and LOSO results into one number.** Signer 6 has five training signers and 298 training clips; each LOSO fold has four training signers and 235–241 clips. Signer 6 has 61 active classes in a 71-class model vocabulary; held-out signers have 57–61 shared classes, and Fold 2 has only 69 training classes. Both analyses also use the evaluated signer for early stopping.

## 8. Signer-specific performance analysis

| Held-out signer (fold) | Shared accuracy mean ± std | Range across seeds | Shared active macro-F1 mean ± std | Rank by mean shared accuracy (1 = lowest) |
|---:|---:|---:|---:|---:|
| Signer 1 (Fold 1) | 17.54% ± 1.24% | 15.79%–19.30% | 0.1329 ± 0.0180 | 2 |
| Signer 2 (Fold 2) | 13.11% ± 3.28% | 8.20%–16.39% | 0.0840 ± 0.0218 | 1 |
| Signer 3 (Fold 3) | 39.67% ± 2.17% | 36.67%–41.67% | 0.3341 ± 0.0301 | 5 |
| Signer 4 (Fold 4) | 38.62% ± 4.97% | 31.03%–43.10% | 0.3127 ± 0.0387 | 4 |
| Signer 5 (Fold 5) | 23.67% ± 9.82% | 11.67%–36.67% | 0.1772 ± 0.0845 | 3 |

- Mean fold ranking from lowest to highest shared accuracy: [2, 1, 5, 4, 3].
- Lowest-fold count across seeds (including ties as no count): {'1': 0, '2': 4, '3': 0, '4': 0, '5': 1}.
- Fold-mean shared accuracy range: **26.56 percentage points**.
- No single held-out signer is the lowest-accuracy fold in all five seeds. The mean ranking is fold [2, 1, 5, 4, 3] from lowest to highest accuracy; fold 2 (Signer 2) has the lowest five-seed mean (0.1311, 95% CI not computed), and fold 3 (Signer 3) has the highest (0.3967). Seed-level lowest-fold counts are {'1': 0, '2': 4, '3': 0, '4': 0, '5': 1}.
- Each fold changes both the held-out signer and the four training signers; signer identity is confounded with training composition. This is descriptive, not a controlled signer-effect estimate.

## 9. Main scientific findings

### Measured findings
- **primary_metric_definition:** Shared-class accuracy and active-class macro-F1 over the shared classes represented in the held-out signer; each shared class has one held-out clip.
- **five_fold_mean_shared_accuracy:** {'mean': 0.2652, 'std_sample': 0.1212, 'min': 0.1311, 'max': 0.3967}
- **five_fold_mean_shared_active_macro_f1:** {'mean': 0.2082, 'std_sample': 0.1105, 'min': 0.084, 'max': 0.3341}
- **five_fold_mean_shared_global71_macro_f1:** {'mean': 0.1733, 'std_sample': 0.092, 'min': 0.0722, 'max': 0.2823}
- **pooled_shared_accuracy:** 0.2649
- **pooled_full_heldout_accuracy:** 0.2631
- **best_fold_by_mean_shared_accuracy:** 3
- **worst_fold_by_mean_shared_accuracy:** 2
- **fold_mean_shared_accuracy_range_pp:** 26.56

### Descriptive associations
- Training support versus class-fold mean recall: Pearson r = 0.2873, Spearman ρ = 0.3069 (n = 296 class-fold observations).
- Training support versus class-fold mean F1: Pearson r = 0.252, Spearman ρ = 0.2896.

| Fold-specific training support | Class-fold observations | Unique classes | Mean recall | Mean F1 | Accuracy across seeds |
|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 6 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 27 | 9 | 0.0889 | 0.0889 | 0.0889 |
| 3 | 52 | 13 | 0.1615 | 0.1295 | 0.1615 |
| 4 | 205 | 41 | 0.3298 | 0.2555 | 0.3298 |

- These associations are descriptive only. Seeds and repeated clips are not independent observations, and no significance test is claimed.

### Persistent failure patterns
- Shared held-out clips wrong in all five seeds: **155 / 296** (52.36%).

| Fold | Held-out signer | Shared clips | Persistent wrong (all 5 seeds) | Persistent wrong % |
|---:|---:|---:|---:|---:|
| 1 | 1 | 57 | 35 | 61.40% |
| 2 | 2 | 61 | 43 | 70.49% |
| 3 | 3 | 60 | 20 | 33.33% |
| 4 | 4 | 58 | 24 | 41.38% |
| 5 | 5 | 60 | 33 | 55.00% |

- Evaluated shared classes: 69; classes with zero correct shared evaluations across all seeds: **17**.
- Top 15 classes by shared error rate:

| Class | Shared clip-seed evaluations | Correct | Accuracy | Error rate | Mean F1 |
|---|---:|---:|---:|---:|---:|
| `He is going into the room` | 10 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `congratulations` | 25 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `do not abuse him` | 15 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `do not worry` | 25 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `had your food` | 10 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `he is on the way` | 10 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `he she is my friend` | 15 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `how are things` | 10 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `i am in dilemma what to do` | 15 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `i am so sorry to hear that` | 10 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `i enjoyed a lot` | 25 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `i like you i love you` | 10 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `what did you tell him` | 15 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `what happened` | 15 | 0 | 0.0000 | 1.0000 | 0.0000 |
| `why are you crying` | 25 | 0 | 0.0000 | 1.0000 | 0.0000 |

- Top confused true→predicted pairs across wrong shared predictions:
- `i am tired` → `i am feeling bored`: 15 wrong run prediction(s).
- `do not hurt me` → `i got hurt`: 10 wrong run prediction(s).
- `i am so sorry to hear that` → `take care of yourself`: 10 wrong run prediction(s).
- `congratulations` → `i got hurt`: 8 wrong run prediction(s).
- `wear the shirt` → `we are all with you`: 7 wrong run prediction(s).
- `you need a medicine, take this one` → `serve the food`: 7 wrong run prediction(s).
- `do me a favour` → `can i help you`: 6 wrong run prediction(s).
- `he she is my friend` → `we are all with you`: 6 wrong run prediction(s).
- `can i help you` → `do me a favour`: 6 wrong run prediction(s).
- `you are welcome` → `can i help you`: 6 wrong run prediction(s).

### Direct answers to the scientific questions
- **1_performance_varies_by_heldout_signer:** Measured fold-mean shared accuracy ranges from 0.1311 to 0.3967; five-fold mean is 0.2652. Per-signer variation is observable, and each fold changes training composition too.
- **2_consistently_more_difficult_signers:** No single held-out signer is the lowest-accuracy fold in all five seeds. The mean ranking is fold [2, 1, 5, 4, 3] from lowest to highest accuracy; fold 2 (Signer 2) has the lowest five-seed mean (0.1311, 95% CI not computed), and fold 3 (Signer 3) has the highest (0.3967). Seed-level lowest-fold counts are {'1': 0, '2': 4, '3': 0, '4': 0, '5': 1}.
- **3_class_coverage_explains_differences:** Coverage differs by fold: training classes range 69-71; shared classes per held-out signer range 57-61. Fold 2 has 2 held-out clips in 2 unseen class(es), giving a full-evaluation ceiling below 100%; these clips are removed from the primary shared-class metrics. With only five folds, class coverage and signer identity are confounded, so coverage cannot be isolated as a cause from these results alone.
- **4_weak_even_for_shared_classes:** Shared-class performance is low in absolute terms: five-fold mean shared accuracy 0.2652 (95% CI not computed; fold mean range 0.1311-0.3967) and mean shared active-class macro-F1 0.2082. Global 71-class macro-F1 is 0.1733. Chance accuracy among 57-61 shared classes is about 1.6-1.8%, so the model is far above chance but still misclassifies many shared-class clips. These figures use early stopping on the held-out signer and are optimistic.
- **5_errors_concentrated_in_classes:** Errors are concentrated in particular classes: 17 of 69 evaluated shared classes have zero correct shared evaluations across all seeds and held-out folds. There are 155 of 296 shared held-out clips wrong in all five seeds (52.36%). The top confused true-to-predicted pairs are [{'true_class': 'i am tired', 'predicted_class': 'i am feeling bored', 'wrong_run_count': 15}, {'true_class': 'do not hurt me', 'predicted_class': 'i got hurt', 'wrong_run_count': 10}, {'true_class': 'i am so sorry to hear that', 'predicted_class': 'take care of yourself', 'wrong_run_count': 10}, {'true_class': 'congratulations', 'predicted_class': 'i got hurt', 'wrong_run_count': 8}, {'true_class': 'wear the shirt', 'predicted_class': 'we are all with you', 'wrong_run_count': 7}].
- **6_evidence_of_signer_specific_reliance:** Mean shared accuracy across LOSO folds is 0.2652, compared with the Signer 6 five-seed baseline mean 0.5476. Training signer composition, evaluation classes, fold training size and early-stopping conditions differ, so this is not a paired comparison. Lower cross-signer performance is consistent with reliance on signer-specific characteristics, but it is also consistent with class difficulty, small clip counts per signer and single-clip per-class evaluation variance. These data do not prove signer bias or a specific signer-specific mechanism.
- **7_additional_data_needed:** Reliable investigation needs more signers, more clips per class per signer (not one clip per class per signer), balanced class coverage across signers, an untouched signer set for final evaluation that is never used for early stopping or model selection, and a pre-registered multi-seed protocol. The current study has five training signers only and should not be generalized to all Indian Sign Language signers.

### Hypotheses
- Low shared-class performance may reflect reliance on signer-specific cues, limited signer diversity, low per-class support, or class difficulty; the design cannot separate these explanations.
- The class-coverage difference in Fold 2 may contribute to its full held-out accuracy, but shared-class metrics remove unseen clips and only five folds are available.
- Persistent failure classes may benefit more from additional signer and clip coverage than from architecture changes, but this is a hypothesis from descriptive error concentration.

## 10. Limitations

- Only five training signers (Signers 1-5) are available; results do not represent all Indian Sign Language signers.
- Every held-out signer has one clip per represented class; one changed prediction moves a fold's accuracy by roughly 1.7-1.8 percentage points.
- EARLY STOPPING AND CHECKPOINT SELECTION USE THE HELD-OUT SIGNER'S SHARED-CLASS SAMPLES because the unchanged existing training pipeline requires a validation dataset. Therefore shared-class LOSO metrics are optimistic validation-style estimates, not an unbiased test estimate.
- Fold 2 has only 69 training classes; its two unseen held-out classes are excluded from shared-class metrics and are always wrong in full held-out accuracy.
- Global 71-class macro-F1 for Fold 2 includes the two unsupported classes as zero-support classes; active-class macro-F1 is the primary shared-class macro metric.
- Training signer composition differs from the Signer 6 baseline (four training signers and 235-241 clips here versus five training signers and 298 clips there); results are not combined into a single average.
- Support-performance associations are descriptive; repeated seed runs and repeated clips are not independent samples. No significance tests were run and no significance is claimed.
- CPU thread count was fixed per worker for the parallel run; PyTorch deterministic algorithms were not additionally enabled beyond the existing set_seed implementation.
- No physical units or semantic gesture claims are made from numerical model outputs.
- Signer 7 (test partition) was never accessed, enumerated, loaded or evaluated.

## 11. Recommendations for Experiment 6C

- Prioritize data coverage before any new model or augmentation: add more signers and more clips per class per signer, balance class coverage across signers, audit persistent failure classes with newly collected permitted data, and pre-register a protocol that keeps a final signer set untouched for early stopping and model selection. Do not open Signer 7 for development decisions. Do not tune the architecture or augmentation on these five LOSO folds.
- Collect additional clips for classes with zero correct shared evaluations and low training support.
- Recruit additional signers so every class has multiple signers and multiple clips per signer.
- Use a separate model-selection split within training signers (or a nested protocol) so held-out evaluation signers are never used for early stopping.
- Keep Signer 7 sealed until final model selection under a pre-registered protocol.

## 12. Tests and validation results

- **expected_25_runs_present:** True
- **fold_seed_pairs_unique:** True
- **checkpoint_paths_unique:** True
- **all_fold_isolation_flags_true:** True
- **all_used_signers_within_1_to_5:** True
- **signer_6_only_from_existing_json_artifacts:** True
- **signer_7_never_accessed:** True
- **all_internal_assertions_passed:** True
- Per-run checks verified fold isolation, encoder fitting on four training signers only, no unseen-label mapping, shared-mask counts, checkpoint class/seed/epoch consistency, checkpoint metrics against recomputed metrics, and independent plain-Python metric calculations.
- Python syntax check and JSON parse check were run separately; see final response for the exact commands and status.

## 13. Git status and file changes

- Initial state recorded before work: branch `main`, commit `d79496b579b7837157cd22801b02d0ec2ad4b6b2`, clean working tree.
- Created project files (only the requested three):
  - `scripts/exp6b_loso_evaluation.py`
  - `reports/exp6b_loso_results.json`
  - `docs/exp6b-cross-signer-generalization-report.md`
- Created ignored checkpoint directories under `models/checkpoints/exp6b_fold*_signer*_seed*` (25 runs); these are ignored by `.gitignore`.
- No existing tensor, label, dataset split, configuration, checkpoint, script or report was modified.
- Nothing was staged, committed or pushed.
- Signer 7 and the test partition were never accessed.

