# SignBridge AI — Experiment 6B corrected nested LOSO report

This report is separate from the original Experiment 6B outputs, which remain unchanged. The original validation procedure used each outer signer for checkpoint selection and early stopping; the results below use nested signer validation.

## Protocol and data isolation
- Outer LOSO folds hold out one signer from Signers 1–5; the other four are development signers.
- Each run has four inner signer-validation splits. Each inner run trains on three development signers and validates on the fourth; the outer signer is excluded from all inner work.
- Each inner LabelEncoder is fitted only on its three training signers. Inner validation clips with labels absent from that vocabulary are excluded from closed-set validation checkpoint selection.
- The best epoch is selected independently per inner split using validation macro-F1. Final training duration is the median of those four epochs; half-epoch medians are rounded to the nearest integer, ties upward.
- A fresh final model is initialized and trained on all four development signers for that duration. It has no validation loader or outer-signer-dependent checkpoint selection. The outer signer is evaluated only after final training.
- Only the training partition and Signers 1–5 were read. Signer 7 and the test partition were not opened, enumerated, or used.
- Execution was sequential (one training process at a time; CPU configuration), avoiding concurrent model-training memory pressure.

Completed: 100 / 100 inner runs and 25 / 25 outer runs.

## Inner selected epochs and validation scores
### Fold 1, seed 42 (outer signer 1)
- Inner signer 2: best epoch 7, closed-set validation macro-F1 0.0155 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 49, closed-set validation macro-F1 0.1646 (60/60 validation clips used; excluded labels: 0).
- Inner signer 4: best epoch 59, closed-set validation macro-F1 0.2178 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 77, closed-set validation macro-F1 0.2010 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 54.0; final fixed training duration: 54 epochs.

### Fold 1, seed 7 (outer signer 1)
- Inner signer 2: best epoch 25, closed-set validation macro-F1 0.0221 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 29, closed-set validation macro-F1 0.1325 (60/60 validation clips used; excluded labels: 0).
- Inner signer 4: best epoch 54, closed-set validation macro-F1 0.2258 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 49, closed-set validation macro-F1 0.1986 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 39.0; final fixed training duration: 39 epochs.

### Fold 1, seed 21 (outer signer 1)
- Inner signer 2: best epoch 7, closed-set validation macro-F1 0.0295 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 30, closed-set validation macro-F1 0.1452 (60/60 validation clips used; excluded labels: 0).
- Inner signer 4: best epoch 49, closed-set validation macro-F1 0.2216 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 65, closed-set validation macro-F1 0.2636 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 39.5; final fixed training duration: 40 epochs.

### Fold 1, seed 123 (outer signer 1)
- Inner signer 2: best epoch 10, closed-set validation macro-F1 0.0177 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 21, closed-set validation macro-F1 0.0967 (60/60 validation clips used; excluded labels: 0).
- Inner signer 4: best epoch 63, closed-set validation macro-F1 0.2512 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 32, closed-set validation macro-F1 0.1148 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 26.5; final fixed training duration: 27 epochs.

### Fold 1, seed 2026 (outer signer 1)
- Inner signer 2: best epoch 10, closed-set validation macro-F1 0.0172 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 4, closed-set validation macro-F1 0.0240 (60/60 validation clips used; excluded labels: 0).
- Inner signer 4: best epoch 8, closed-set validation macro-F1 0.0398 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 43, closed-set validation macro-F1 0.2021 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 9.0; final fixed training duration: 9 epochs.

### Fold 2, seed 42 (outer signer 2)
- Inner signer 1: best epoch 7, closed-set validation macro-F1 0.0166 (57/57 validation clips used; excluded labels: 0).
- Inner signer 3: best epoch 49, closed-set validation macro-F1 0.2896 (58/60 validation clips used; excluded labels: 2).
- Inner signer 4: best epoch 60, closed-set validation macro-F1 0.2860 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 76, closed-set validation macro-F1 0.2402 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 54.5; final fixed training duration: 55 epochs.

### Fold 2, seed 7 (outer signer 2)
- Inner signer 1: best epoch 27, closed-set validation macro-F1 0.0358 (57/57 validation clips used; excluded labels: 0).
- Inner signer 3: best epoch 59, closed-set validation macro-F1 0.3483 (58/60 validation clips used; excluded labels: 2).
- Inner signer 4: best epoch 53, closed-set validation macro-F1 0.2874 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 100, closed-set validation macro-F1 0.2760 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 56.0; final fixed training duration: 56 epochs.

### Fold 2, seed 21 (outer signer 2)
- Inner signer 1: best epoch 36, closed-set validation macro-F1 0.0536 (57/57 validation clips used; excluded labels: 0).
- Inner signer 3: best epoch 52, closed-set validation macro-F1 0.3483 (58/60 validation clips used; excluded labels: 2).
- Inner signer 4: best epoch 49, closed-set validation macro-F1 0.2874 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 45, closed-set validation macro-F1 0.1795 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 47.0; final fixed training duration: 47 epochs.

### Fold 2, seed 123 (outer signer 2)
- Inner signer 1: best epoch 21, closed-set validation macro-F1 0.0366 (57/57 validation clips used; excluded labels: 0).
- Inner signer 3: best epoch 69, closed-set validation macro-F1 0.3483 (58/60 validation clips used; excluded labels: 2).
- Inner signer 4: best epoch 47, closed-set validation macro-F1 0.3029 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 59, closed-set validation macro-F1 0.2006 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 53.0; final fixed training duration: 53 epochs.

### Fold 2, seed 2026 (outer signer 2)
- Inner signer 1: best epoch 32, closed-set validation macro-F1 0.0505 (57/57 validation clips used; excluded labels: 0).
- Inner signer 3: best epoch 74, closed-set validation macro-F1 0.3338 (58/60 validation clips used; excluded labels: 2).
- Inner signer 4: best epoch 58, closed-set validation macro-F1 0.2971 (58/58 validation clips used; excluded labels: 0).
- Inner signer 5: best epoch 25, closed-set validation macro-F1 0.0973 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 45.0; final fixed training duration: 45 epochs.

### Fold 3, seed 42 (outer signer 3)
- Inner signer 1: best epoch 52, closed-set validation macro-F1 0.0824 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 20, closed-set validation macro-F1 0.0585 (59/63 validation clips used; excluded labels: 4).
- Inner signer 4: best epoch 50, closed-set validation macro-F1 0.1738 (57/58 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 3, closed-set validation macro-F1 0.0148 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 35.0; final fixed training duration: 35 epochs.

### Fold 3, seed 7 (outer signer 3)
- Inner signer 1: best epoch 17, closed-set validation macro-F1 0.0542 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 10, closed-set validation macro-F1 0.0256 (59/63 validation clips used; excluded labels: 4).
- Inner signer 4: best epoch 67, closed-set validation macro-F1 0.1829 (57/58 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 19, closed-set validation macro-F1 0.0869 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 18.0; final fixed training duration: 18 epochs.

### Fold 3, seed 21 (outer signer 3)
- Inner signer 1: best epoch 45, closed-set validation macro-F1 0.1144 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 33, closed-set validation macro-F1 0.0839 (59/63 validation clips used; excluded labels: 4).
- Inner signer 4: best epoch 34, closed-set validation macro-F1 0.1757 (57/58 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 57, closed-set validation macro-F1 0.1400 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 39.5; final fixed training duration: 40 epochs.

### Fold 3, seed 123 (outer signer 3)
- Inner signer 1: best epoch 35, closed-set validation macro-F1 0.0854 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 25, closed-set validation macro-F1 0.0901 (59/63 validation clips used; excluded labels: 4).
- Inner signer 4: best epoch 66, closed-set validation macro-F1 0.2074 (57/58 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 77, closed-set validation macro-F1 0.1629 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 50.5; final fixed training duration: 51 epochs.

### Fold 3, seed 2026 (outer signer 3)
- Inner signer 1: best epoch 63, closed-set validation macro-F1 0.1099 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 15, closed-set validation macro-F1 0.0341 (59/63 validation clips used; excluded labels: 4).
- Inner signer 4: best epoch 2, closed-set validation macro-F1 0.0158 (57/58 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 17, closed-set validation macro-F1 0.0770 (59/60 validation clips used; excluded labels: 1).
- Median selected epoch: 16.0; final fixed training duration: 16 epochs.

### Fold 4, seed 42 (outer signer 4)
- Inner signer 1: best epoch 49, closed-set validation macro-F1 0.1496 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 6, closed-set validation macro-F1 0.0263 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 5, closed-set validation macro-F1 0.0196 (59/60 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 42, closed-set validation macro-F1 0.1158 (60/60 validation clips used; excluded labels: 0).
- Median selected epoch: 24.0; final fixed training duration: 24 epochs.

### Fold 4, seed 7 (outer signer 4)
- Inner signer 1: best epoch 30, closed-set validation macro-F1 0.0993 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 52, closed-set validation macro-F1 0.0807 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 46, closed-set validation macro-F1 0.1196 (59/60 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 21, closed-set validation macro-F1 0.0771 (60/60 validation clips used; excluded labels: 0).
- Median selected epoch: 38.0; final fixed training duration: 38 epochs.

### Fold 4, seed 21 (outer signer 4)
- Inner signer 1: best epoch 56, closed-set validation macro-F1 0.1500 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 38, closed-set validation macro-F1 0.0924 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 5, closed-set validation macro-F1 0.0197 (59/60 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 20, closed-set validation macro-F1 0.0806 (60/60 validation clips used; excluded labels: 0).
- Median selected epoch: 29.0; final fixed training duration: 29 epochs.

### Fold 4, seed 123 (outer signer 4)
- Inner signer 1: best epoch 34, closed-set validation macro-F1 0.1059 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 35, closed-set validation macro-F1 0.0619 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 40, closed-set validation macro-F1 0.1041 (59/60 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 51, closed-set validation macro-F1 0.1129 (60/60 validation clips used; excluded labels: 0).
- Median selected epoch: 37.5; final fixed training duration: 38 epochs.

### Fold 4, seed 2026 (outer signer 4)
- Inner signer 1: best epoch 32, closed-set validation macro-F1 0.1244 (57/57 validation clips used; excluded labels: 0).
- Inner signer 2: best epoch 36, closed-set validation macro-F1 0.0853 (61/63 validation clips used; excluded labels: 2).
- Inner signer 3: best epoch 31, closed-set validation macro-F1 0.0938 (59/60 validation clips used; excluded labels: 1).
- Inner signer 5: best epoch 49, closed-set validation macro-F1 0.1393 (60/60 validation clips used; excluded labels: 0).
- Median selected epoch: 34.0; final fixed training duration: 34 epochs.

### Fold 5, seed 42 (outer signer 5)
- Inner signer 1: best epoch 31, closed-set validation macro-F1 0.0845 (56/57 validation clips used; excluded labels: 1).
- Inner signer 2: best epoch 26, closed-set validation macro-F1 0.0672 (60/63 validation clips used; excluded labels: 3).
- Inner signer 3: best epoch 3, closed-set validation macro-F1 0.0148 (59/60 validation clips used; excluded labels: 1).
- Inner signer 4: best epoch 43, closed-set validation macro-F1 0.1441 (58/58 validation clips used; excluded labels: 0).
- Median selected epoch: 28.5; final fixed training duration: 29 epochs.

### Fold 5, seed 7 (outer signer 5)
- Inner signer 1: best epoch 30, closed-set validation macro-F1 0.1055 (56/57 validation clips used; excluded labels: 1).
- Inner signer 2: best epoch 33, closed-set validation macro-F1 0.0742 (60/63 validation clips used; excluded labels: 3).
- Inner signer 3: best epoch 71, closed-set validation macro-F1 0.1533 (59/60 validation clips used; excluded labels: 1).
- Inner signer 4: best epoch 29, closed-set validation macro-F1 0.0935 (58/58 validation clips used; excluded labels: 0).
- Median selected epoch: 31.5; final fixed training duration: 32 epochs.

### Fold 5, seed 21 (outer signer 5)
- Inner signer 1: best epoch 24, closed-set validation macro-F1 0.0857 (56/57 validation clips used; excluded labels: 1).
- Inner signer 2: best epoch 27, closed-set validation macro-F1 0.0548 (60/63 validation clips used; excluded labels: 3).
- Inner signer 3: best epoch 31, closed-set validation macro-F1 0.1033 (59/60 validation clips used; excluded labels: 1).
- Inner signer 4: best epoch 41, closed-set validation macro-F1 0.1250 (58/58 validation clips used; excluded labels: 0).
- Median selected epoch: 29.0; final fixed training duration: 29 epochs.

### Fold 5, seed 123 (outer signer 5)
- Inner signer 1: best epoch 19, closed-set validation macro-F1 0.0804 (56/57 validation clips used; excluded labels: 1).
- Inner signer 2: best epoch 13, closed-set validation macro-F1 0.0442 (60/63 validation clips used; excluded labels: 3).
- Inner signer 3: best epoch 38, closed-set validation macro-F1 0.1386 (59/60 validation clips used; excluded labels: 1).
- Inner signer 4: best epoch 3, closed-set validation macro-F1 0.0287 (58/58 validation clips used; excluded labels: 0).
- Median selected epoch: 16.0; final fixed training duration: 16 epochs.

### Fold 5, seed 2026 (outer signer 5)
- Inner signer 1: best epoch 38, closed-set validation macro-F1 0.1081 (56/57 validation clips used; excluded labels: 1).
- Inner signer 2: best epoch 56, closed-set validation macro-F1 0.0692 (60/63 validation clips used; excluded labels: 3).
- Inner signer 3: best epoch 40, closed-set validation macro-F1 0.1855 (59/60 validation clips used; excluded labels: 1).
- Inner signer 4: best epoch 20, closed-set validation macro-F1 0.0820 (58/58 validation clips used; excluded labels: 0).
- Median selected epoch: 39.0; final fixed training duration: 39 epochs.

## Outer results by fold and seed
| Fold | Seed | Median / final epochs | Full clips | Full accuracy | Shared clips | Shared accuracy | Shared active macro-F1 | Unseen clips | Unseen accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42 | 54.0 / 54 | 57 | 0.1579 | 57 | 0.1579 | 0.1181 | 0 | N/A |
| 1 | 7 | 39.0 / 39 | 57 | 0.1053 | 57 | 0.1053 | 0.0760 | 0 | N/A |
| 1 | 21 | 39.5 / 40 | 57 | 0.0877 | 57 | 0.0877 | 0.0667 | 0 | N/A |
| 1 | 123 | 26.5 / 27 | 57 | 0.1228 | 57 | 0.1228 | 0.0746 | 0 | N/A |
| 1 | 2026 | 9.0 / 9 | 57 | 0.0702 | 57 | 0.0702 | 0.0402 | 0 | N/A |
| 2 | 42 | 54.5 / 55 | 63 | 0.0794 | 61 | 0.0820 | 0.0539 | 2 | 0.0000 |
| 2 | 7 | 56.0 / 56 | 63 | 0.1111 | 61 | 0.1148 | 0.0790 | 2 | 0.0000 |
| 2 | 21 | 47.0 / 47 | 63 | 0.0952 | 61 | 0.0984 | 0.0612 | 2 | 0.0000 |
| 2 | 123 | 53.0 / 53 | 63 | 0.0952 | 61 | 0.0984 | 0.0560 | 2 | 0.0000 |
| 2 | 2026 | 45.0 / 45 | 63 | 0.0794 | 61 | 0.0820 | 0.0478 | 2 | 0.0000 |
| 3 | 42 | 35.0 / 35 | 60 | 0.2167 | 60 | 0.2167 | 0.1676 | 0 | N/A |
| 3 | 7 | 18.0 / 18 | 60 | 0.1667 | 60 | 0.1667 | 0.0951 | 0 | N/A |
| 3 | 21 | 39.5 / 40 | 60 | 0.2500 | 60 | 0.2500 | 0.1900 | 0 | N/A |
| 3 | 123 | 50.5 / 51 | 60 | 0.3833 | 60 | 0.3833 | 0.3159 | 0 | N/A |
| 3 | 2026 | 16.0 / 16 | 60 | 0.1333 | 60 | 0.1333 | 0.0611 | 0 | N/A |
| 4 | 42 | 24.0 / 24 | 58 | 0.1897 | 58 | 0.1897 | 0.1101 | 0 | N/A |
| 4 | 7 | 38.0 / 38 | 58 | 0.2931 | 58 | 0.2931 | 0.2138 | 0 | N/A |
| 4 | 21 | 29.0 / 29 | 58 | 0.2241 | 58 | 0.2241 | 0.1658 | 0 | N/A |
| 4 | 123 | 37.5 / 38 | 58 | 0.3103 | 58 | 0.3103 | 0.2328 | 0 | N/A |
| 4 | 2026 | 34.0 / 34 | 58 | 0.2069 | 58 | 0.2069 | 0.1590 | 0 | N/A |
| 5 | 42 | 28.5 / 29 | 60 | 0.2167 | 60 | 0.2167 | 0.1575 | 0 | N/A |
| 5 | 7 | 31.5 / 32 | 60 | 0.1833 | 60 | 0.1833 | 0.1179 | 0 | N/A |
| 5 | 21 | 29.0 / 29 | 60 | 0.1500 | 60 | 0.1500 | 0.0903 | 0 | N/A |
| 5 | 123 | 16.0 / 16 | 60 | 0.0833 | 60 | 0.0833 | 0.0639 | 0 | N/A |
| 5 | 2026 | 39.0 / 39 | 60 | 0.2000 | 60 | 0.2000 | 0.1411 | 0 | N/A |

Full, shared-class, and unseen-class metrics include accuracy, macro precision/recall/F1, active macro precision/recall/F1, and per-class counts in the JSON file. Unseen true classes are not added to a model vocabulary; they are always incorrect and are reported separately from the closed-set shared-class scores.

## Per-fold aggregates (five seeds each)
| Fold | Shared accuracy (mean ± sample SD) | Shared active macro-F1 | Full accuracy | Shared clips | Unseen clips |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1088 ± 0.0337 | 0.0751 ± 0.0280 | 0.1088 ± 0.0337 | 285 | 0 |
| 2 | 0.0951 ± 0.0137 | 0.0596 ± 0.0119 | 0.0921 ± 0.0133 | 305 | 10 |
| 3 | 0.2300 ± 0.0967 | 0.1659 ± 0.0988 | 0.2300 ± 0.0967 | 300 | 0 |
| 4 | 0.2448 ± 0.0537 | 0.1763 ± 0.0485 | 0.2448 ± 0.0537 | 290 | 0 |
| 5 | 0.1667 ± 0.0527 | 0.1141 ± 0.0378 | 0.1667 ± 0.0527 | 300 | 0 |

## Per-seed aggregates (five outer folds each)
| Seed | Shared accuracy (mean ± sample SD) | Shared active macro-F1 | Full accuracy | Shared clips | Unseen clips |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.1726 ± 0.0561 | 0.1214 ± 0.0451 | 0.1721 ± 0.0572 | 296 | 2 |
| 7 | 0.1726 ± 0.0751 | 0.1164 ± 0.0570 | 0.1719 ± 0.0758 | 296 | 2 |
| 21 | 0.1620 ± 0.0730 | 0.1148 ± 0.0593 | 0.1614 ± 0.0737 | 296 | 2 |
| 123 | 0.1996 ± 0.1375 | 0.1486 ± 0.1186 | 0.1990 ± 0.1381 | 296 | 2 |
| 2026 | 0.1385 ± 0.0639 | 0.0898 ± 0.0558 | 0.1380 ± 0.0645 | 296 | 2 |

## Unseen-class metrics and valid observations
- N/A means there were no unseen-class samples for that run or aggregate; the metric is undefined. A displayed 0.0000 means samples were evaluated and none were correct. Run-level means and sample SDs exclude undefined runs.
- Each valid-observation count below applies separately to accuracy, macro precision/recall/F1, and active macro precision/recall/F1. Pooled unseen accuracy uses clips as its denominator.
- Fold 1: unseen samples = 0; pooled unseen accuracy = N/A (0/0).
  - accuracy: N/A; valid run observations = 0.
  - macro precision: N/A; valid run observations = 0.
  - macro recall: N/A; valid run observations = 0.
  - macro F1: N/A; valid run observations = 0.
  - active macro precision: N/A; valid run observations = 0.
  - active macro recall: N/A; valid run observations = 0.
  - active macro F1: N/A; valid run observations = 0.
- Fold 2: unseen samples = 10; pooled unseen accuracy = 0.0000 (0/10).
  - accuracy: 0.0000 ± 0.0000; valid run observations = 5.
  - macro precision: 0.0000 ± 0.0000; valid run observations = 5.
  - macro recall: 0.0000 ± 0.0000; valid run observations = 5.
  - macro F1: 0.0000 ± 0.0000; valid run observations = 5.
  - active macro precision: 0.0000 ± 0.0000; valid run observations = 5.
  - active macro recall: 0.0000 ± 0.0000; valid run observations = 5.
  - active macro F1: 0.0000 ± 0.0000; valid run observations = 5.
- Fold 3: unseen samples = 0; pooled unseen accuracy = N/A (0/0).
  - accuracy: N/A; valid run observations = 0.
  - macro precision: N/A; valid run observations = 0.
  - macro recall: N/A; valid run observations = 0.
  - macro F1: N/A; valid run observations = 0.
  - active macro precision: N/A; valid run observations = 0.
  - active macro recall: N/A; valid run observations = 0.
  - active macro F1: N/A; valid run observations = 0.
- Fold 4: unseen samples = 0; pooled unseen accuracy = N/A (0/0).
  - accuracy: N/A; valid run observations = 0.
  - macro precision: N/A; valid run observations = 0.
  - macro recall: N/A; valid run observations = 0.
  - macro F1: N/A; valid run observations = 0.
  - active macro precision: N/A; valid run observations = 0.
  - active macro recall: N/A; valid run observations = 0.
  - active macro F1: N/A; valid run observations = 0.
- Fold 5: unseen samples = 0; pooled unseen accuracy = N/A (0/0).
  - accuracy: N/A; valid run observations = 0.
  - macro precision: N/A; valid run observations = 0.
  - macro recall: N/A; valid run observations = 0.
  - macro F1: N/A; valid run observations = 0.
  - active macro precision: N/A; valid run observations = 0.
  - active macro recall: N/A; valid run observations = 0.
  - active macro F1: N/A; valid run observations = 0.
- Seed 42: unseen samples = 2; pooled unseen accuracy = 0.0000 (0/2).
  - accuracy: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
- Seed 7: unseen samples = 2; pooled unseen accuracy = 0.0000 (0/2).
  - accuracy: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
- Seed 21: unseen samples = 2; pooled unseen accuracy = 0.0000 (0/2).
  - accuracy: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
- Seed 123: unseen samples = 2; pooled unseen accuracy = 0.0000 (0/2).
  - accuracy: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
- Seed 2026: unseen samples = 2; pooled unseen accuracy = 0.0000 (0/2).
  - accuracy: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro precision: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro recall: 0.0000 (sample SD N/A); valid run observations = 1.
  - active macro F1: 0.0000 (sample SD N/A); valid run observations = 1.
- All 25 runs: unseen samples = 10; pooled unseen accuracy = 0.0000 (0/10).
  - accuracy: 0.0000 ± 0.0000; valid run observations = 5.
  - macro precision: 0.0000 ± 0.0000; valid run observations = 5.
  - macro recall: 0.0000 ± 0.0000; valid run observations = 5.
  - macro F1: 0.0000 ± 0.0000; valid run observations = 5.
  - active macro precision: 0.0000 ± 0.0000; valid run observations = 5.
  - active macro recall: 0.0000 ± 0.0000; valid run observations = 5.
  - active macro F1: 0.0000 ± 0.0000; valid run observations = 5.
- Equal-weight fold-macro unseen accuracy: 0.0000 (sample SD N/A); valid fold observations = 1.

## Overall and comparison with original Experiment 6B
- Corrected 25-run shared accuracy pooled across clips: 0.1689 (250/1480).
- Corrected full held-out accuracy pooled across clips: 0.1678 (250/1490).
- Fold-macro comparisons (original values are from the unchanged `reports/exp6b_loso_results.json`):
  - shared_accuracy: original 0.2652 (sample SD 0.1212); corrected 0.1691 (sample SD 0.0681); corrected minus original -0.0961.
  - shared_active_macro_f1: original 0.2082 (sample SD 0.1105); corrected 0.1182 (sample SD 0.0523); corrected minus original -0.0900.
  - full_heldout_accuracy: original 0.2644 (sample SD 0.1224); corrected 0.1685 (sample SD 0.0689); corrected minus original -0.0959.
- The original and corrected means are descriptive comparisons, not independent test estimates or significance tests.

## Methodological limitations
- Only five permitted signers contribute to this analysis. Each outer fold has four development signers and only four inner validation choices.
- Inner best epochs are noisy estimates from small validation sets; their median is a predeclared training-duration convention, not a statistically optimal duration.
- The half-epoch rounding convention is necessary because training epochs are integers.
- Inner validation excludes out-of-vocabulary clips for closed-set checkpoint selection. Unseen outer classes cannot be predicted by a closed-set classifier and remain incorrect in full accuracy.
- Each signer contributes very few clips per class (often one), so scores are sensitive to individual predictions; seed runs do not create independent signers.
- No confidence intervals, hypothesis tests, or causal claims about signer identity are made. Signer effects remain confounded with class coverage and training-set composition.
- The comparison changes the validation protocol and selection rule; score differences should not be interpreted as a pure model improvement.
- Signer 6 is not part of this corrected analysis. Signer 7 and test data were not accessed.

## Reproducibility and verification
- Inner run manifests: 100; outer run manifests: 25.
- Unique checkpoint paths: 125; unique training-config paths: 125.
- Every run has its own atomic result manifest in its checkpoint directory; partially written or inconsistent artifacts are rejected and preserved while a new attempt path is used.
- Existing shared/full metrics and predictions are preserved. Undefined unseen metrics were normalized to null, and unseen aggregates were regenerated with null observations excluded.
- Existing per-run checkpoint manifests were preserved; the verifier accepts their legacy zero placeholders only when the corresponding unseen sample count is zero.
- No inner checkpoint is reused for outer training; final models are initialized fresh and use no outer validation data.

