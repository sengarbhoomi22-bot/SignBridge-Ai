# Experiment 6F — Attention vs. Mean Pooling

## Research question and conclusion

This controlled comparison asks whether replacing masked mean pooling with masked temporal attention pooling changes cross-signer generalization under the corrected nested signer-held-out protocol. No performance gain was assumed.

Attention pooling has a higher pooled shared-class accuracy point estimate (+3.38 percentage points), but with only five independent signer folds this experiment does not establish a meaningful or statistically significant improvement.

The primary comparison is the paired difference in pooled shared-class accuracy (attention minus mean). It is descriptive: the five signer folds, not the individual clips, are the independent generalization units. No significance claim is made.

## Protocol and controlled model difference

- Both arms use the saved Experiment 3A configuration used by corrected Experiment 6B, the same 229-dimensional inputs, one-layer bidirectional GRU, hidden size 128 per direction, classifier, optimizer, loss, batch size, regularization, and CPU execution.
- The only intended architecture change is temporal pooling: masked mean versus masked learned attention. Both produce a 256-dimensional pooled vector.
- Shared projection, GRU, and classifier parameters are copied from the same-seed canonical mean model into the attention model. Only the attention scorer is additional. The runner records a SHA-256 fingerprint and verifies paired fingerprints.
- Five outer folds (Signers 1–5), five seeds (42, 7, 21, 123, 2026), and four inner signer validations per outer run are used independently for each arm.
- The outer signer is excluded from all inner training and validation and from final training. Each inner encoder is fit only on its training subset; inner validation samples with unseen labels are excluded from closed-set selection.
- Each arm selects its own duration by the median of four inner best epochs, rounded to the nearest integer with exact halves rounded up. A fresh model is trained on all four development signers for that duration; outer evaluation occurs only afterward.
- Runs are sequential, resumable, and saved independently. A completed run is reused only after checkpoint, config, history, label mapping, identity, and metric validation.

### Pooling equations

For valid frame representations `h_t` and sequence length `L`, masked mean pooling is `z = (1/L) Σ[t=1..L] h_t`. The existing linear scorer computes `e_t = wᵀ h_t + b`, `α_t = softmax(e_t)` over valid frames only, and `z = Σ[t=1..L] α_t h_t`. Padded logits are masked to negative infinity before softmax, giving padded frames zero weight; the implementation checks valid weights sum to one.

## Data isolation and completion

- Training metadata and tensors were restricted to Signers 1–5. Signer 6, Signer 7, and all test partitions were not used.
- Completion: mean 125/125 fits (25/25 outer, 100/100 inner); attention 125/125 fits (25/25 outer, 100/100 inner).
- Per-run configuration, histories, label mappings, checkpoints, and result manifests are retained under the separate `models/checkpoints/exp6f_mean/` and `models/checkpoints/exp6f_attention/` roots.

## Primary and secondary metrics

| Metric | Mean pooling | Attention pooling | Attention − mean |
|---|---:|---:|---:|
| Pooled shared-class accuracy | 250/1480 (16.89%) | 300/1480 (20.27%) | +3.38 pp |
| Pooled full-class accuracy | 250/1490 (16.78%) | 300/1490 (20.13%) | +3.36 pp |
| Pooled unseen-class accuracy | 0/10 (0.00%) | 0/10 (0.00%) | — |
| Mean run-level shared active macro-F1 | 0.1141 ± 0.0675 | 0.1365 ± 0.0557 | +0.0224 |
| Mean run-level full active macro-F1 | 0.1176 ± 0.0691 | 0.1412 ± 0.0587 | +0.0236 |

### Reference against corrected Experiment 6B

The saved corrected 6B aggregate is 250/1480 (16.89%) shared-class accuracy and 250/1490 (16.78%) full-class accuracy. The 6F mean control differs by +0.00 pp shared and -0.00 pp full. This is a descriptive consistency check, not an additional model comparison.


The pooled accuracy denominators count each held-out recording once per seed. They are repeated predictions of the same signer recordings, not independent samples. Macro-F1 summaries are means and sample standard deviations across run-level metrics.

## Per-signer outer-fold results

| Held-out signer | Mean shared accuracy (mean ± SD across seeds) | Attention shared accuracy (mean ± SD across seeds) | Paired difference | Mean shared active macro-F1 | Attention shared active macro-F1 |
|---|---:|---:|---:|---:|---:|
| Signer 1 | 0.1088 ± 0.0337 | 0.1754 ± 0.0447 | +0.0667 | 0.0721 | 0.1243 |
| Signer 2 | 0.0921 ± 0.0133 | 0.1143 ± 0.0133 | +0.0222 | 0.0538 | 0.0650 |
| Signer 3 | 0.2300 ± 0.0967 | 0.2333 ± 0.0540 | +0.0033 | 0.1629 | 0.1591 |
| Signer 4 | 0.2448 ± 0.0537 | 0.2586 ± 0.0721 | +0.0138 | 0.1697 | 0.1817 |
| Signer 5 | 0.1667 ± 0.0527 | 0.2300 ± 0.0398 | +0.0633 | 0.1122 | 0.1526 |

## Seed-level metrics

| Seed | Mean shared accuracy across folds | Attention shared accuracy across folds | Paired difference | Mean shared active macro-F1 | Attention shared active macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.1721 | 0.1891 | +0.0170 | 0.1175 | 0.1283 |
| 7 | 0.1719 | 0.1750 | +0.0031 | 0.1112 | 0.1084 |
| 21 | 0.1614 | 0.1986 | +0.0372 | 0.1112 | 0.1302 |
| 123 | 0.1990 | 0.1888 | -0.0102 | 0.1444 | 0.1247 |
| 2026 | 0.1380 | 0.2602 | +0.1223 | 0.0865 | 0.1910 |

## Inner selection and outer training duration

Each row lists the four inner best epochs and validation macro-F1 scores, the median, and the final fixed outer-training duration. These values are selected independently for each arm using only inner signer-validation data.

| Arm | Fold | Seed | Inner signer: epoch / validation macro-F1 | Median epoch | Final epochs |
|---|---:|---:|---|---:|---:|
| mean | 1 | 42 | 2: 7 / 0.0155, 3: 49 / 0.1646, 4: 59 / 0.2178, 5: 77 / 0.2010 | 54.0 | 54 |
| mean | 1 | 7 | 2: 25 / 0.0221, 3: 29 / 0.1325, 4: 54 / 0.2258, 5: 49 / 0.1986 | 39.0 | 39 |
| mean | 1 | 21 | 2: 7 / 0.0295, 3: 30 / 0.1452, 4: 49 / 0.2216, 5: 65 / 0.2636 | 39.5 | 40 |
| mean | 1 | 123 | 2: 10 / 0.0177, 3: 21 / 0.0967, 4: 63 / 0.2512, 5: 32 / 0.1148 | 26.5 | 27 |
| mean | 1 | 2026 | 2: 10 / 0.0172, 3: 4 / 0.0240, 4: 8 / 0.0398, 5: 43 / 0.2021 | 9.0 | 9 |
| mean | 2 | 42 | 1: 7 / 0.0166, 3: 49 / 0.2896, 4: 60 / 0.2860, 5: 76 / 0.2402 | 54.5 | 55 |
| mean | 2 | 7 | 1: 27 / 0.0358, 3: 59 / 0.3483, 4: 53 / 0.2874, 5: 100 / 0.2760 | 56.0 | 56 |
| mean | 2 | 21 | 1: 36 / 0.0536, 3: 52 / 0.3483, 4: 49 / 0.2874, 5: 45 / 0.1795 | 47.0 | 47 |
| mean | 2 | 123 | 1: 21 / 0.0366, 3: 69 / 0.3483, 4: 47 / 0.3029, 5: 59 / 0.2006 | 53.0 | 53 |
| mean | 2 | 2026 | 1: 32 / 0.0505, 3: 74 / 0.3338, 4: 58 / 0.2971, 5: 25 / 0.0973 | 45.0 | 45 |
| mean | 3 | 42 | 1: 52 / 0.0824, 2: 20 / 0.0585, 4: 50 / 0.1738, 5: 3 / 0.0148 | 35.0 | 35 |
| mean | 3 | 7 | 1: 17 / 0.0542, 2: 10 / 0.0256, 4: 67 / 0.1829, 5: 19 / 0.0869 | 18.0 | 18 |
| mean | 3 | 21 | 1: 45 / 0.1144, 2: 33 / 0.0839, 4: 34 / 0.1757, 5: 57 / 0.1400 | 39.5 | 40 |
| mean | 3 | 123 | 1: 35 / 0.0854, 2: 25 / 0.0901, 4: 66 / 0.2074, 5: 77 / 0.1629 | 50.5 | 51 |
| mean | 3 | 2026 | 1: 63 / 0.1099, 2: 15 / 0.0341, 4: 2 / 0.0158, 5: 17 / 0.0770 | 16.0 | 16 |
| mean | 4 | 42 | 1: 49 / 0.1496, 2: 6 / 0.0263, 3: 5 / 0.0196, 5: 42 / 0.1158 | 24.0 | 24 |
| mean | 4 | 7 | 1: 30 / 0.0993, 2: 52 / 0.0807, 3: 46 / 0.1196, 5: 21 / 0.0771 | 38.0 | 38 |
| mean | 4 | 21 | 1: 56 / 0.1500, 2: 38 / 0.0924, 3: 5 / 0.0197, 5: 20 / 0.0806 | 29.0 | 29 |
| mean | 4 | 123 | 1: 34 / 0.1059, 2: 35 / 0.0619, 3: 40 / 0.1041, 5: 51 / 0.1129 | 37.5 | 38 |
| mean | 4 | 2026 | 1: 32 / 0.1244, 2: 36 / 0.0853, 3: 31 / 0.0938, 5: 49 / 0.1393 | 34.0 | 34 |
| mean | 5 | 42 | 1: 31 / 0.0845, 2: 26 / 0.0672, 3: 3 / 0.0148, 4: 43 / 0.1441 | 28.5 | 29 |
| mean | 5 | 7 | 1: 30 / 0.1055, 2: 33 / 0.0742, 3: 71 / 0.1533, 4: 29 / 0.0935 | 31.5 | 32 |
| mean | 5 | 21 | 1: 24 / 0.0857, 2: 27 / 0.0548, 3: 31 / 0.1033, 4: 41 / 0.1250 | 29.0 | 29 |
| mean | 5 | 123 | 1: 19 / 0.0804, 2: 13 / 0.0442, 3: 38 / 0.1386, 4: 3 / 0.0287 | 16.0 | 16 |
| mean | 5 | 2026 | 1: 38 / 0.1081, 2: 56 / 0.0692, 3: 40 / 0.1855, 4: 20 / 0.0820 | 39.0 | 39 |
| attention | 1 | 42 | 2: 13 / 0.0296, 3: 56 / 0.1691, 4: 57 / 0.1933, 5: 12 / 0.0822 | 34.5 | 35 |
| attention | 1 | 7 | 2: 14 / 0.0489, 3: 52 / 0.1805, 4: 50 / 0.1615, 5: 60 / 0.1817 | 51.0 | 51 |
| attention | 1 | 21 | 2: 11 / 0.0302, 3: 64 / 0.2397, 4: 32 / 0.1453, 5: 31 / 0.1691 | 31.5 | 32 |
| attention | 1 | 123 | 2: 11 / 0.0399, 3: 10 / 0.0785, 4: 74 / 0.2421, 5: 56 / 0.2452 | 33.5 | 34 |
| attention | 1 | 2026 | 2: 9 / 0.0235, 3: 39 / 0.1653, 4: 37 / 0.1972, 5: 49 / 0.2027 | 38.0 | 38 |
| attention | 2 | 42 | 1: 4 / 0.0158, 3: 30 / 0.2040, 4: 46 / 0.2560, 5: 27 / 0.1336 | 28.5 | 29 |
| attention | 2 | 7 | 1: 14 / 0.0404, 3: 18 / 0.1346, 4: 47 / 0.2667, 5: 42 / 0.1855 | 30.0 | 30 |
| attention | 2 | 21 | 1: 28 / 0.0607, 3: 36 / 0.1938, 4: 44 / 0.2729, 5: 32 / 0.1834 | 34.0 | 34 |
| attention | 2 | 123 | 1: 43 / 0.0754, 3: 43 / 0.2383, 4: 42 / 0.1836, 5: 51 / 0.2238 | 43.0 | 43 |
| attention | 2 | 2026 | 1: 8 / 0.0588, 3: 69 / 0.3244, 4: 53 / 0.2778, 5: 63 / 0.2260 | 58.0 | 58 |
| attention | 3 | 42 | 1: 28 / 0.1162, 2: 12 / 0.0602, 4: 64 / 0.1952, 5: 32 / 0.1348 | 30.0 | 30 |
| attention | 3 | 7 | 1: 17 / 0.0714, 2: 25 / 0.0877, 4: 45 / 0.1286, 5: 49 / 0.1521 | 35.0 | 35 |
| attention | 3 | 21 | 1: 16 / 0.0669, 2: 16 / 0.0866, 4: 45 / 0.1986, 5: 44 / 0.1595 | 30.0 | 30 |
| attention | 3 | 123 | 1: 10 / 0.0662, 2: 12 / 0.0594, 4: 37 / 0.1486, 5: 39 / 0.1495 | 24.5 | 25 |
| attention | 3 | 2026 | 1: 24 / 0.0843, 2: 37 / 0.0714, 4: 68 / 0.1796, 5: 42 / 0.1457 | 39.5 | 40 |
| attention | 4 | 42 | 1: 21 / 0.0893, 2: 30 / 0.0950, 3: 34 / 0.1013, 5: 43 / 0.1333 | 32.0 | 32 |
| attention | 4 | 7 | 1: 43 / 0.1258, 2: 25 / 0.0892, 3: 35 / 0.1415, 5: 56 / 0.1624 | 39.0 | 39 |
| attention | 4 | 21 | 1: 31 / 0.0962, 2: 47 / 0.1159, 3: 28 / 0.1163, 5: 33 / 0.0944 | 32.0 | 32 |
| attention | 4 | 123 | 1: 34 / 0.1357, 2: 21 / 0.0794, 3: 42 / 0.1241, 5: 27 / 0.1219 | 30.5 | 31 |
| attention | 4 | 2026 | 1: 43 / 0.1604, 2: 51 / 0.0882, 3: 2 / 0.0189, 5: 45 / 0.1845 | 44.0 | 44 |
| attention | 5 | 42 | 1: 9 / 0.0479, 2: 31 / 0.0990, 3: 25 / 0.1027, 4: 67 / 0.1596 | 28.0 | 28 |
| attention | 5 | 7 | 1: 28 / 0.1140, 2: 36 / 0.0821, 3: 27 / 0.1012, 4: 37 / 0.0960 | 32.0 | 32 |
| attention | 5 | 21 | 1: 30 / 0.1503, 2: 12 / 0.0413, 3: 65 / 0.1652, 4: 34 / 0.1408 | 32.0 | 32 |
| attention | 5 | 123 | 1: 25 / 0.0998, 2: 20 / 0.0754, 3: 42 / 0.1384, 4: 46 / 0.1491 | 33.5 | 34 |
| attention | 5 | 2026 | 1: 26 / 0.1216, 2: 43 / 0.0811, 3: 45 / 0.1362, 4: 25 / 0.1303 | 34.5 | 35 |

## Per-class results

Support counts include the same held-out recordings repeated across the five seeds. These counts describe the evaluation runs and must not be interpreted as independent observations.

| Class | Mean correct / support | Mean accuracy | Attention correct / support | Attention accuracy |
|---|---:|---:|---:|---:|
| He is going into the room | 0 / 10 | 0.0000 | 0 / 10 | 0.0000 |
| This place is beautiful | 1 / 25 | 0.0400 | 7 / 25 | 0.2800 |
| are you free today | 0 / 20 | 0.0000 | 0 / 20 | 0.0000 |
| are you hiding something | 0 / 5 | 0.0000 | 0 / 5 | 0.0000 |
| can i help you | 10 / 25 | 0.4000 | 11 / 25 | 0.4400 |
| comb your hair | 25 / 25 | 1.0000 | 25 / 25 | 1.0000 |
| congratulations | 1 / 25 | 0.0400 | 1 / 25 | 0.0400 |
| do me a favour | 8 / 25 | 0.3200 | 9 / 25 | 0.3600 |
| do not abuse him | 0 / 15 | 0.0000 | 0 / 15 | 0.0000 |
| do not be stubborn | 1 / 25 | 0.0400 | 9 / 25 | 0.3600 |
| do not hurt me | 8 / 25 | 0.3200 | 2 / 25 | 0.0800 |
| do not make me angry | 17 / 25 | 0.6800 | 13 / 25 | 0.5200 |
| do not take it to the heart | 1 / 25 | 0.0400 | 5 / 25 | 0.2000 |
| do not worry | 0 / 25 | 0.0000 | 1 / 25 | 0.0400 |
| do you need something | 1 / 20 | 0.0500 | 4 / 20 | 0.2000 |
| go and sleep | 4 / 25 | 0.1600 | 3 / 25 | 0.1200 |
| had your food | 0 / 10 | 0.0000 | 0 / 10 | 0.0000 |
| he came by train | 0 / 25 | 0.0000 | 0 / 25 | 0.0000 |
| he is on the way | 0 / 10 | 0.0000 | 0 / 10 | 0.0000 |
| he she is my friend | 0 / 15 | 0.0000 | 0 / 15 | 0.0000 |
| how are things | 0 / 10 | 0.0000 | 0 / 10 | 0.0000 |
| how can i trust you | 0 / 25 | 0.0000 | 0 / 25 | 0.0000 |
| how dare you | 4 / 25 | 0.1600 | 4 / 25 | 0.1600 |
| i am afraid of that | 4 / 25 | 0.1600 | 1 / 25 | 0.0400 |
| i am crying | 3 / 25 | 0.1200 | 5 / 25 | 0.2000 |
| i am feeling bored | 9 / 25 | 0.3600 | 11 / 25 | 0.4400 |
| i am feeling cold | 5 / 25 | 0.2000 | 14 / 25 | 0.5600 |
| i am fine. thank you sir | 10 / 25 | 0.4000 | 8 / 25 | 0.3200 |
| i am in dilemma what to do | 0 / 15 | 0.0000 | 0 / 15 | 0.0000 |
| i am sitting in the class | 0 / 20 | 0.0000 | 4 / 20 | 0.2000 |
| i am so sorry to hear that | 0 / 10 | 0.0000 | 0 / 10 | 0.0000 |
| i am suffering from fever | 5 / 25 | 0.2000 | 4 / 25 | 0.1600 |
| i am tired | 5 / 25 | 0.2000 | 3 / 25 | 0.1200 |
| i am very happy | 4 / 20 | 0.2000 | 0 / 20 | 0.0000 |
| i do not agree | 2 / 25 | 0.0800 | 6 / 25 | 0.2400 |
| i do not like it | 0 / 20 | 0.0000 | 0 / 20 | 0.0000 |
| i do not mean it | 6 / 25 | 0.2400 | 0 / 25 | 0.0000 |
| i enjoyed a lot | 0 / 25 | 0.0000 | 1 / 25 | 0.0400 |
| i got hurt | 13 / 25 | 0.5200 | 15 / 25 | 0.6000 |
| i like you i love you | 0 / 10 | 0.0000 | 0 / 10 | 0.0000 |
| i promise | 4 / 25 | 0.1600 | 3 / 25 | 0.1200 |
| i somehow got to know about it | 4 / 20 | 0.2000 | 3 / 20 | 0.1500 |
| i was stopped by some one | 3 / 15 | 0.2000 | 0 / 15 | 0.0000 |
| it does not make any difference to me | 0 / 25 | 0.0000 | 6 / 25 | 0.2400 |
| let him take time | 8 / 25 | 0.3200 | 6 / 25 | 0.2400 |
| pour some more water into the glass | 4 / 25 | 0.1600 | 14 / 25 | 0.5600 |
| prepare the bed | 17 / 25 | 0.6800 | 21 / 25 | 0.8400 |
| serve the food | 7 / 20 | 0.3500 | 5 / 20 | 0.2500 |
| shall we go outside | 0 / 15 | 0.0000 | 5 / 15 | 0.3333 |
| speak softly | 0 / 20 | 0.0000 | 0 / 20 | 0.0000 |
| take care of yourself | 3 / 25 | 0.1200 | 3 / 25 | 0.1200 |
| tell me truth | 2 / 20 | 0.1000 | 0 / 20 | 0.0000 |
| try to understand | 11 / 25 | 0.4400 | 8 / 25 | 0.3200 |
| turn on light turn off light | 16 / 25 | 0.6400 | 17 / 25 | 0.6800 |
| we are all with you | 5 / 25 | 0.2000 | 0 / 25 | 0.0000 |
| wear the shirt | 4 / 25 | 0.1600 | 11 / 25 | 0.4400 |
| what did you tell him | 0 / 15 | 0.0000 | 0 / 15 | 0.0000 |
| what do you want to become | 0 / 25 | 0.0000 | 1 / 25 | 0.0400 |
| what happened | 0 / 15 | 0.0000 | 0 / 15 | 0.0000 |
| what have you planned for your career | 0 / 5 | 0.0000 | 0 / 5 | 0.0000 |
| when will the train leave | 2 / 25 | 0.0800 | 0 / 25 | 0.0000 |
| which collegeschool are you from | 1 / 20 | 0.0500 | 1 / 20 | 0.0500 |
| why are you angry | 2 / 25 | 0.0800 | 3 / 25 | 0.1200 |
| why are you crying | 0 / 25 | 0.0000 | 3 / 25 | 0.1200 |
| why are you disappointed | 2 / 25 | 0.0800 | 3 / 25 | 0.1200 |
| you are bad | 1 / 15 | 0.0667 | 1 / 15 | 0.0667 |
| you are good | 2 / 20 | 0.1000 | 2 / 20 | 0.1000 |
| you are welcome | 0 / 20 | 0.0000 | 0 / 20 | 0.0000 |
| you can do it | 3 / 25 | 0.1200 | 6 / 25 | 0.2400 |
| you do anything, i do not care | 0 / 15 | 0.0000 | 0 / 15 | 0.0000 |
| you need a medicine, take this one | 2 / 20 | 0.1000 | 12 / 20 | 0.6000 |

## Attention diagnostics

Diagnostics are computed only over valid frames. Padded-frame weights were checked to be exactly zero and valid weights to sum to one. Entropy is in nats; normalized entropy is divided by `log(sequence_length)` (zero for a one-frame sequence); effective frames is `exp(entropy)`. Concentration metrics are descriptive and do not establish semantic attention.

| Held-out signer | Mean entropy (nats) | Mean normalized entropy | Mean effective frames | Mean max weight | Mean top-5 mass |
|---|---:|---:|---:|---:|---:|
| Signer 1 | 3.1564 | 0.7338 | 25.8797 | 0.1137 | 0.4311 |
| Signer 2 | 2.8361 | 0.6971 | 19.1852 | 0.1492 | 0.5421 |
| Signer 3 | 3.1144 | 0.6758 | 25.1936 | 0.1143 | 0.4452 |
| Signer 4 | 3.0356 | 0.6654 | 24.1173 | 0.1293 | 0.4894 |
| Signer 5 | 3.1859 | 0.6795 | 28.3351 | 0.1070 | 0.4273 |

## Timing

| Arm | Total training time across all 125 fits (seconds) | Mean outer inference forward time per run (seconds) |
|---|---:|---:|
| Mean | 13425.46 | 0.096289 |
| Attention | 25578.03 | 0.141343 |

## Run-level precision and recall

The values below are summaries of saved full-metric active macro precision and recall for 25 outer runs; they are not pooled or statistical confidence intervals.

| Arm | Active macro precision mean | Population std. dev. | Active macro recall mean | Population std. dev. |
|---|---:|---:|---:|---:|
| Mean | 0.1026 | 0.0627 | 0.1685 | 0.0801 |
| Attention | 0.1225 | 0.0528 | 0.2023 | 0.0676 |

## Limitations

- There are only five available signer-held-out folds; clips and repeated seeds do not increase the number of independent signers.
- The dataset is small and imbalanced across signer-class combinations. An attention result may be sensitive to the small number of training recordings.
- The metric aggregates repeat each outer recording across five seeds. They are not independent clip-level replicates.
- Attention weights indicate the model's pooling coefficients, not proof of semantically meaningful signing movement.
- Training and inference timings are environment-dependent; inference timing covers forward passes and excludes data loading.
- Signer 6, Signer 7, and the test partition are outside this experiment.

## Audit and reproducibility

- Corrected 6B split rules were used; no original validation-contaminated procedure was reused.
- Every inner and outer run has an independent config, history, label mapping, checkpoint, and manifest path. Attempts are never overwritten; partial artifacts are rejected during resume.
- Paired model initialization fingerprints, outer sample identities, metrics recomputed from saved predictions, checkpoint class vocabularies, and the exact fixed outer epoch counts are validated before producing aggregate output.
- Structured results: [exp6f_attention_vs_mean_results.json](../reports/exp6f_attention_vs_mean_results.json).
- Protocol and pre-training gate: [exp6f-attention-vs-mean-pooling.md](./exp6f-attention-vs-mean-pooling.md).
