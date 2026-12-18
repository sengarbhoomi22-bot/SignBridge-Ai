# SignBridge AI — Experiment 5A: Persistent Error Input-Level Investigation

**Focus:** 26 Signer 6 validation clips misclassified in Experiments 3A, 4A, 4B and 4C  
**Comparison group:** 33 Signer 6 validation clips correctly classified by Experiment 4B  
**Signer 7 (test):** not accessed, not loaded, not evaluated  
**Machine-readable results:** `reports/persistent_error_input_analysis.json`

---

## 1. Data sources and signer isolation

- Input tensors were read from `data/processed/isl_csltr_tensors_v2/validation` only. All 61 usable clips have signer ID `6`.
- Predictions were recomputed read-only from the saved checkpoints for Experiments 3A, 4A, 4B and 4C, and cross-checked against the existing result artifacts.
- Train support was read from the `train` field of `reports/class_coverage_summary.json` (Signers 1–5).
- Feature layout: left hand 0–62, right hand 63–125, pose 126–224, indicators 225–228 (`m_left`, `m_right`, `m_pose`, `m_norm`).
- Presence was derived only from indicators, never from zero coordinate values.
- Frame rate: all 61 validation clips report `fps_declared = 25.0`, and `docs/isl-csltr-inspection-report.md` documents a verified 25.00 fps source. Duration was computed as frames / 25.0.
- No training occurred. No model, checkpoint, or tensor was modified.

## 2. Persistent error verification

- Recomputed persistent errors (wrong in all four experiments): **26**.
- Matches the previous report (`reports/class_wise_error_analysis.json`): **True** (26 clips).
- Same predicted class in all four experiments: **21 of 26**.
- Correctly classified by 4B: **33**.
- Other 4B errors (correct in 3A/4A/4C): **2** — `congratulations_4`, `difference_4`. These are excluded from the two-group comparison.
- Reproduction checks of accuracy, macro-F1 and validation loss for all four experiments passed.

### Persistent error predictions and confidence (Experiment 4B)

| Clip ID | Actual class | 3A pred | 4A pred | 4B pred | 4C pred | 4B top-1 conf | 4B top-2 class | 4B top-2 conf | Margin | True-class prob | Train sup actual | Train sup pred |
|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `abuse_3` | do not abuse him | why are you crying | why are you crying | why are you crying | why are you crying | 0.1647 | try to understand | 0.1361 | 0.0285 | 0.0063 | 3 | 5 |
| `agree_4` | i do not agree | i am tired | i am tired | i am tired | i am tired | 0.1695 | i am feeling bored | 0.1599 | 0.0096 | 0.0177 | 5 | 5 |
| `angry_4` | why are you angry | do not make me angry | do not make me angry | try to understand | do not make me angry | 0.2003 | which collegeschool are you from | 0.1737 | 0.0267 | 0.0469 | 5 | 5 |
| `bad_4` | you are bad | you can do it | you can do it | you can do it | you can do it | 0.2428 | he is on the way | 0.0978 | 0.1450 | 0.0662 | 3 | 5 |
| `beautiful_3` | This place is beautiful | i do not mean it | i do not mean it | i do not mean it | i do not mean it | 0.2958 | let him take time | 0.1128 | 0.1831 | 0.0618 | 5 | 5 |
| `become_4` | what do you want to become | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | 0.4622 | speak softly | 0.1068 | 0.3554 | 0.0031 | 5 | 4 |
| `crying_4` | why are you crying | do you need something | do you need something | which collegeschool are you from | do you need something | 0.2133 | do you need something | 0.1012 | 0.1122 | 0.0157 | 5 | 4 |
| `dare_4` | how dare you | This place is beautiful | This place is beautiful | This place is beautiful | This place is beautiful | 0.4069 | i do not mean it | 0.1358 | 0.2711 | 0.0057 | 5 | 5 |
| `disappointed_4` | why are you disappointed | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | 0.4272 | you can do it | 0.1629 | 0.2643 | 0.0244 | 5 | 4 |
| `enjoy_2` | i enjoyed a lot | He is going into the room | He is going into the room | He is going into the room | He is going into the room | 0.2420 | This place is beautiful | 0.2187 | 0.0233 | 0.0042 | 5 | 2 |
| `favour_4` | do me a favour | can i help you | can i help you | can i help you | can i help you | 0.3599 | you are welcome | 0.1901 | 0.1699 | 0.1713 | 5 | 5 |
| `fine_thank_4` | i am fine. thank you sir | This place is beautiful | This place is beautiful | This place is beautiful | This place is beautiful | 0.3466 | He is going into the room | 0.1979 | 0.1487 | 0.0165 | 5 | 5 |
| `food_3` | had your food | how can i trust you | how can i trust you | how can i trust you | how can i trust you | 0.1666 | you can do it | 0.1377 | 0.0289 | 0.0670 | 2 | 5 |
| `friend_3` | he she is my friend | we are all with you | we are all with you | we are all with you | we are all with you | 0.1397 | do me a favour | 0.1293 | 0.0104 | 0.0174 | 3 | 5 |
| `happen` | what happened | i am feeling cold | i am feeling cold | i am fine. thank you sir | i am feeling cold | 0.1868 | i am crying | 0.1222 | 0.0645 | 0.0160 | 3 | 5 |
| `hate_it` | i do not like it | try to understand | try to understand | try to understand | try to understand | 0.3882 | i do not like it | 0.1629 | 0.2253 | 0.1629 | 4 | 5 |
| `help_4` | can i help you | i promise | i promise | i promise | i promise | 0.3229 | i am fine. thank you sir | 0.1873 | 0.1356 | 0.0118 | 5 | 5 |
| `leave_4` | when will the train leave | i am very happy | i am very happy | i am very happy | i am very happy | 0.2223 | congratulations | 0.1248 | 0.0975 | 0.0439 | 5 | 4 |
| `pour_4` | pour some more water into the glass | i am fine. thank you sir | i am fine. thank you sir | you are welcome | i am fine. thank you sir | 0.1826 | i am fine. thank you sir | 0.1182 | 0.0643 | 0.0165 | 5 | 4 |
| `serve_4` | serve the food | i promise | i promise | i promise | i promise | 0.2481 | you are welcome | 0.1649 | 0.0832 | 0.0005 | 4 | 5 |
| `softly_4` | speak softly | you can do it | you can do it | you can do it | you can do it | 0.1698 | he is on the way | 0.1553 | 0.0145 | 0.0248 | 4 | 5 |
| `tell_him_3` | what did you tell him | you can do it | you can do it | you can do it | you can do it | 0.2621 | he is on the way | 0.0885 | 0.1736 | 0.0676 | 3 | 5 |
| `tired_4` | i am tired | i am feeling bored | i am feeling bored | i am feeling bored | i am feeling bored | 0.2472 | This place is beautiful | 0.2320 | 0.0152 | 0.1477 | 5 | 5 |
| `train_4` | he came by train | why are you angry | why are you angry | why are you angry | why are you angry | 0.2821 | i somehow got to know about it | 0.1098 | 0.1723 | 0.0396 | 5 | 5 |
| `truth_3` | tell me truth | i am suffering from fever | do not make me angry | do not make me angry | i am suffering from fever | 0.4349 | i am suffering from fever | 0.1834 | 0.2515 | 0.0658 | 4 | 5 |
| `way_3` | he is on the way | you can do it | you can do it | you can do it | you can do it | 0.3098 | he is on the way | 0.1865 | 0.1233 | 0.1865 | 2 | 5 |

## 3. Sequence length comparison

| Metric | Persistent errors (n=26) | Correct in 4B (n=33) | Median diff (err − correct) | Cohen's d | Cliff's delta |
|---|---|---|---:|---:|---:|
| Sequence length (frames) | 95.2692 ± 15.1936 (median 93.0000, IQR 84.7500–105.7500) | 101.0000 ± 20.2839 (median 101.0000, IQR 87.0000–113.0000) | -8.0000 | -0.3144 | -0.1935 |
| Duration (seconds, 25 fps) | 3.8108 ± 0.6077 (median 3.7200, IQR 3.3900–4.2300) | 4.0400 ± 0.8114 (median 4.0400, IQR 3.4800–4.5200) | -0.3200 | -0.3144 | -0.1935 |

Duration was computed as frame_count / fps_declared. All 61 validation clips report fps_declared = 25.0, and docs/isl-csltr-inspection-report.md documents a verified 25.00 fps source.

## 4. Landmark presence comparison

| Metric | Persistent errors (n=26) | Correct in 4B (n=33) | Median diff | Cohen's d | Cliff's delta |
|---|---|---|---:|---:|---:|
| Left hand present | 0.4146 ± 0.3182 (median 0.4406, IQR 0.1114–0.5570) | 0.3451 ± 0.2893 (median 0.3158, IQR 0.0822–0.6040) | 0.1248 | 0.2299 | 0.1573 |
| Right hand present | 0.6351 ± 0.1027 (median 0.6358, IQR 0.5850–0.6883) | 0.6547 ± 0.1363 (median 0.6757, IQR 0.5773–0.7619) | -0.0399 | -0.1594 | -0.1317 |
| Pose present | 1.0000 ± 0.0000 (median 1.0000, IQR 1.0000–1.0000) | 1.0000 ± 0.0000 (median 1.0000, IQR 1.0000–1.0000) | 0.0000 | N/A | 0.0000 |
| Valid normalization | 1.0000 ± 0.0000 (median 1.0000, IQR 1.0000–1.0000) | 1.0000 ± 0.0000 (median 1.0000, IQR 1.0000–1.0000) | 0.0000 | N/A | 0.0000 |
| Both hands present | 0.3066 ± 0.2469 (median 0.3405, IQR 0.0745–0.4576) | 0.2567 ± 0.2161 (median 0.2818, IQR 0.0205–0.3789) | 0.0587 | 0.2169 | 0.1329 |
| Neither hand present | 0.2569 ± 0.1315 (median 0.2609, IQR 0.2241–0.3522) | 0.2569 ± 0.1181 (median 0.2339, IQR 0.1818–0.3097) | 0.0270 | -0.0004 | 0.0828 |
| Left hand only | 0.1080 ± 0.1336 (median 0.0746, IQR 0.0288–0.1168) | 0.0884 ± 0.1210 (median 0.0429, IQR 0.0105–0.1210) | 0.0317 | 0.1548 | 0.1958 |
| Right hand only | 0.3286 ± 0.2283 (median 0.2986, IQR 0.1160–0.4987) | 0.3980 ± 0.2598 (median 0.3469, IQR 0.1683–0.6000) | -0.0483 | -0.2818 | -0.1585 |

- Clips where left hand is absent for the entire clip: persistent **2**, correct **5**.
- Clips where right hand is absent for the entire clip: persistent **0**, correct **0**.
- Clips where pose is absent for the entire clip: persistent **0**, correct **0**.
- Mean pattern shares (both / left-only / right-only / neither): persistent 0.3066 / 0.1080 / 0.3286 / 0.2569; correct 0.2567 / 0.0884 / 0.3980 / 0.2569.

## 5. Feature stability comparison

| Metric | Persistent errors (n=26) | Correct in 4B (n=33) | Median diff | Cohen's d | Cliff's delta |
|---|---|---|---:|---:|---:|
| Left hand: spatial spread | 0.8081 ± 0.1865 (median 0.8518, IQR 0.6880–0.8991) | 0.7838 ± 0.2161 (median 0.8047, IQR 0.5903–0.9649) | 0.0471 | 0.1197 | 0.0714 |
| Left hand: temporal variation | 0.4118 ± 0.1372 (median 0.4315, IQR 0.3295–0.5108) | 0.4421 ± 0.1436 (median 0.4551, IQR 0.3748–0.5287) | -0.0236 | -0.2160 | -0.0994 |
| Left hand: frame displacement | 0.1452 ± 0.1342 (median 0.1064, IQR 0.0672–0.1386) | 0.1459 ± 0.0812 (median 0.1301, IQR 0.0916–0.1848) | -0.0237 | -0.0061 | -0.2076 |
| Right hand: spatial spread | 0.4513 ± 0.1408 (median 0.4204, IQR 0.3598–0.5184) | 0.4216 ± 0.1539 (median 0.3747, IQR 0.3002–0.5193) | 0.0457 | 0.2002 | 0.1841 |
| Right hand: temporal variation | 0.4070 ± 0.1105 (median 0.4364, IQR 0.3422–0.4866) | 0.3918 ± 0.1193 (median 0.3465, IQR 0.2914–0.5101) | 0.0899 | 0.1313 | 0.0699 |
| Right hand: frame displacement | 0.1489 ± 0.0842 (median 0.1197, IQR 0.0960–0.1708) | 0.1241 ± 0.0858 (median 0.1035, IQR 0.0831–0.1347) | 0.0162 | 0.2907 | 0.2622 |
| Pose: spatial spread | 2.2902 ± 0.0422 (median 2.2854, IQR 2.2578–2.3264) | 2.3257 ± 0.0508 (median 2.3156, IQR 2.2963–2.3564) | -0.0302 | -0.7522 | -0.3963 |
| Pose: temporal variation | 0.3192 ± 0.0497 (median 0.3152, IQR 0.2921–0.3450) | 0.3184 ± 0.0694 (median 0.3116, IQR 0.2729–0.3528) | 0.0036 | 0.0125 | 0.0326 |
| Pose: frame displacement | 0.1642 ± 0.0251 (median 0.1669, IQR 0.1430–0.1790) | 0.1503 ± 0.0292 (median 0.1489, IQR 0.1339–0.1653) | 0.0180 | 0.5052 | 0.3019 |

Definitions:
- Spatial spread: mean over valid frames of the standard deviation across all landmark coordinates within a frame.
- Temporal variation: mean over coordinates of the standard deviation across valid frames.
- Frame displacement: mean over consecutive valid frame pairs of the average per-joint Euclidean displacement per frame.
- Frames with an absent articulator or invalid normalization are excluded. These values are in normalized, torso-centered units, not physical distances or anatomical angles.

## 6. Prediction confidence analysis (Experiment 4B)

| Confidence measure | Persistent errors (n=26) | Correct in 4B (n=33) | All 61 |
|---|---|---|---|
| Top-1 confidence | 0.2729 ± 0.0953 (median 0.2476, IQR 0.1902–0.3407) | 0.4478 ± 0.2109 (median 0.4107, IQR 0.2855–0.5708) | 0.3650 ± 0.1897 (median 0.3066, IQR 0.2223–0.4417) |
| Top-2 confidence | 0.1499 ± 0.0388 (median 0.1465, IQR 0.1192–0.1810) | 0.1432 ± 0.0805 (median 0.1258, IQR 0.0865–0.1967) | 0.1461 ± 0.0641 (median 0.1358, IQR 0.1098–0.1865) |
| Top-1 − top-2 margin | 0.1230 ± 0.0959 (median 0.1177, IQR 0.0286–0.1733) | 0.3046 ± 0.2654 (median 0.1910, IQR 0.0677–0.4615) | 0.2189 ± 0.2245 (median 0.1543, IQR 0.0555–0.3051) |
| True-class probability | 0.0503 ± 0.0555 (median 0.0246, IQR 0.0158–0.0661) | 0.4478 ± 0.2109 (median 0.4107, IQR 0.2855–0.5708) | N/A |

Softmax maximum probabilities are uncalibrated. No calibration evaluation was run, so these values are not calibrated probabilities.

## 7. Individual persistent error input characteristics

| Clip ID | True class | T (frames) | Duration (s) | Left % | Right % | Both % | Neither % | L disp | R disp | Pose disp | 4B top-1 conf |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `abuse_3` | do not abuse him | 128 | 5.12 | 40.62% | 58.59% | 24.22% | 25.00% | 0.4470 | 0.2349 | 0.1704 | 0.1647 |
| `agree_4` | i do not agree | 110 | 4.40 | 90.00% | 87.27% | 80.91% | 3.64% | 0.0615 | 0.0778 | 0.1413 | 0.1695 |
| `angry_4` | why are you angry | 99 | 3.96 | 68.69% | 68.69% | 59.60% | 22.22% | 0.0837 | 0.0712 | 0.1997 | 0.2003 |
| `bad_4` | you are bad | 73 | 2.92 | 2.74% | 47.95% | 0.00% | 49.32% | N/A | 0.1116 | 0.1509 | 0.2428 |
| `beautiful_3` | This place is beautiful | 95 | 3.80 | 55.79% | 67.37% | 46.32% | 23.16% | 0.1404 | 0.1721 | 0.2026 | 0.2958 |
| `become_4` | what do you want to become | 92 | 3.68 | 2.17% | 71.74% | 1.09% | 27.17% | N/A | 0.1305 | 0.1594 | 0.4622 |
| `crying_4` | why are you crying | 91 | 3.64 | 49.45% | 61.54% | 46.15% | 35.16% | 0.0774 | 0.2418 | 0.2035 | 0.2133 |
| `dare_4` | how dare you | 79 | 3.16 | 54.43% | 62.03% | 25.32% | 8.86% | 0.0691 | 0.2744 | 0.1380 | 0.4069 |
| `disappointed_4` | why are you disappointed | 99 | 3.96 | 13.13% | 57.58% | 7.07% | 36.36% | 0.0182 | 0.1266 | 0.1685 | 0.4272 |
| `enjoy_2` | i enjoyed a lot | 83 | 3.32 | 55.42% | 54.22% | 44.58% | 34.94% | 0.4293 | 0.0950 | 0.1808 | 0.2420 |
| `favour_4` | do me a favour | 87 | 3.48 | 65.52% | 66.67% | 56.32% | 24.14% | 0.0672 | 0.0988 | 0.1263 | 0.3599 |
| `fine_thank_4` | i am fine. thank you sir | 102 | 4.08 | 91.18% | 76.47% | 68.63% | 0.98% | 0.0593 | 0.0877 | 0.1403 | 0.3466 |
| `food_3` | had your food | 87 | 3.48 | 2.30% | 74.71% | 0.00% | 22.99% | N/A | 0.0791 | 0.1257 | 0.1666 |
| `friend_3` | he she is my friend | 76 | 3.04 | 14.47% | 55.26% | 9.21% | 39.47% | 0.1190 | 0.1427 | 0.1725 | 0.1397 |
| `happen` | what happened | 94 | 3.76 | 47.87% | 62.77% | 40.43% | 29.79% | 0.0484 | 0.1329 | 0.1737 | 0.1868 |
| `hate_it` | i do not like it | 105 | 4.20 | 10.48% | 62.86% | 8.57% | 35.24% | 0.1276 | 0.2002 | 0.1676 | 0.3882 |
| `help_4` | can i help you | 92 | 3.68 | 45.65% | 67.39% | 33.70% | 20.65% | 0.0583 | 0.1354 | 0.1662 | 0.3229 |
| `leave_4` | when will the train leave | 107 | 4.28 | 34.58% | 52.34% | 27.10% | 40.19% | 0.1547 | 0.4425 | 0.1868 | 0.2223 |
| `pour_4` | pour some more water into the glass | 92 | 3.68 | 100.00% | 34.78% | 34.78% | 0.00% | 0.1057 | 0.0837 | 0.2145 | 0.1826 |
| `serve_4` | serve the food | 125 | 5.00 | 40.00% | 70.40% | 34.40% | 24.00% | 0.1346 | 0.2578 | 0.1725 | 0.2481 |
| `softly_4` | speak softly | 84 | 3.36 | 0.00% | 64.29% | 0.00% | 35.71% | N/A | 0.1064 | 0.1375 | 0.1698 |
| `tell_him_3` | what did you tell him | 106 | 4.24 | 0.00% | 68.87% | 0.00% | 31.13% | N/A | 0.0993 | 0.1493 | 0.2621 |
| `tired_4` | i am tired | 74 | 2.96 | 94.59% | 74.32% | 71.62% | 2.70% | 0.1386 | 0.1128 | 0.1258 | 0.2472 |
| `train_4` | he came by train | 106 | 4.24 | 53.77% | 60.38% | 38.68% | 24.53% | 0.4850 | 0.1668 | 0.1647 | 0.2821 |
| `truth_3` | tell me truth | 73 | 2.92 | 42.47% | 64.38% | 38.36% | 31.51% | 0.1182 | 0.0837 | 0.1819 | 0.4349 |
| `way_3` | he is on the way | 118 | 4.72 | 2.54% | 58.47% | 0.00% | 38.98% | 0.1064 | 0.1046 | 0.1479 | 0.3098 |

## 8. Statistical comparison and interpretation

The 26 persistent errors and 33 correctly classified clips are selected based on model outcomes. The comparison is exploratory and post-hoc. No significance test was run and no causal claim is made. Effect sizes (Cohen's d, Cliff's delta) are descriptive only.

### 8.1 Are persistent errors associated with shorter or longer sequences?

Persistent errors have slightly shorter sequences: mean 95.27 frames (median 93.0) vs 101.00 frames (median 101.0) for correct clips; Cohen's d = -0.3144, Cliff's delta = -0.1935. The distributions overlap heavily, so no clear length separation is established.

### 8.2 Are missing hands or pose landmarks more common among persistent errors?

No clear missing-hand pattern: left-hand presence mean 0.4146 vs 0.3451 (Cliff's delta 0.1573), right-hand presence mean 0.6351 vs 0.6547 (Cliff's delta -0.1317), and neither-hand presence mean 0.2569 vs 0.2569 (Cliff's delta 0.0828). Pose and normalization indicators are 1.0 for every frame in all 61 clips.

### 8.3 Are persistent errors associated with unusual motion variability?

Hand motion differences are small: left hand mean frame displacement 0.1452 vs 0.1459 (d = -0.0061), right hand 0.1489 vs 0.1241 (d = 0.2907). Pose spatial spread shows a descriptive difference (d = -0.7522) and pose frame displacement shows d = 0.5052, but absolute pose differences are small in normalized units and this is exploratory.

### 8.4 Does Experiment 4B assign low or high confidence to persistent errors?

Persistent errors receive lower top-1 confidence (mean 0.2729, median 0.2476) than correct clips (mean 0.4478, median 0.4107); Cohen's d = -1.0283, Cliff's delta = -0.5315. Top-1 minus top-2 margin mean is 0.1230 vs 0.3046 (d = -0.87). These are uncalibrated softmax scores, not calibrated probabilities.

### 8.5 Which measurable characteristics deserve further investigation?

The largest descriptive input-level effect sizes are in pose spatial spread and pose frame displacement; sequence length and hand-presence differences are small. Because groups are selected by model outcome and the split has one clip per class and one signer, these characteristics need replication on more signers before being treated as error drivers.

### 8.6 What should Experiment 5B test?

Experiment 5B should run a controlled multi-seed robustness check of Experiment 4B on Signer 6, because the +1 clip lead is within this split's resolution floor and only one seed exists. It should not introduce a new augmentation technique based on these weak and exploratory input associations.

**No-clear-pattern statement:** No strong or consistent input-level pattern separates persistent errors from correct clips for sequence length, hand presence, or hand motion variability. Confidence is the clearest descriptive separation, but confidence is a model output, not an input property.

- Do not add a new augmentation technique based on these associations; no clear sequence-length, missing-hand, or motion-variability pattern is established.
- Experiment 5B should test the robustness of Experiment 4B on Signer 6 with multiple seeds and check whether the +1 clip advantage is stable, because this split cannot resolve small differences.
- If input-level work continues, investigate per-sample temporal alignment/tempo on the persistent errors with a documented frame-rate reference, and verify findings on additional signers without opening Signer 7 before final selection.
- Keep Signer 7 sealed until final model selection is complete.

## 9. Limitations

- Small groups: 26 persistent errors and 33 correctly classified clips from a single signer (Signer 6), with one clip per class.
- Groups are selected by model outcome, so all comparisons are exploratory and post-hoc.
- No statistical significance is claimed. Effect sizes are descriptive only.
- Softmax confidence is uncalibrated; it is not a calibrated probability.
- Coordinates are normalized torso-centered units. Feature stability values are not physical distances or anatomical measurements.
- Some feature statistics depend on detection quality: when an articulator is missing, that frame is excluded, which can change the effective number of frames.
- Pose and normalization indicators are 1.0 for all frames in all 61 validation clips, so those presence ratios have no variance on this split.
- A single random seed (42) exists per experiment; no multi-seed variance is available.

## 10. Execution record

- `scripts/persistent_error_input_analysis.py (temporary diagnostic script; read-only inference and input diagnostics on Signer 6 validation; removed after generating the two report artifacts so Git changes are limited to those two artifacts)`
