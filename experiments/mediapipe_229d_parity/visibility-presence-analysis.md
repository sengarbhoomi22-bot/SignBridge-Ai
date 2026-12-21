# Pose Visibility and Presence Discrepancy Analysis

## Verdict

**INCONCLUSIVE**

This analysis determines whether pose coordinate discrepancies are associated with low visibility/presence or indicate a systematic runtime difference. It does not establish a pass/fail because no numerical acceptance threshold exists.

## Methodology

The analysis uses the existing 29-frame controlled PNG bundle and matching browser records:

- Source frame index and timestamp are exact.
- Raw error: `abs(python_raw - browser_raw)`.
- Normalized error: `abs(python_normalized - browser_normalized)`.
- Visibility grouping uses the mean of Python and browser visibility:
  - High: `>= 0.75`
  - Medium: `0.50 <= mean < 0.75`
  - Low: `< 0.50`
- Presence grouping uses the mean of Python and browser presence with the same boundaries.
- Region groups:
  - Upper body: indices 0–16.
  - Hand/finger: 17–22.
  - Hips: 23–24.
  - Legs: 25–28.
  - Feet: 29–32.

Metrics include MAE, RMSE, median, 95th percentile, and maximum.

The machine-readable report is [`visibility_presence_analysis.json`](./visibility_presence_analysis.json).

## Numerical results

### Visibility groups

Visibility is the mean of Python and browser visibility for each coordinate:

| Visibility group | Count | Raw MAE | Raw RMSE | Raw median | Raw p95 | Raw max | Normalized MAE | Normalized RMSE | Normalized median | Normalized p95 | Normalized max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| High (`>=0.75`) | 1458 | 0.0088761 | 0.0184721 | 0.0017511 | 0.0442435 | 0.1298988 | 0.0312924 | 0.0655227 | 0.0071978 | 0.1506111 | 0.4113868 |
| Medium (`0.50–0.75`) | 288 | 0.0184613 | 0.0400405 | 0.0044641 | 0.0768870 | 0.2632859 | 0.0611216 | 0.1266550 | 0.0198153 | 0.2380472 | 0.8354423 |
| Low (`<0.50`) | 1125 | 0.0121338 | 0.0482621 | 0.0032413 | 0.0380738 | 0.7298422 | 0.0432017 | 0.1779033 | 0.0107515 | 0.1309965 | 2.7888536 |

The low-visibility group contains the largest raw and normalized outlier, but its MAE and median are lower than the medium group. This is not a simple monotonic visibility/error relationship.

### Presence groups

Presence is the mean of Python and browser presence:

| Presence group | Count | Raw MAE | Raw RMSE | Raw median | Raw p95 | Raw max | Normalized MAE | Normalized RMSE | Normalized median | Normalized p95 | Normalized max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| High (`>=0.75`) | 1662 | 0.0086139 | 0.0175609 | 0.0017813 | 0.0434862 | 0.0909794 | 0.0303130 | 0.0622434 | 0.0073918 | 0.1451640 | 0.3882212 |
| Medium (`0.50–0.75`) | 102 | 0.0254540 | 0.0577571 | 0.0060169 | 0.1555511 | 0.2632859 | 0.0824842 | 0.1841023 | 0.0205653 | 0.4913528 | 0.8354423 |
| Low (`<0.50`) | 1107 | 0.0135466 | 0.0496311 | 0.0036849 | 0.0450143 | 0.7298422 | 0.0479094 | 0.1818035 | 0.0132537 | 0.1658186 | 2.7888536 |

Presence shows the same pattern: the low group contains the global maximum, but the medium group has the largest MAE and p95.

### Region groups

| Region | Count | Raw MAE | Raw RMSE | Raw median | Raw p95 | Raw max | Normalized MAE | Normalized RMSE | Normalized median | Normalized p95 | Normalized max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Upper body (0–16) | 1479 | 0.0079784 | 0.0175857 | 0.0014522 | 0.0430463 | 0.1838723 | 0.0280325 | 0.0615364 | 0.0060865 | 0.1450528 | 0.5812385 |
| Hand/finger (17–22) | 522 | 0.0144921 | 0.0318368 | 0.0035486 | 0.0673951 | 0.2632859 | 0.0480135 | 0.1027992 | 0.0129924 | 0.1987186 | 0.8354423 |
| Hips (23–24) | 174 | 0.0043173 | 0.0079726 | 0.0018969 | 0.0171561 | 0.0440624 | 0.0144923 | 0.0270868 | 0.0067956 | 0.0537985 | 0.1774714 |
| Legs (25–28) | 348 | 0.0147578 | 0.0494944 | 0.0054440 | 0.0445827 | 0.6099067 | 0.0523768 | 0.1809665 | 0.0188874 | 0.1624731 | 2.3037707 |
| Feet (29–32) | 348 | 0.0191292 | 0.0704986 | 0.0062043 | 0.0555471 | 0.7298422 | 0.0705672 | 0.2617585 | 0.0246539 | 0.1895196 | 2.7888536 |

The feet region has the largest MAE and maximum. Legs are also strongly discrepant. Hips are smallest. Upper body is comparatively close.

### High-visibility large errors

The largest raw errors among high-visibility coordinates were:

| Frame | Landmark | Axis | Raw error | Visibility mean | Presence mean |
|---|---|---|---:|---:|---:|
| 510 | left_elbow | z | 0.1298988 | 0.8201558 | 0.5845061 |
| 690 | left_wrist | x | 0.0909794 | 0.8085693 | 0.9551769 |
| 690 | left_thumb | x | 0.0888572 | 0.7797925 | 0.9545410 |
| 690 | right_elbow | y | 0.0856297 | 0.9075351 | 0.9516623 |
| 810 | right_elbow | y | 0.0829027 | 0.8838522 | 0.1164540 |
| 600 | right_index | z | 0.0824039 | 0.8075374 | 0.9937373 |
| 690 | left_pinky | z | 0.0810701 | 0.7785814 | 0.9349136 |
| 540 | right_ear | z | 0.0788942 | 0.9999313 | 0.9999100 |
| 540 | right_pinky | z | 0.0780181 | 0.7513980 | 0.9911022 |
| 810 | left_pinky | z | 0.0768078 | 0.7575479 | 0.0076671 |

This demonstrates that large raw-coordinate discrepancies persist in high-visibility landmarks, including upper-body and hand/finger landmarks. It supports a runtime/systematic difference hypothesis, not exclusively low-visibility behavior.

### Center and scale correlations

Pearson correlations across 29 frames:

| Correlation | Value |
|---|---:|
| Center x difference vs raw MAE | 0.4565577 |
| Center y difference vs raw MAE | 0.4669790 |
| Scale difference vs raw MAE | 0.8470809 |
| Center x difference vs normalized 229D MAE | 0.4931333 |
| Center y difference vs normalized 229D MAE | 0.4166980 |
| Scale difference vs normalized 229D MAE | 0.8871588 |

The strong scale-difference correlation suggests that differing torso scales amplify coordinate errors after normalization. Center differences have a weaker correlation.

### Frame consistency

Highest raw-MAE frames:

| Frame | Raw MAE | Raw max |
|---|---:|---:|
| 690 | 0.0666441 | 0.7298422 |
| 510 | 0.0288682 | 0.2632859 |
| 540 | 0.0204775 | 0.0788942 |
| 420 | 0.0200909 | 0.1148506 |
| 750 | 0.0161468 | 0.1289717 |

Highest normalized 229D MAE frames:

| Frame | Normalized MAE | Normalized max |
|---|---:|---:|
| 690 | 0.1253668 | 2.7888536 |
| 510 | 0.0400885 | 0.8354423 |
| 540 | 0.0371999 | 0.2853301 |
| 600 | 0.0263020 | 0.3054695 |
| 420 | 0.0262878 | 0.3507508 |

Errors recur across multiple frames, especially 690 and 510. This supports a systematic runtime difference rather than a single isolated bad frame, though the 29-frame sample is small.

## Interpretation

The evidence does not support an exclusively low-visibility explanation:

- Low visibility has the largest outlier, but the medium group has the highest MAE.
- High-visibility coordinates still contain maximum raw errors up to 0.1298988 and normalized errors up to 0.4113868.
- Large errors occur in multiple frames and in upper-body, hand/finger, and lower-body landmarks.
- Scale differences correlate strongly with raw and normalized error.

The evidence supports a likely systematic Python/browser inference difference, amplified by scale normalization, but does not prove runtime causality or compatibility.

No threshold is invented.

No threshold is invented.
