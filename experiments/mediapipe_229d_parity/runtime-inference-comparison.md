# Controlled MediaPipe Runtime Inference Comparison

## Verdict

**FAIL**

Python default and Python explicit CPU are exactly identical across all 29 shared frames. Both Python configurations differ reproducibly from browser CPU under the predeclared 6P coordinate gates.

## Predeclared tolerances

The following 6P proposed coordinate gates are predeclared before comparison:

- Raw normalized coordinate MAE `<= 0.002`
- Raw normalized coordinate RMSE `<= 0.005`
- Raw normalized coordinate p95 `<= 0.01`
- Raw normalized coordinate maximum `<= 0.05`

The same gates are applied to normalized 229D pose coordinates.

Exact frame identity, pose count, landmark count, finite values, and indicator equality are required.

These are research gates, not validated production tolerances.

## Configurations

Python default:

- MediaPipe `0.10.21`
- Delegate unset
- VIDEO mode
- One pose
- 0.5 detection/presence/tracking confidence
- Segmentation disabled

Python explicit CPU:

- MediaPipe `0.10.21`
- `BaseOptions.Delegate.CPU`
- VIDEO mode
- Same pose options

Browser CPU:

- Tasks Vision `1.5.0`
- `baseOptions.delegate = "CPU"`
- VIDEO mode
- Same pose options

## Input

The controlled bundle contains 29 shared PNG frames at source indices:

```text
0, 30, 60, ..., 840
```

The same PNG bytes, dimensions, source index, timestamp, and model asset are used.

## Comparison

The script compares:

- Python default vs Python explicit CPU
- Python default vs browser CPU
- Python explicit CPU vs browser CPU

It reports:

- Pose count
- Landmark count
- Per-landmark x/y/z errors
- Visibility/presence
- P95 and maximum errors
- Normalized 229D pose differences
- Indicator differences
- Frame identity

## Results

Python default vs Python explicit CPU:

- 29/29 frames paired.
- Raw MAE/RMSE/p95/max: `0 / 0 / 0 / 0`.
- Normalized pose MAE/RMSE/p95/max: `0 / 0 / 0 / 0`.
- Every threshold passed.

Python default vs browser CPU:

- Raw MAE/RMSE/p95/max:
  `0.0111141640 / 0.0353102883 / 0.0444792993 / 0.7298421859741211`.
- Normalized 229D pose MAE/RMSE/p95/max:
  `0.0389513367 / 0.1272451071 / 0.1517598629 / 2.788853645324707`.
- All four raw and all four normalized thresholds failed.

Python explicit CPU vs browser CPU:

- The metrics are identical to Python default vs browser CPU.
- Raw MAE/RMSE/p95/max:
  `0.0111141640 / 0.0353102883 / 0.0444792993 / 0.7298421859741211`.
- Normalized 229D pose MAE/RMSE/p95/max:
  `0.0389513367 / 0.1272451071 / 0.1517598629 / 2.788853645324707`.

Region summary for both Python-versus-browser comparisons:

| Region | Raw MAE | Raw RMSE | Raw p95 | Raw max | Normalized MAE | Normalized RMSE | Normalized p95 | Normalized max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Upper body | 0.0079784 | 0.0175857 | 0.0430463 | 0.1838723 | 0.0280325 | 0.0615364 | 0.1450528 | 0.5812385 |
| Hand/finger | 0.0144921 | 0.0318368 | 0.0673951 | 0.2632859 | 0.0480135 | 0.1027992 | 0.1987186 | 0.8354423 |
| Hips | 0.0043173 | 0.0079726 | 0.0171561 | 0.0440624 | 0.0144923 | 0.0270868 | 0.0537985 | 0.1774714 |
| Legs | 0.0147578 | 0.0494944 | 0.0445827 | 0.6099067 | 0.0523768 | 0.1809665 | 0.1624731 | 2.3037707 |
| Feet | 0.0191292 | 0.0704986 | 0.0555471 | 0.7298422 | 0.0705672 | 0.2617585 | 0.1895196 | 2.7888536 |

The largest discrepancy is pose landmark 32 (`right_foot_index`) y at source frame 690.

## Interpretation

The Python default and Python explicit CPU configurations are numerically identical on the 29 shared frames. This isolates the observed discrepancy from Python delegate selection.

Both Python configurations differ reproducibly from browser CPU under the predeclared gates. The strongest differences are in feet and legs, with additional discrepancies in hands and upper-body landmarks.

This is evidence of a runtime discrepancy, not proof that browser or Python is semantically correct. Pixel parity, same-frame identity, and timestamp parity do not eliminate runtime implementation differences.

## Limitations

- Browser CPU/XNNPACK behavior is not equivalent to Python CPU by definition.
- Python default delegate is unknown until runtime evidence is recorded.
- A 29-frame sample cannot establish universal runtime parity.
- No model training or evaluation was performed.
