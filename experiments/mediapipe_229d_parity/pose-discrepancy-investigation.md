# Controlled Pose-Landmark Discrepancy Investigation

## Verdict

**INCONCLUSIVE**

Exact same-frame identity was established for 29 shared PNG frames. The investigation identifies the exact source frame and landmark responsible for the largest discrepancy, but no numerical acceptance threshold is established.

## Maximum discrepancy

The maximum 229D feature difference was:

- Feature index: `223`
- Source frame: `690`
- Timestamp: `23000.21570926143 ms`
- Pose landmark: `32` (`right_foot_index`)
- Axis: `y`
- 229D normalized feature difference: `2.788853645324707`

Raw coordinates:

| Pipeline | x | y | z | visibility | presence |
|---|---:|---:|---:|---:|---:|
| Python | 0.47793930768966675 | 1.727856993675232 | -0.564177393913269 | 0.025158580392599106 | 0.0122647350654006 |
| Browser | 0.450511634349823 | 0.9980148077011108 | -0.5023466348648071 | 0.024818630889058113 | 0.059500642120838165 |
| Absolute difference | 0.02742767333984375 | 0.7298421859741211 | 0.061830759048461914 | 0.000339949503540993 | 0.047235906055397565 |

Normalization:

| Pipeline | Center `(cx, cy)` | Scale |
|---|---|---:|
| Python | `(0.5112821459770203, 0.69805708527565)` | `0.25128309006027233` |
| Browser | `(0.5093447268009186, 0.6948528289794922)` | `0.23154282036921023` |

Normalized y:

- Python: `4.098166465759277`
- Browser: `1.3093128204345703`
- Difference: `2.788853645324707`

The existing formula is identical in both pipelines:

```text
y_norm = (y - cy) / max(scale, 1e-4)
```

The large feature difference is therefore caused by raw pose y difference plus differing torso scale, not by a different normalization formula.

## Affected 229D index mapping

The investigated range `177:224` maps to pose landmarks 17–32:

| Feature index | Pose index | Pose name | Axis |
|---|---:|---|---|
| 177 | 17 | left_pinky | x |
| 178 | 17 | left_pinky | y |
| 179 | 17 | left_pinky | z |
| 180 | 18 | right_pinky | x |
| 181 | 18 | right_pinky | y |
| 182 | 18 | right_pinky | z |
| 183 | 19 | left_index | x |
| 184 | 19 | left_index | y |
| 185 | 19 | left_index | z |
| 186 | 20 | right_index | x |
| 187 | 20 | right_index | y |
| 188 | 20 | right_index | z |
| 189 | 21 | left_thumb | x |
| 190 | 21 | left_thumb | y |
| 191 | 21 | left_thumb | z |
| 192 | 22 | right_thumb | x |
| 193 | 22 | right_thumb | y |
| 194 | 22 | right_thumb | z |
| 195 | 23 | left_hip | x |
| 196 | 23 | left_hip | y |
| 197 | 23 | left_hip | z |
| 198 | 24 | right_hip | x |
| 199 | 24 | right_hip | y |
| 200 | 24 | right_hip | z |
| 201 | 25 | left_knee | x |
| 202 | 25 | left_knee | y |
| 203 | 25 | left_knee | z |
| 204 | 26 | right_knee | x |
| 205 | 26 | right_knee | y |
| 206 | 26 | right_knee | z |
| 207 | 27 | left_ankle | x |
| 208 | 27 | left_ankle | y |
| 209 | 27 | left_ankle | z |
| 210 | 28 | right_ankle | x |
| 211 | 28 | right_ankle | y |
| 212 | 28 | right_ankle | z |
| 213 | 29 | left_heel | x |
| 214 | 29 | left_heel | y |
| 215 | 29 | left_heel | z |
| 216 | 30 | right_heel | x |
| 217 | 30 | right_heel | y |
| 218 | 30 | right_heel | z |
| 219 | 31 | left_foot_index | x |
| 220 | 31 | left_foot_index | y |
| 221 | 31 | left_foot_index | z |
| 222 | 32 | right_foot_index | x |
| 223 | 32 | right_foot_index | y |

Feature index 224 is pose landmark 32 z and is outside the requested `177:224` range. The complete per-feature mapping and per-frame values are in `pose_discrepancy_investigation.json`.

## Concentration

The largest raw-coordinate discrepancies were concentrated in:

- Frame 690: lower-body landmarks 26–32, especially right foot index 32 y.
- Frame 510: hand/finger landmarks 17 and 21, especially x/z.
- Frame 750: lower-body/foot landmarks, especially 31 z.

The affected landmark group includes:

- Hand/finger landmarks 17–22.
- Hips 23–24.
- Legs 25–28.
- Feet 29–32.

The complete machine-readable report includes per-landmark and per-region metrics, visibility, and presence.

Region concentration:

| Region | Pose indices | Raw MAE | Raw max | Normalized MAE | Normalized max | Low-visibility landmark-frame pairs |
|---|---|---:|---:|---:|---:|---:|
| Hand/finger | 17–22 | 0.0144921 | 0.2632859 | 0.0480135 | 0.8354423 | 61 |
| Hips | 23–24 | 0.0043173 | 0.0440624 | 0.0144923 | 0.1774714 | 58 |
| Legs | 25–28 | 0.0147578 | 0.6099067 | 0.0523768 | 2.3037707 | 116 |
| Feet | 29–32 | 0.0191292 | 0.7298422 | 0.0705672 | 2.7888536 | 116 |

All 29 frames had low visibility and low presence for every leg and foot landmark in the affected range. Both hip landmarks were low visibility in all 29 frames; low presence occurred in 57 of 58 hip landmark-frame pairs. The hand/finger group had 61 low-visibility landmark-frame pairs and 45 low-presence landmark-frame pairs.

## Output type and ordering

Verified:

- Python uses `pose_landmarks`.
- Browser uses `pose_landmarks`.
- Both use normalized image coordinates.
- Both produce 33 landmarks.
- Both use the same model asset hash.
- The controlled bundle supplies identical PNG bytes.

Not established:

- Exact browser/Python runtime numerical equivalence.
- Exact semantic pose-index parity beyond the common MediaPipe index convention.
- Whether browser PNG decode and Python OpenCV PNG decode produce bit-identical pixels.

## Likely causes

1. Raw pose coordinates differ before normalization.
2. The largest discrepancy occurs in a low-visibility/low-presence foot landmark.
3. Python/browser torso scale differs, amplifying the raw y discrepancy.
4. Browser and Python use separate image decode and MediaPipe runtimes.

These are evidence-supported hypotheses, not proven causality.

## Remaining uncertainties

- No numerical acceptance threshold is established.
- The controlled schedule covers 29 source frames, not all 853.
- Browser/Python runtime parity is not established.
- Pixel-decoder parity is not independently measured.
- No model training or evaluation was performed.

See [`pose_discrepancy_investigation.json`](./pose_discrepancy_investigation.json).
