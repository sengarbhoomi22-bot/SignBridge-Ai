# MediaPipe Coordinate and Preprocessing Parity Investigation

## Verdict

**INCONCLUSIVE**

The exact training preprocessing formulas are verified from implementation. The browser output can reproduce the raw landmark fields and category labels, but the repository does not contain evidence that browser and Python runtimes produce the same semantic landmark coordinates or exact handedness/mirroring behavior. Therefore the browser output is **not ready** for direct 229D parity without a controlled isolated prototype.

This report is read-only. It does not implement a conversion.

## 1. Complete training preprocessing flow

The source path is [`scripts/preprocess_isl_csltr.py`](../scripts/preprocess_isl_csltr.py):

1. Open the source video with OpenCV.
2. Read declared FPS and frame dimensions.
3. Apply a 90-degree clockwise rotation exactly once for verified Signers 1/2 when the original frame is landscape.
4. Convert each frame from BGR to RGB.
5. Build an `mp.Image` in `SRGB`.
6. Run Pose Landmarker in `VIDEO` mode.
7. Run Hand Landmarker in `VIDEO` mode.
8. Select pose result `pose_landmarks[0]`.
9. Assign hands by `handedness[0].category_name`:
   - `"Left"` -> left slot.
   - `"Right"` -> right slot.
10. Compute the torso anchor and scale.
11. Normalize all present landmarks.
12. Build `[m_left, m_right, m_pose, m_norm]`.
13. Flatten into the Candidate B 229D vector.

The Python landmarker configuration is in `create_landmarkers()`:

- Hand: `VIDEO`, `num_hands=2`, detection/presence/tracking thresholds `0.50`.
- Pose: `VIDEO`, detection/presence/tracking thresholds `0.50`, segmentation masks disabled.

The frame timestamp is `int(frame_idx * (1000.0 / fps_declared))`. The source code uses the declared OpenCV FPS rather than independently verified source PTS.

## 2. Exact normalization formulas

### 2.1 Shoulder anchor

For pose landmarks 11 and 12:

```text
dx = p12.x - p11.x
dy = p12.y - p11.y
distance = sqrt(dx² + dy²)
center = ((p11.x + p12.x) / 2, (p11.y + p12.y) / 2)
scale = distance
```

The shoulder branch is accepted only when `distance >= 0.05`.

It returns:

```text
m_norm = 1.0
reference_code = 0
stale_gap = 0
```

**VERIFIED** from `compute_normalization_anchor()` lines 211–220.

### 2.2 Hip fallback

For pose landmarks 23 and 24:

```text
hip_distance = sqrt((p24.x - p23.x)² + (p24.y - p23.y)²)
center = ((p23.x + p24.x) / 2, (p23.y + p24.y) / 2)
scale = hip_distance * HIP_SCALING_HEURISTIC
```

`HIP_SCALING_HEURISTIC` is `1.25`.

The hip branch is accepted only when `hip_distance >= 0.04`.

It returns:

```text
m_norm = 0.0
reference_code = 1
stale_gap = 0
```

**VERIFIED** from lines 223–232.

### 2.3 Temporal fallback

If shoulder and hip branches fail and a previous anchor exists:

```text
center = previous_center
scale = previous_scale
```

This is allowed only while `stale_gap_count < MAX_STALE_NORMALIZATION_GAP`.

`MAX_STALE_NORMALIZATION_GAP` is `5`.

It returns:

```text
m_norm = 0.0
reference_code = 2
stale_gap = stale_gap_count + 1
```

**VERIFIED** from lines 234–237.

### 2.4 Frame-center fallback

If no valid prior anchor is available or the gap has expired:

```text
center = (0.5, 0.5)
scale = 0.20
m_norm = 0.0
reference_code = 3
stale_gap = stale_gap_count + 1
```

**VERIFIED** from lines 239–240.

### 2.5 Coordinate normalization

For every present landmark:

```text
x_norm = (x - center_x) / max(scale, 1e-4)
y_norm = (y - center_y) / max(scale, 1e-4)
z_norm = z / max(scale, 1e-4)
```

This formula applies identically to pose and both hands.

The implementation does **not** subtract the center from z. It only scales z.

The preprocessing comment describes hand z as wrist-relative depth.

**VERIFIED** from `normalize_coordinates()` lines 243–283.

### 2.6 Coordinate origin and reference

- The origin is not a physical world origin.
- The x/y origin is the selected torso anchor midpoint.
- The scale is shoulder distance, hip-derived estimate, previous anchor, or fixed `0.20`.
- z retains its MediaPipe source convention and is scaled, not translated.

**VERIFIED** for the implementation.

**INCONCLUSIVE** for whether browser and Python MediaPipe z conventions are identical.

## 3. Landmark ordering and indexing

### 3.1 Hand ordering

Each hand list is expected to contain 21 landmarks in MediaPipe hand order.

The Python code:

- Does not reorder landmarks.
- Uses `enumerate(hand_landmarks[:21])`.
- Flattens each hand as 21 `(x, y, z)` triples.

The 229D layout is:

```text
left[0:63]  = 21 × 3
right[63:126] = 21 × 3
```

The browser currently uses the same 21 landmark array for drawing, but does not assign it to a training slot.

**VERIFIED** for Python source ordering.

**INCONCLUSIVE** for browser/Python semantic parity of each hand landmark index.

### 3.2 Pose ordering

The Python code:

- Does not reorder pose landmarks.
- Uses `pose_landmarks[:33]`.
- Uses indices 11/12 and 23/24 for torso normalization.
- Flattens the full pose into `126:225`.

The browser has 33 pose landmarks and the current code uses a local pose connection table, but it does not independently verify semantic index mapping.

**VERIFIED** for Python source ordering.

**INCONCLUSIVE** for browser/Python semantic parity of pose indices 11/12/23/24.

## 4. Hand slot assignment

The Python code zips:

```text
hand_landmarks with handedness
```

For each result:

```text
category_name == "Left"  -> left_lms
category_name == "Right" -> right_lms
```

The current browser code reads `handResult.handedness` for diagnostics but does not assign a detected hand to a 229D left/right slot.

The browser Tasks API declares that handedness labels correspond to the subject's hands, not the viewer, and that a horizontally mirrored input can invert labels.

**VERIFIED** for Python assignment logic.

**INCONCLUSIVE** for browser input mirroring and subject/viewer semantics in the current frontend.

## 5. Missingness and indicators

The existing pipeline:

- Starts each hand block as zeros.
- Starts pose as zeros.
- Sets `m_left`, `m_right`, `m_pose`, and `m_norm` separately.
- Writes the indicator block `[m_left, m_right, m_pose, m_norm]`.

Indicator meanings:

| Indicator | Existing meaning |
|---|---|
| `m_left` | Left hand detected and labeled |
| `m_right` | Right hand detected and labeled |
| `m_pose` | Pose result exists |
| `m_norm` | Shoulder-derived normalization anchor was valid |

The browser current code:

- Uses empty arrays for missing hands and pose.
- Does not create indicators.
- Does not zero-fill training blocks.
- Does not fabricate coordinates.

**VERIFIED** for existing missingness semantics.

**VERIFIED** for browser empty-result behavior in the live diagnostic.

**INCONCLUSIVE** for a future conversion because no mapping implementation exists.

## 6. Python versus browser MediaPipe

### 6.1 Runtime and asset versions

- Python dependency: `mediapipe==0.10.21`.
- Browser package: `@mediapipe/tasks-vision@1.5.0`.
- Python model assets:
  - Hand: `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1`
  - Pose: `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`
- Browser model assets have the same hashes as the Python assets.

**VERIFIED** for dependency declarations and asset hashes.

**UNKNOWN** for exact Python/browser runtime output parity.

### 6.2 Image versus world coordinates

The existing Python preprocessing uses `pose_landmarks` and `hand_landmarks`, not world landmarks.

The browser Tasks API exposes:

- Normalized image landmarks.
- World landmarks.

The current browser code uses normalized image landmarks only.

**VERIFIED** for current usage.

**INCONCLUSIVE** for whether world coordinates could support a future transform.

### 6.3 Handedness

The browser Tasks API declares:

- Labels correspond to the subject's hands, not the viewer.
- Horizontally mirrored input can invert labels.

The frontend preview uses CSS `scale-x-[-1]` for display. This is display mirroring, not evidence that the model input was mirrored.

**VERIFIED** for API declaration and current CSS behavior.

**INCONCLUSIVE** for actual model-input mirroring and anatomical label equivalence.

### 6.4 Visibility and presence

The browser normalized landmark type exposes:

- `visibility`.
- Optional `presence`.

The existing Python preprocessing currently does not store per-landmark visibility/presence.

**VERIFIED** from the browser type declarations and current Python code.

**INCONCLUSIVE** whether browser presence fields are available for every model/output in the current runtime.

### 6.5 Pose and hand ordering

Both runtimes use MediaPipe model assets with identical hashes, but exact runtime parity is not established.

**UNKNOWN** for exact browser/Python landmark-index equality.

## 7. Compatibility gaps

| Gap | Status | Required evidence |
|---|---|---|
| Raw normalized image coordinates vs torso-centred coordinates | **VERIFIED incompatibility** | Controlled reference frame and exact transform |
| `m_norm` computation | **UNKNOWN in browser** | Browser pose anchor/fallback implementation |
| Handedness slot assignment | **INCONCLUSIVE** | Known anatomical left/right reference |
| Mirroring | **INCONCLUSIVE** | Controlled mirrored/non-mirrored input test |
| Pose index 11/12/23/24 semantics | **INCONCLUSIVE** | Browser/Python same-frame index comparison |
| Hand z convention | **INCONCLUSIVE** | Browser/Python same-frame z comparison |
| Runtime output parity | **UNKNOWN** | Same asset, same frame, same configuration, exact output comparison |
| Missingness conversion | **INCONCLUSIVE** | Reference conversion contract and test cases |

## 8. Information still missing

The following is not established by current source or browser diagnostics:

- Exact browser/Python normalized coordinate equality for a shared frame.
- Exact browser/Python world-coordinate equality.
- Browser pose semantic index mapping.
- Browser hand landmark index mapping.
- Browser handedness under mirrored input.
- Browser `m_norm` source/fallback behavior.
- Browser temporal fallback behavior.
- Exact handling of partial or incomplete landmark arrays.
- Exact browser/Python runtime numerical repeatability.

## 9. Recommended next validation experiment

Run an isolated parity prototype with:

1. One independently generated, controlled reference frame.
2. The same browser and Python model assets.
3. The same image bytes and dimensions.
4. No CSS mirroring for the model input.
5. Browser and Python normalized landmark arrays.
6. Browser and Python world landmarks.
7. Exact hand category labels and scores.
8. Exact pose landmark indices 11/12/23/24.
9. Coordinate difference statistics for x/y/z.
10. A reference implementation of the existing torso normalization.
11. A controlled known-left/known-right handedness case.
12. Missing-hand and missing-pose cases.

The prototype must compare results before any 229D conversion.

## 10. Read-only validation

No preprocessing, tensor, model, checkpoint, dataset, or browser implementation changes were made.

Relevant checks:

- Existing preprocessing tests: 44 passed.
- Frontend production build: pass.
- `git diff --check`: pass.
- No test partition or Signer 7 data was accessed.
