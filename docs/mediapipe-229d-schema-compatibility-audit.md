# MediaPipe Browser to 229D Schema Compatibility Audit

## Scope and verdict

**Verdict: INCONCLUSIVE**

The browser MediaPipe output has the same structural dimensions as the existing 229D blocks:

- 21 hand landmarks × 3 coordinates per detected hand.
- 33 pose landmarks × 3 coordinates per detected pose.
- Existing 229D layout: left hand 63, right hand 63, pose 99, indicators 4.

This structural agreement is not sufficient to claim compatibility. The existing tensor is torso-centred and scale-normalized, uses explicit `m_left`, `m_right`, `m_pose`, and `m_norm` indicators, and applies a bounded temporal normalization fallback. The current browser implementation captures raw normalized image landmarks and does not compute or store those training-schema fields.

No conversion was implemented.

## Existing training schema

The 229D candidate B layout is defined in [`assemble_topology_vector`](../scripts/preprocess_isl_csltr.py):

| Slice | Width | Meaning |
|---|---:|---|
| `0:63` | 63 | Left hand, 21 landmarks × `(x, y, z)` |
| `63:126` | 63 | Right hand, 21 landmarks × `(x, y, z)` |
| `126:225` | 99 | Pose, 33 landmarks × `(x, y, z)` |
| `225:229` | 4 | `[m_left, m_right, m_pose, m_norm]` |

The preprocessing code uses:

- `m_left = 1` only when a hand result is labeled `"Left"`.
- `m_right = 1` only when a hand result is labeled `"Right"`.
- `m_pose = 1` when a pose result exists.
- `m_norm = 1` only when the normalization anchor came from shoulder landmarks 11 and 12.

Missing hand blocks are initialized to zeros and the corresponding indicator remains zero. This is deliberate zero-fabrication/missingness semantics, not a claim that a zero coordinate is a detected landmark.

### Existing normalization

The existing preprocessing computes a torso anchor and scale:

1. Shoulder landmarks 11 and 12: midpoint and shoulder distance.
2. Hip landmarks 23 and 24: midpoint and hip distance × `HIP_SCALING_HEURISTIC`.
3. Previous anchor: bounded by `MAX_STALE_NORMALIZATION_GAP`.
4. Frame center `(0.5, 0.5)` and scale `0.20`.

The normalized tensor uses:

- Pose and hands: `(x - cx) / scale`, `(y - cy) / scale`.
- Pose and hands: `z / scale`.
- Hand z is documented by the preprocessing code as wrist-relative depth.
- `m_norm` is 1 only for the shoulder-derived anchor; fallback anchors produce 0.

The exact fallback source is not stored per frame.

## Browser MediaPipe schema

The frontend uses `@mediapipe/tasks-vision@1.5.0`, with:

- `HandLandmarker` in `VIDEO` mode, `numHands: 2`.
- `PoseLandmarker` in `VIDEO` mode, `numPoses: 1`.
- Local WASM assets and local model assets.
- `detectForVideo(video, timestamp)` for every processed frame.

The current browser implementation reads:

- `handResult.landmarks`.
- `handResult.handedness`.
- `poseResult.landmarks`.

It currently:

- Uses hand and pose landmarks for drawing only.
- Logs structured numerical data for diagnostics.
- Does not assign detected hands into left/right training slots.
- Does not compute torso normalization.
- Does not create `m_left`, `m_right`, `m_pose`, or `m_norm`.
- Does not create or serialize a 229D vector.
- Does not use `worldLandmarks`.

The browser Tasks API declares:

- `HandLandmarkerResult.landmarks`: normalized hand landmarks.
- `HandLandmarkerResult.worldLandmarks`: world-coordinate hand landmarks.
- `HandLandmarkerResult.handedness`: category arrays.
- `PoseLandmarkerResult.landmarks`: normalized pose landmarks.
- `PoseLandmarkerResult.worldLandmarks`: world-coordinate pose landmarks.
- `NormalizedLandmark`: `x`, `y`, `z`, `visibility`, optional `presence`.

The current browser code does not capture world landmarks or normalize into the training schema.

## Field-by-field comparison

| Field | Existing 229D training schema | Browser MediaPipe output | Assessment |
|---|---|---|---|
| Left hand block | 21 × 3, torso-centred/scale-normalized | 21 normalized image landmarks per detected hand | Structural width matches; coordinate transform not verified |
| Right hand block | 21 × 3, torso-centred/scale-normalized | 21 normalized image landmarks per detected hand | Structural width matches; assignment/transform not verified |
| Pose block | 33 × 3, torso-centred/scale-normalized | 33 normalized image landmarks per detected pose | Structural width matches; pose index semantics and transform not verified |
| Hand ordering | Existing code preserves MediaPipe list order inside each assigned hand slot | Browser result is a result-list of hand landmark arrays | Exact semantic ordering is not independently compared |
| Pose ordering | Existing code uses indices 11/12 and 23/24 for torso anchor | Browser result is 33 landmarks; current code does not verify semantic index mapping | Exact 33-index mapping is not independently proven |
| Coordinates | `(x-cx)/s`, `(y-cy)/s`, `z/s` | Raw normalized image `x`, `y`, `z` | Coordinate system differs; direct replacement is invalid |
| Hand z | Existing code assumes wrist-relative z, scaled by torso scale | Browser API declares normalized landmark z; exact wrist-relative convention is not established by this audit | Inconclusive |
| Pose z | Existing code applies the same torso scale to MediaPipe pose z | Browser API provides normalized pose z | Scale convention differs; direct replacement is invalid |
| Handedness | Category label `"Left"` or `"Right"` selects tensor slots | Browser API provides `handedness` categories | Category extraction is possible, but current code does not assign slots |
| Mirroring | Existing preprocessing receives the original OpenCV/BGR frame and applies orientation correction for verified signers | Browser preview CSS uses `scale-x-[-1]`, which is display-only; model input mirroring is not established | Do not swap labels without evidence |
| Missing hand | Zero-filled hand block plus `m_left`/`m_right = 0` | Empty hand result array; no training indicator | Missing representation differs |
| Missing pose | Zero-filled pose block plus `m_pose = 0` | Empty pose result array; no training indicator | Missing representation differs |
| Normalization validity | `m_norm` records shoulder-valid versus fallback | Browser current code has no `m_norm` | Required information is unavailable |
| Visibility/presence | Existing preprocessing does not store per-landmark visibility/presence | Browser normalized landmarks expose visibility and optional presence | Browser has extra fields, but training schema does not use them |
| World coordinates | Existing preprocessing uses normalized image coordinates | Browser API exposes world landmarks, but current code ignores them | World coordinates cannot be substituted without a verified transform |

## Identified incompatibilities

1. **Normalization mismatch.**

   Browser landmarks are raw normalized image coordinates. The training tensor is torso-centred and scale-normalized using shoulder/hip/temporal/frame-center fallbacks.

2. **Missingness mismatch.**

   Browser empty arrays are not the training representation. Training deliberately zero-fills missing blocks and records separate indicators. A conversion would need to preserve this contract rather than inferring missingness from zero coordinates.

3. **`m_norm` unavailable.**

   The browser current code does not compute a torso anchor or its fallback source. It therefore cannot produce the existing `m_norm` semantics.

4. **Hand slot assignment is not yet proven in the browser conversion path.**

   Browser `handedness` categories are available, but the current code logs them and uses result-list order for drawing. It does not assign a detected hand to a left/right 229D slot.

5. **Runtime/version parity is not established.**

   The frontend uses `@mediapipe/tasks-vision@1.5.0`; the Python preprocessing dependency is `mediapipe==0.10.21`.

   The current frontend and Python model asset files have the same hashes:

   - Hand: `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1`
   - Pose: `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`

   Same model files do not prove identical runtime output or exact landmark-index semantics across Python and browser runtimes.

6. **Pose index semantics are not independently compared.**

   The training code relies on pose indices 11/12 and 23/24 for normalization. Browser validation observed 33 landmarks, but did not independently verify that those indices have the same semantic landmarks in the browser runtime.

7. **Hand z convention is not independently established.**

   Existing preprocessing documents hand z as wrist-relative depth. Browser API declarations describe normalized landmark z without proving the same convention.

## Required transformations

The following work would be required before compatibility could be claimed:

1. Verify exact 21-landmark hand ordering and 33-landmark pose ordering against an independent reference for the browser runtime.
2. Assign detected hands to left/right slots by category label, preserving subject-perspective semantics and never swapping without evidence.
3. Compute the exact existing torso anchor and scale from pose landmarks 11/12 and 23/24.
4. Reproduce the exact bounded temporal fallback and frame-center fallback behavior.
5. Compute `m_norm` with the existing shoulder-only validity rule.
6. Apply the existing `(x-cx)/s`, `(y-cy)/s`, `z/s` normalization.
7. Preserve missing-hand/pose zero-fill semantics and generate `m_left`, `m_right`, `m_pose`, and `m_norm` separately.
8. Validate against the existing Python reference implementation on identical frames, including exact output ordering and coordinate differences.
9. Validate handedness and mirroring on a controlled reference with known anatomical left/right labels.
10. Decide whether browser `worldLandmarks` are relevant; do not substitute them for normalized image landmarks without evidence.

## Evidence from live browser validation

The browser diagnostic observed:

- One visible hand: exactly 21 landmarks, finite x/y/z, label `Left`.
- Two visible hands: exactly 21 landmarks per hand, labels `Left` and `Right`, finite x/y/z.
- Pose: exactly 33 landmarks, finite x/y/z, visibility and presence present.
- Empty background: zero hands and zero pose; no coordinates were fabricated.
- Camera stop/restart: successful cleanup and restart with no page errors.

These observations validate the browser result shapes and missing-result behavior. They do not validate the required torso normalization, `m_norm`, 229D ordering, or direct tensor equivalence.

## Final conclusion

**INCONCLUSIVE**

The browser output is structurally compatible at the block-width level, but complete 229D compatibility is not established. The required normalization, indicator, missingness, handedness-slot, and semantic-order transformations remain unverified. No 229D conversion should be implemented or claimed from this evidence alone.

## Read-only validation

The audit did not modify the preprocessing pipeline, training tensors, datasets, models, checkpoints, or browser implementation.

Relevant repository checks:

- Frontend production build: pass.
- Preprocessing tests: 44 passed.
- `git diff --check`: pass.
- No frontend test files were present.
