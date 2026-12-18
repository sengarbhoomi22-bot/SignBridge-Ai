# SignBridge AI — Step 3.11: Data Augmentation Design Review

**Document type:** Audit + Experiment Design (Read-only — no code, checkpoint, or dataset was modified)
**Author:** ML Engineering
**Date:** November 2026
**Status:** READY WITH RESTRICTIONS — Awaiting implementation approval
**Repository HEAD:** `41a69f8` (test(ml): add temporal pooling strategy tests)

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Existing ML Pipeline Audit](#2-existing-ml-pipeline-audit)
3. [Verified 229D Feature Layout](#3-verified-229d-feature-layout)
4. [Missing Landmark and Mask Handling](#4-missing-landmark-and-mask-handling)
5. [Spatial Augmentation Feasibility](#5-spatial-augmentation-feasibility)
6. [Temporal Augmentation Feasibility](#6-temporal-augmentation-feasibility)
7. [Unsafe or Unsuitable Transformations](#7-unsafe-or-unsuitable-transformations)
8. [Recommended Augmentation Architecture](#8-recommended-augmentation-architecture)
9. [Controlled Experiment Plan](#9-controlled-experiment-plan)
10. [Proposed Parameter Ranges with Justification](#10-proposed-parameter-ranges-with-justification)
11. [Safety and Integrity Test Plan](#11-safety-and-integrity-test-plan)
12. [Expected Risks and Limitations](#12-expected-risks-and-limitations)
13. [Final Recommendation and Next Implementation Step](#13-final-recommendation-and-next-implementation-step)

---

## 1. Executive Summary

SignBridge AI's current best experiment (Experiment 3A: mean pooling, dropout=0.4, weight decay=0.0001) achieves **52.46% validation accuracy** and a **global 71-class macro-F1 of 0.3826** on 61 Signer 6 samples. The validation ceiling is severe: only 61 samples covering up to 71 classes, with on average less than one sample per class.

This audit reviews the feasibility of data augmentation to improve cross-signer generalization during training, expanding the effective diversity of the 298 Signer 1–5 training samples without introducing fabricated or semantically invalid observations.

**Key findings from code inspection:**

- The 229D feature layout is **verified against code** and matches the expected layout with one clarification (see §3).
- The zero-fabrication contract is enforced at preprocessing time and must be preserved during augmentation.
- Two augmentation types are technically feasible: **conservative spatial jitter** and **controlled temporal speed scaling**.
- Horizontal flipping, arbitrary rotation, and interpolation-based fabrication of missing coordinates are **unsafe** for this dataset.
- Augmentation must be applied **dynamically inside the training dataset `__getitem__`** to avoid modifying source tensors.
- A new `AugmentationConfig` dataclass and an `ISLAugmenter` class must be added as **new files only** — no modification to existing training code is required.

**Decision: READY WITH RESTRICTIONS**

Augmentation is scientifically reasonable and technically feasible with the restrictions defined in this document. It must not proceed without: (a) a dedicated test module passing all 14 safety tests in §11, and (b) explicit approval of this design review.

---

## 2. Existing ML Pipeline Audit

### 2.1 Files Inspected

| File | Lines | Purpose |
|---|---|---|
| `scripts/preprocess_isl_csltr.py` | 1273 | Video → `.npz` preprocessing pipeline |
| `backend/app/ml/dataset.py` | 153 | PyTorch `ISLLandmarkDataset` |
| `backend/app/ml/collate.py` | 102 | `SequenceBatchCollator` (variable-length batching) |
| `backend/app/ml/training/train.py` | 277 | `train_gru()` training loop |
| `backend/app/ml/training/config.py` | 73 | `TrainingConfig` dataclass |
| `backend/app/ml/models/gru_classifier.py` | 273 | `SignBridgeGRUClassifier` with 3 pooling strategies |
| `backend/app/ml/training/evaluate.py` | 122 | `evaluate_model()` and majority-class baseline |
| `backend/tests/test_pooling_strategies.py` | 327 | Pooling-strategy unit tests |
| `backend/tests/test_ml_components.py` | 230 | LabelEncoder, collator, metrics tests |
| `backend/tests/test_attention_pooling.py` | 369 | Attention pooling correctness tests |
| `models/checkpoints/exp3_dropout_04/training_config.json` | — | Experiment 3A ground-truth config |
| `reports/weight_decay_experiment_results.json` | — | Experiment 3B metrics and comparison table |
| `docs/preprocessing-design.md` | 410 | Preprocessing contract and normalization spec |

### 2.2 Training Data Flow

```
data/processed/isl_csltr_tensors_v2/train/*.npz   (317 files, 298 usable after QC)
            ↓
ISLLandmarkDataset.__getitem__(idx)
  → np.load(npz) → features (T_i, 229), presence_mask (T_i, 4)
            ↓
SequenceBatchCollator.__call__(batch)
  → zero-pad to (B, T_max, 229), generate padding_mask (B, T_max)
            ↓
train_gru() training loop
  → model.forward(features, lengths) → logits → CrossEntropyLoss
```

> [!IMPORTANT]
> **Augmentation must be applied between steps 1 and 2** — inside `ISLLandmarkDataset.__getitem__()` or in a wrapper — before the collator sees the data. At that point, features are a raw `np.ndarray` of shape `(T_i, 229)` and can be transformed frame-by-frame without touching the collator, model, or loss function.

### 2.3 Confirmed Dataset Statistics

| Split | Directory | File count | Usable after QC |
|---|---|---|---|
| Train | `data/processed/isl_csltr_tensors_v2/train/` | 317 `.npz` | 298 samples |
| Validation | `data/processed/isl_csltr_tensors_v2/validation/` | 66 `.npz` | 61 samples |
| Test | `data/processed/isl_csltr_tensors_v2/test/` | _(not accessed)_ | 65 (reported) |

### 2.4 Experiment 3A Confirmed Configuration

Loaded from `models/checkpoints/exp3_dropout_04/training_config.json`:

```json
{
  "seed": 42, "input_dim": 229, "hidden_dim": 128, "num_layers": 1,
  "bidirectional": true, "dropout": 0.4, "num_classes": 71,
  "pooling_strategy": "mean", "batch_size": 16, "learning_rate": 0.001,
  "weight_decay": 0.0001, "epochs": 100, "early_stopping_patience": 10,
  "grad_clip_norm": 1.0, "data_dir": "data/processed/isl_csltr_tensors_v2",
  "device": "cpu"
}
```

Best epoch: 39 | Val macro-F1: 0.3826 | Val accuracy: 52.46%

---

## 3. Verified 229D Feature Layout

The expected layout was verified against:
- `preprocess_isl_csltr.py` → `assemble_topology_vector()` (lines 289–328)
- `preprocess_isl_csltr.py` → `normalize_coordinates()` (lines 243–283)
- `preprocess_isl_csltr.py` → topology constant `TOPOLOGY_DIMS["candidate_b_3d"] = 229` (line 77)

### Verified Index Layout (Candidate B — 3D Full)

```
Indices 0–62   (63 values):  Left hand — 21 landmarks × 3D (x, y, z each)
Indices 63–125 (63 values):  Right hand — 21 landmarks × 3D (x, y, z each)
Indices 126–224 (99 values): Pose — 33 landmarks × 3D (x, y, z each)
Indices 225–228  (4 values): Presence/validity indicators
```

### Landmark-within-slice indexing

For each hand (21 landmarks × 3 channels, stride = 3):
- Landmark `k` → offsets `[3k, 3k+1, 3k+2]` for `(x, y, z)` within the hand slice.

For pose (33 landmarks × 3 channels, stride = 3):
- Landmark `k` → offsets `[126 + 3k, 126 + 3k+1, 126 + 3k+2]` for `(x, y, z)`.

### Verified Indicator Definitions (indices 225–228)

| Index | Name | Value |
|---|---|---|
| 225 | `m_left` | 1.0 if left hand was detected by MediaPipe, else 0.0 |
| 226 | `m_right` | 1.0 if right hand was detected by MediaPipe, else 0.0 |
| 227 | `m_pose` | 1.0 if pose was detected by MediaPipe, else 0.0 |
| 228 | `m_norm` | 1.0 if normalization anchor was computed from shoulder landmarks, else 0.0 |

**Comparison with expected layout from the task brief:**

| Segment | Task brief | Verified in code | Match? |
|---|---|---|---|
| Left hand | 0–62 (63 values) | 0–62 — left_arr.flatten() (21×3) | ✅ Exact |
| Right hand | 63–125 (63 values) | 63–125 — right_arr.flatten() (21×3) | ✅ Exact |
| Pose | 126–224 (99 values) | 126–224 — pose_arr.flatten() (33×3) | ✅ Exact |
| Indicators | 225–228 (4 values) | 225–228 — [m_left, m_right, m_pose, m_norm] | ✅ Exact |

> [!NOTE]
> The normalization coordinate system is **torso-centered** (shoulder midpoint subtracted, divided by shoulder width). All coordinates are real-valued and can be negative. Zero coordinates for missing hands are **not distinguishable from "centered at origin"** using coordinate values alone — this is why `m_left` / `m_right` indicators are the definitive missing-landmark guard, not a zero-value check.

---

## 4. Missing Landmark and Mask Handling

### 4.1 Zero-Fabrication Contract (verified in preprocessing code)

From `preprocess_isl_csltr.py` → `normalize_coordinates()`:

```python
# Left Hand: 21 x 3
left_arr = np.zeros((21, 3), dtype=np.float32)  # ← always starts at zero
if left_hand_lms is not None:                    # ← only written if detected
    for i, lm in enumerate(left_hand_lms[:21]):
        left_arr[i] = [(lm.x - cx)/s, (lm.y - cy)/s, lm.z/s]
```

When a hand is not detected: `left_arr` remains all-zeros, `m_left = 0.0`.

**Rule enforced by code:** Missing landmarks = zero coordinates + zero indicator. This is a deliberate contract, documented in `preprocessing-design.md` §1: *"Zero Data Fabrication: Missing landmarks … must never be filled with fabricated coordinates."*

### 4.2 Two Distinct Masks in the System

The pipeline uses **two separate masking systems** that must not be confused:

| Mask | Shape | Location | Purpose |
|---|---|---|---|
| **Landmark presence indicators** | `(T_i, 4)` stored in `.npz` as `presence_mask` | Indices 225–228 of `features` AND as a separate `presence_mask` array | Encodes which articulators were detected per frame |
| **Sequence padding mask** | `(B, T_max)` created by `SequenceBatchCollator` | `batch["padding_mask"]` | Marks padded (zero-filled) frames added to reach `T_max` |

The GRU mean pooling uses the padding mask (via lengths) to exclude padded frames from the temporal average. It does **not** use the presence indicators during forward pass. Augmentation must not confuse these two types.

### 4.3 Augmentation Rules Derived from Code Analysis

From the verified representation, the following hard constraints apply to any augmentation:

1. **Never modify `features[:, 225:229]`** — the 4 presence indicators are factual detection results and must remain unchanged.
2. **Never perturb `features[t, 0:63]` when `features[t, 225] == 0.0`** (left hand absent). The slice must remain `[0.0, 0.0, ..., 0.0]`.
3. **Never perturb `features[t, 63:126]` when `features[t, 226] == 0.0`** (right hand absent). Same constraint.
4. **For pose coordinates `features[t, 126:225]`**: The pose indicator `features[t, 227]` indicates whether normalization was computed from actual shoulder detection. When `m_pose = 0.0`, pose coordinates are still present (computed with a stale or fallback anchor). Jitter should be applied only where `m_pose = 1.0`.
5. **Never introduce NaN or infinity.**
6. **Never break the output shape** — augmented output must remain `(T, 229)` with the same `T`.

---

## 5. Spatial Augmentation Feasibility

### 5.1 Coordinate Jitter (Recommended — Experiment 4A)

**What it does:** Adds independent Gaussian noise to each valid coordinate, per frame.

**Mathematical form:**
```
features_aug[t, i] = features[t, i] + N(0, σ²)
```
where `i` ranges over the coordinate indices of detected articulators only.

**Why it might help:** With only 298 training samples from 5 signers, the model has seen a narrow band of motor variability. Each signer has slightly different joint extents, speed, and micro-tremor. Small coordinate jitter simulates this natural variability, which is what the model must generalize to for Signer 6.

**Affected indices:**
- Left hand coordinates: `0:63` — only when `m_left = 1.0`
- Right hand coordinates: `63:126` — only when `m_right = 1.0`
- Pose coordinates: `126:225` — only when `m_pose = 1.0`
- **Indicators `225:229`: always unchanged**

**Sign-meaning preservation:** Provided σ is small relative to inter-class coordinate differences, jitter does not change the linguistic content of a sign. ISL signers exhibit natural within-class variation well above a few percent of coordinate range.

**Missing landmark protection:** The guard is straightforward — check `m_left` / `m_right` / `m_pose` before writing any noise. Missing-hand slices remain exactly `[0.0, ..., 0.0]`.

**Anatomical risk:** None at σ < 0.03 (normalized). Above σ ≈ 0.05, coordinates could place a finger through the palm or beyond the wrist joint's physical range, which would be unusual in the training distribution.

**Appropriateness for normalized coordinates:** The coordinate system is torso-centered and shoulder-width-scaled. A normalized value of 1.0 corresponds roughly to one shoulder-width of displacement. Plausible within-signer variation is on the order of 1–5% of this range, so σ = 0.01–0.03 is physically meaningful.

### 5.2 Uniform Scale Variation

**What it does:** Multiplies all coordinate values (not indicators) by a scale factor `s ~ Uniform(1 - Δ, 1 + Δ)`.

**Feasibility:** Since coordinates are already normalized by shoulder width, rescaling represents a size change relative to the signer's torso frame. This is equivalent to simulating different signer body proportions. `Δ = 0.05` (±5%) is plausible. Missing landmarks (zero-valued) are unaffected by multiplication (zero × s = zero), making this inherently safe.

**Risk:** More aggressive scale changes (Δ > 0.10) begin to confuse hand positions relative to the face or body, which carry linguistic meaning (e.g., chin-level vs. forehead-level signing). **Recommend: Δ ≤ 0.05 — do not use as an isolated experiment; can be evaluated in Experiment 4C combined.**

### 5.3 Translation

**What it does:** Adds a constant offset to all coordinates per clip.

**Risk:** Translation shifts the entire signing space relative to the torso anchor. Since the normalization is torso-centered, translation is equivalent to moving the signer's body, which does not occur in natural variation. Translation is **not recommended** as a standalone augmentation for this representation.

### 5.4 Horizontal Flipping

**Risk assessment:** Unsafe. Flipping left and right hands would require:
1. Swapping the left-hand slice (0:63) with the right-hand slice (63:126).
2. Swapping the `m_left` and `m_right` indicators.
3. Negating all x-coordinates.

Even if implemented correctly, sign languages typically have handedness conventions that differ between signers. ISL phonology includes handshape, location, and movement — many of which are laterally asymmetric. A flipped "eat" sign may not be linguistically equivalent.

**Decision: UNSAFE. Do not implement without a dedicated ISL-specific feasibility study and explicit linguistic sign-off.**

---

## 6. Temporal Augmentation Feasibility

### 6.1 Temporal Speed Scaling (Recommended — Experiment 4B)

**What it does:** Resamples the sequence to a different length by selecting frames at a non-unit stride, simulating a signer who signs faster or slower.

**Mathematical form:** Given original sequence of length `T`, produce a resampled sequence of length `T' = round(T × r)` where `r ~ Uniform(r_min, r_max)`:

```
t_original = round(t_new / r)   for t_new in [0, T')
augmented[t_new] = original[min(t_original, T-1)]
```

**Why it might help:** Signing speed varies between individuals and across repetitions of the same sign. The 298 training samples from 5 signers span a limited range of temporal speed. Speed scaling expands this range.

**Sequence length change:** The augmented length `T'` changes. The collator already handles variable lengths. The `ISLLandmarkDataset.__getitem__` must return the new length, and the collator will pad accordingly. No change is needed to the collator or model.

**Continuity of coordinates:** For continuous coordinate channels, nearest-neighbor resampling (array indexing at integer frame indices) is safe and preserves the original landmark values exactly — no interpolation artifacts.

**Presence indicator handling:** Since we use nearest-neighbor sampling (copy-frame, not blend-frame), the indicators at each sampled frame are taken directly from the original frame. This is safe — no indicator values are blended or fabricated.

**Temporal order preservation:** Frame index mapping is strictly monotone increasing (`t_original = round(t_new / r)` is non-decreasing for r > 0 and r ≠ 0), so chronological signing order is preserved.

**Padding exclusion:** Only the original valid frames `[0, T-1]` are used for resampling. The collator's zero-padding is applied afterward and is unaffected.

**Missing coordinate safety:** A frame with an absent hand (zeros + m_left=0) can be sampled multiple times under slow-down. This is safe — it just means those frames appear repeatedly, as if the signer paused that hand. It does not introduce fabricated coordinates.

**Risk:** Very aggressive speed changes (r < 0.5 or r > 2.0) would produce sequences that are either extremely compressed (losing sign details) or extremely elongated (many repeated frames). Both extremes are out-of-distribution for the GRU and may harm rather than help. The recommended range is r ∈ [0.8, 1.2] (±20%).

**Frame count bounds:** After resampling, `T'` must remain within [min_frames, 160] (the original preprocessing bounds). If a randomly sampled `r` would push T' out of bounds, the augmentation is skipped (passthrough) for that sample.

### 6.2 Temporal Cropping / Window Variation

**What it does:** Removes frames from the start or end of the sequence.

**Risk:** Signs have distinct preparation (approach) and retraction (return) phases at the boundaries. Cropping can delete the beginning of the first phoneme or the end of the last phoneme, creating semantically incomplete sequences. With sequences as short as 30 frames (1.2 s), even a 5-frame crop removes 17% of the sequence. **Decision: Not recommended in isolation. Could be evaluated in Experiment 4C only after 4A and 4B complete.**

### 6.3 Temporal Reversal

**What it does:** Reverses the order of frames.

**Risk:** Sign language is temporal — the order of movements defines meaning. Reversal creates physically impossible sequences (e.g., a hand appears at a location before it moves there). **Decision: Unsafe. Do not implement.**

### 6.4 Frame Dropout

**What it does:** Randomly zeroes out individual frames.

**Risk:** Similar to temporal cropping in granular form. Zeroing a frame creates a "ghost frame" that the GRU will process as an absence of motion, which is different from a missing landmark (a missing landmark has indicator=0, but the frame still exists). Frame dropout creates artificial frames with zero coordinates across all channels, which may be misinterpreted by the model. **Decision: Not recommended. The benefit does not outweigh the representation conflict.**

---

## 7. Unsafe or Unsuitable Transformations

| Transformation | Risk Level | Reason |
|---|---|---|
| Horizontal flip (coordinate mirror) | 🔴 UNSAFE | Changes left/right hand semantics; requires ISL linguistic sign-off |
| Arbitrary 2D/3D rotation | 🔴 UNSAFE | Rotated torso-centered coordinates are physically impossible; normalization is specific to the upright frontal view |
| Noise on missing hand coordinates | 🔴 UNSAFE | Fabricates coordinates where none exist; violates zero-fabrication contract |
| Modifying presence indicators | 🔴 UNSAFE | Indicators are factual detection results; altering them mislabels frames |
| Temporal reversal | 🔴 UNSAFE | Destroys temporal linguistic structure |
| Interpolation between frames with missing hands | 🔴 UNSAFE | Blending zero-landmark frames with valid frames fabricates landmarks |
| Frame dropout | 🟠 NOT RECOMMENDED | Creates frames with all-zero features that conflict with the missing-landmark representation |
| Temporal cropping | 🟠 NOT RECOMMENDED STANDALONE | High risk of removing sign boundary phonemes in short sequences |
| Colour/brightness jitter | 🟡 IRRELEVANT | Input is landmark coordinates, not image pixels |
| Cutout / random erasing | 🟠 NOT RECOMMENDED | Zeroing coordinate blocks mimics missing landmarks but without updating indicators, creating inconsistent feature vectors |
| Translation > 0.05 | 🟠 NOT RECOMMENDED | Shifts meaning-bearing body-relative positions; risks sign confusion |
| Scale > ±10% | 🟠 NOT RECOMMENDED | At large scale changes, hands may be placed at biologically implausible distances from the torso |

---

## 8. Recommended Augmentation Architecture

### 8.1 Design Principle: Dynamic, Non-Destructive, Training-Only

Augmentation must be:
- **Dynamic**: applied per sample at training time, never written to disk.
- **Non-destructive**: original `.npz` tensors are never modified.
- **Training-only**: validation and test splits receive identity transform.
- **Seedable**: same augmentation seed → same augmented output.

### 8.2 Proposed File Structure (New Files Only)

```
backend/app/ml/augmentation/
    __init__.py
    augmenter.py          ← ISLAugmenter class
    augmentation_config.py ← AugmentationConfig dataclass
backend/tests/
    test_augmentation.py  ← All 14 safety tests from §11
```

> [!IMPORTANT]
> These are **new files only**. No existing files (`dataset.py`, `train.py`, `config.py`, `collate.py`, `gru_classifier.py`) are modified. The augmenter is wired in through a wrapper or optional parameter added to the train script only.

### 8.3 `AugmentationConfig` Dataclass (Design Proposal)

```python
@dataclass
class AugmentationConfig:
    enabled: bool = False           # Must be explicitly enabled per experiment
    seed: int = 42

    # Spatial jitter (Experiment 4A)
    jitter_enabled: bool = False
    jitter_sigma: float = 0.01      # Gaussian σ in normalized coordinate units

    # Temporal speed scaling (Experiment 4B)
    speed_scale_enabled: bool = False
    speed_scale_min: float = 0.8    # Minimum speed ratio
    speed_scale_max: float = 1.2    # Maximum speed ratio

    # Safety bounds
    min_frames_after_aug: int = 10  # Must match config.min_frames
    max_frames_after_aug: int = 160 # Must match preprocessing bound
```

### 8.4 `ISLAugmenter` Class (Design Contract)

```python
class ISLAugmenter:
    """
    Safe, deterministic augmenter for 229D ISL landmark sequences.
    
    Contract:
    - Never modifies indices 225–228 (presence indicators).
    - Never perturbs coordinates of absent articulators.
    - Never produces NaN or Inf values.
    - Never changes output feature dimension (always 229).
    - Temporal operations preserve frame order and valid-length bounds.
    - Per-sample RNG seeded from (global_seed XOR sample_index).
    """
    
    def __call__(self, features: np.ndarray, presence_mask: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Args:
            features: (T, 229) float32 array — original landmark features.
            presence_mask: (T, 4) float32 array — per-frame presence indicators.
        Returns:
            Augmented (features_aug, presence_mask_aug) — same type, valid shape.
        """
        ...
```

### 8.5 Integration with Training Pipeline

The recommended integration point is an **augmentation wrapper dataset class** that wraps `ISLLandmarkDataset` without modifying it:

```python
class AugmentedISLDataset(Dataset):
    """Wraps ISLLandmarkDataset to apply augmentation to training items only."""
    
    def __init__(self, base_dataset: ISLLandmarkDataset, 
                 augmenter: ISLAugmenter, is_training: bool = True):
        ...
    
    def __getitem__(self, idx):
        item = self.base_dataset[idx]
        if self.is_training:
            features_aug, mask_aug = self.augmenter(
                item["features"], item["presence_mask"])
            item["features"] = features_aug
            item["presence_mask"] = mask_aug
        return item
```

The `train.py` function signature and body remain unchanged. Only `train_gru.py` (the CLI entrypoint script) is modified to optionally instantiate `AugmentedISLDataset` before calling `train_gru()`.

---

## 9. Controlled Experiment Plan

> [!IMPORTANT]
> All experiments use Signers 1–5 (training) and Signer 6 (validation). Signer 7 is never accessed. All other hyperparameters are locked to Experiment 3A values unless stated.

### Experiment 4A: Spatial Coordinate Jitter

**Hypothesis:** Adding small Gaussian noise to valid hand and pose coordinates increases the effective diversity of training data, exposing the GRU to simulated within-class motor variability and improving cross-signer generalization.

**Method:**
- Apply independent Gaussian noise `N(0, σ²)` per coordinate, per frame.
- Guard: skip the left-hand slice when `m_left = 0.0`; skip the right-hand slice when `m_right = 0.0`; skip the pose slice when `m_pose = 0.0`.
- Never modify indices 225–228.
- Apply independently per frame (not per clip).

**Candidate σ values:** 0.005, 0.01, 0.02, 0.03

**Validation strategy:** Train four runs (σ ∈ {0.005, 0.01, 0.02, 0.03}) independently. Select best σ by validation macro-F1 on Signer 6. Treat the other σ values as a sensitivity analysis — they must not be used for final model selection.

**Expected benefit:** Reduced overfitting to specific signer motor patterns. If the model generalizes better, validation macro-F1 will increase above 0.3826.

**Potential risk:** At σ > 0.02, landmarks may be displaced to physiologically impossible positions (e.g., fingertip behind the hand), creating out-of-distribution training features.

**Training configuration:** Identical to Experiment 3A (mean pooling, dropout=0.4, wd=0.0001, hidden=128, lr=0.001, batch=16, seed=42, patience=10, max_epochs=100, CPU). **Only the augmentation is new.**

**Checkpoint directory:** `models/checkpoints/exp4a_jitter_<sigma>/`

**Acceptance criteria:**
- Global 71-class macro-F1 > 0.3826 on Signer 6 validation set.
- No NaN or Inf values in training.
- All 14 safety tests pass before training begins.

### Experiment 4B: Temporal Speed Scaling

**Hypothesis:** Resampling signing sequences at ±20% speed simulates natural variation in signing tempo across signers, improving the GRU's ability to generalize to Signer 6's temporal rhythm.

**Method:**
- For each training sample, draw `r ~ Uniform(0.8, 1.2)`.
- Compute resampled length `T' = round(T × r)`.
- If `T'` is outside `[min_frames, 160]`, use identity (no augmentation) for that sample.
- Use nearest-neighbor resampling: `aug_frame[t] = original_frame[round(t / r)]` clamped to `[0, T-1]`.
- Presence indicators are taken directly from the nearest-neighbor source frame (no blending).
- Augmented `presence_mask` is similarly resampled with the same mapping.

**Candidate speed ranges:** `[0.9, 1.1]` (conservative), `[0.8, 1.2]` (standard), `[0.7, 1.3]` (aggressive — for sensitivity check only)

**Validation strategy:** Train with `[0.8, 1.2]` range as primary. Run `[0.9, 1.1]` as sensitivity check only.

**Expected benefit:** Increased temporal diversity within the training distribution, improving robustness to Signer 6's signing tempo.

**Potential risk:** At very slow sampling (r < 0.7), many consecutive frames may be duplicated, reducing temporal information content. At very fast sampling (r > 1.5), sign details may be compressed away.

**Training configuration:** Identical to Experiment 3A. Only speed scaling augmentation is active.

**Checkpoint directory:** `models/checkpoints/exp4b_speed_<range>/`

**Acceptance criteria:** Same as Experiment 4A.

### Experiment 4C: Combined Spatial + Temporal Augmentation

**Prerequisite:** Experiment 4A **or** Experiment 4B must demonstrate a macro-F1 improvement ≥ 0.005 above 0.3826 to justify a combination experiment.

**Rationale for combination:** If spatial jitter and temporal speed scaling each independently improve generalization, their combination may compound the benefit (more independent sources of diversity). However, if neither experiment improves, combination is not justified.

**Configuration:** Best σ from Experiment 4A + `[0.8, 1.2]` speed range, applied independently per sample.

**Risk of combination:** Two simultaneous perturbations may destabilize training if individual experiments already push the model toward the limits of representable variation.

> [!NOTE]
> Experiment 4C will only be proposed and executed after reviewing the numerical results of 4A and 4B. It is not a default step.

---

## 10. Proposed Parameter Ranges with Justification

### 10.1 Jitter σ Selection Rationale

The normalization coordinate system scales landmarks so that one shoulder width ≈ 1.0 unit. Based on the preprocessing code (`dist = shoulder_width` as the scale factor), empirical values from ISL-CSLTR recordings place fingertip coordinates in approximately [-2.0, +2.0] relative to the torso anchor.

| σ | Displacement vs. 1-σ span | Physical interpretation |
|---|---|---|
| 0.005 | 0.5% of shoulder width | Sub-millimeter variation; likely too small to matter |
| **0.01** | **1% of shoulder width** | **Recommended starting point** |
| 0.02 | 2% of shoulder width | Meaningful within-signer variation |
| 0.03 | 3% of shoulder width | At upper bound of plausible within-signer variation |
| 0.05 | 5% of shoulder width | Risk of anatomically implausible positions |

**Primary candidate: σ = 0.01** (conservative, low risk of sign alteration)
**Secondary: σ = 0.02** (more impactful, still within physical range)

### 10.2 Speed Scale Range Rationale

Empirical signing speed variation across signers in ISL-CSLTR: Based on frame counts, sequences range from 30 to 160 frames (1.2s to 6.4s), suggesting natural signing speed varies by at least 2× between clips. Within a signer, within-session variation is typically ±10–20%.

| Range | T effect on 60-frame clip | Risk |
|---|---|---|
| [0.9, 1.1] | 54–66 frames | Low — well within distribution |
| **[0.8, 1.2]** | **48–72 frames** | **Medium — recommended** |
| [0.7, 1.3] | 42–78 frames | High — may distort sign phonemes |

**Primary candidate: [0.8, 1.2]** ← recommended Experiment 4B
**Sensitivity: [0.9, 1.1]** ← for confirmation

---

## 11. Safety and Integrity Test Plan

All 14 tests below must be implemented in `backend/tests/test_augmentation.py` and must pass before any augmented training run begins.

| # | Test Name | Description |
|---|---|---|
| 1 | `test_missing_left_hand_coords_unchanged` | When `m_left = 0.0`, indices 0–62 of output must equal indices 0–62 of input exactly (bit-for-bit). |
| 2 | `test_missing_right_hand_coords_unchanged` | When `m_right = 0.0`, indices 63–125 of output must equal indices 63–125 of input exactly. |
| 3 | `test_presence_indicators_never_modified` | Output indices 225–228 must equal input indices 225–228 for every frame, every augmentation type, every σ. |
| 4 | `test_no_nan_or_inf_values` | `np.isfinite(output).all()` must hold for spatial jitter and temporal speed scaling, across 100 random seeds. |
| 5 | `test_output_feature_dimension_229` | Augmented features must have shape `(T', 229)` for all T'. |
| 6 | `test_sequence_length_valid_after_speed_scaling` | For all speed scale factors and all valid input lengths, `T' ∈ [min_frames, 160]` must hold (or identity transform applied). |
| 7 | `test_temporal_order_preserved` | The frame index mapping function must be strictly non-decreasing for all r ∈ (0, ∞). |
| 8 | `test_temporal_no_fabricated_missing_landmarks` | When a resampled frame is sourced from a frame with `m_left = 0.0`, the output frame's indices 0–62 must equal zero; and `m_left` in the output presence_mask must be 0.0. |
| 9 | `test_augmentation_does_not_modify_source_array` | Input `features` array must be unmodified after augmentation (augmenter must work on a copy). |
| 10 | `test_same_seed_produces_same_output` | `augmenter(features, mask, seed=42)` called twice must produce bit-for-bit identical outputs. |
| 11 | `test_different_seeds_can_produce_different_outputs` | `augmenter(features, mask, seed=42)` and `augmenter(features, mask, seed=99)` must produce different outputs for at least one σ > 0. |
| 12 | `test_validation_samples_not_augmented` | `AugmentedISLDataset(base, augmenter, is_training=False)` must return items identical to the base dataset for all indices. |
| 13 | `test_test_data_access_guard` | `ISLAugmenter` must refuse to operate on paths containing `"test"` in their resolved path, raising `RuntimeError`. (Belt-and-suspenders guard.) |
| 14 | `test_augmentation_disabled_reproduces_baseline_input` | `AugmentationConfig(enabled=False)` or `is_training=False` must return the same features as a direct `ISLLandmarkDataset.__getitem__` call. |

**Additional tests (derived from code-specific observations):**

| # | Test Name | Description |
|---|---|---|
| 15 | `test_pose_absent_coords_unchanged` | When `m_pose = 0.0`, indices 126–224 must remain unchanged (consistent with hand handling). |
| 16 | `test_jitter_valid_hand_changed` | When `m_left = 1.0` and `sigma > 0`, at least one of indices 0–62 must differ from the original (confirms augmentation is active). |
| 17 | `test_speed_scale_identity_at_rate_one` | With `r = 1.0` exactly, the output sequence must equal the input sequence exactly. |
| 18 | `test_presence_mask_shape_consistency` | Augmented `presence_mask` shape must equal `(T', 4)` matching the augmented features shape. |

---

## 12. Expected Risks and Limitations

### 12.1 Small Validation Set — The Primary Statistical Risk

The validation set contains **61 samples** across up to 71 classes. This means:
- Many classes have zero or one validation sample.
- A macro-F1 improvement of 0.01 corresponds to roughly one additional correct prediction.
- Variance from random seed and training order can produce metric differences of this magnitude without any genuine improvement.

**Implication:** Any metric improvement below Δ macro-F1 = 0.02 is not statistically distinguishable from noise on this validation set. Claims of genuine improvement must be treated conservatively.

### 12.2 Training Set Size Limits Augmentation Effectiveness

298 training samples is a severe constraint. Augmentation increases the apparent diversity of each sample, but cannot replace new real samples. The fundamental bottleneck is the signer-independent generalization gap, which is a data collection problem, not a modeling or augmentation problem.

**Expected outcome range:**
- Optimistic: Δ macro-F1 ≈ 0.02–0.05 (1–3 additional correct predictions)
- Conservative: No improvement; augmentation increases training variance without benefit
- Pessimistic: Augmentation destabilizes training, reducing macro-F1 below 0.3826

The experiment is designed to fail gracefully — if augmentation does not help, the report will document this finding clearly and retain Experiment 3A as the best candidate.

### 12.3 CPU Training Duration

Experiments 3A and 3B trained for 49 epochs in approximately 350 seconds on CPU. With 298 training samples and augmentation (applied per sample at `__getitem__` time), each epoch will take slightly longer due to the Python-level augmentation overhead. With NumPy-based jitter (vectorized), the overhead per sample is expected to be < 1ms, adding < 300ms per epoch at batch_size=16.

Temporal speed scaling requires index computation (integer arithmetic), adding < 0.5ms per sample. Total training duration increase is estimated at < 5%.

### 12.4 No Label Smoothing Interaction

Augmentation combined with label smoothing (not currently implemented) could over-regularize the model. Since label smoothing is not part of the current pipeline, this risk does not apply to Experiments 4A/4B.

### 12.5 Augmentation Hyperparameter Overfitting

Selecting σ or speed range based on validation macro-F1 consumes a portion of the validation signal. With only 61 validation samples and multiple σ values evaluated, there is a risk of overfitting to the validation set through hyperparameter search. This risk is mitigated by:
- Using only 2 primary σ values (0.01 and 0.02) rather than a broad grid.
- Treating σ selection as a sensitivity analysis, not a full grid search.
- Reporting results at all tested σ values transparently.

---

## 13. Final Recommendation and Next Implementation Step

### Decision: **READY WITH RESTRICTIONS**

Evidence from code inspection:

| Condition | Status |
|---|---|
| Feature layout verified against code | ✅ Confirmed |
| Zero-fabrication contract understood | ✅ Confirmed |
| Missing-landmark guard implementable | ✅ Confirmed (indicator indices 225–228) |
| Safe spatial augmentation identified | ✅ Coordinate jitter (σ ≤ 0.03) |
| Safe temporal augmentation identified | ✅ Speed scaling r ∈ [0.8, 1.2] |
| Unsafe transformations explicitly excluded | ✅ Horizontal flip, rotation, reversal, frame dropout |
| Non-destructive architecture defined | ✅ Wrapper dataset, new files only |
| 14+ safety tests specified | ✅ Defined in §11 |
| Experiment plan is controlled | ✅ One variable per experiment |
| Statistical limitations documented | ✅ Documented in §12 |

**Restrictions that must be satisfied before implementation:**

1. **All 14+ safety tests in §11 must be implemented and pass before any training run.**
2. **Augmentation must be implemented in new files only** (`backend/app/ml/augmentation/`). Existing `dataset.py`, `train.py`, `config.py`, and `collate.py` must not be modified.
3. **Jitter σ must not exceed 0.03.** Values above this threshold require additional validation of anatomical plausibility.
4. **Speed range must not exceed [0.7, 1.3].** The primary experiment uses [0.8, 1.2].
5. **Horizontal flipping must not be implemented** until an ISL-specific feasibility study is conducted.
6. **Experiment 4C (combined) must not be proposed** until 4A and/or 4B demonstrate Δ macro-F1 ≥ 0.005.
7. **Signer 7 must remain untouched.** No augmentation code should reference or access the test partition.

### Next Implementation Step (Awaiting Approval)

If this design review is approved, the next step is:

**Step 3.11A: Implement the augmentation module and safety tests**
- Create `backend/app/ml/augmentation/__init__.py`
- Create `backend/app/ml/augmentation/augmentation_config.py`
- Create `backend/app/ml/augmentation/augmenter.py`
- Create `backend/app/ml/augmentation/augmented_dataset.py`
- Create `backend/tests/test_augmentation.py` with all 14+ tests
- Run all existing regression tests (must remain at 78/78 pass, or N/78 for torch-dependent tests)

Do **not** proceed to Experiment 4A training until this step is approved and all safety tests pass.

---

## Appendix A: Experiment Comparison Reference

| Experiment | Pooling | Dropout | WD | Val Acc | Macro-F1 | Active-F1 |
|---|---|---|---|---|---|---|
| Baseline (endpoint) | endpoint | 0.2 | 1e-4 | 4.92% | 0.0376 | 0.0437 |
| Exp 1 | mean | 0.2 | 1e-4 | 52.46% | 0.3751 | 0.4366 |
| Exp 2 | attention | 0.2 | 1e-4 | 49.18% | 0.3545 | — |
| **Exp 3A ← Current Best** | **mean** | **0.4** | **1e-4** | **52.46%** | **0.3826** | **0.4454** |
| Exp 3B | mean | 0.4 | 1e-3 | 52.46% | 0.3826 | 0.4454 |
| Exp 4A target | mean | 0.4 | 1e-4 | > 52.46%? | > 0.3826? | — |
| Exp 4B target | mean | 0.4 | 1e-4 | > 52.46%? | > 0.3826? | — |

---

## Appendix B: File Change Log for This Audit Task

**Files created:**
- `docs/data-augmentation-design-review.md` (this document)

**Files modified:** None

**Source code changed:** None

**Checkpoints accessed:** `models/checkpoints/exp3_dropout_04/training_config.json` (read-only)

**Signer 7 test partition accessed:** No. Only `data/processed/isl_csltr_tensors_v2/train/` and `data/processed/isl_csltr_tensors_v2/validation/` file counts were checked.

**Training started:** No.

**Git status at audit completion:** 10 untracked files (same as before audit), 0 staged, 0 modified tracked files.
