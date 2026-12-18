# SignBridge AI — Step 3.12: Temporal Speed Scaling Design & Safety Review

**Document ID:** `docs/temporal-speed-scaling-design-review.md`
**Milestone:** Step 3.12 — Experiment 4B (Temporal Speed Scaling)
**Date:** December 2026
**Status:** APPROVED FOR IMPLEMENTATION (Conservative Design)
**Primary Control:** Experiment 3A (`models/checkpoints/exp3_dropout_04/`)
**Secondary Reference:** Experiment 4A (`models/checkpoints/exp4a_spatial_jitter/`)
**Dataset Protection:** Signer 7 test partition (`data/processed/isl_csltr_tensors_v2/test/`) strictly untouched.

---

## 1. What Temporal Speed Scaling Means

Temporal speed scaling simulates modest variation in signing tempo by resampling an input landmark sequence `(T, 229)` to a new frame count `T_new` while preserving the chronological order of the original gesture.

### Explicit Speed-Factor Convention

Let `s > 0` be the sampled speed factor:

- **`s > 1.0`** — **faster signing** (fewer sampled frames, `T_new < T`).
- **`s < 1.0`** — **slower signing** (more sampled frames, `T_new > T`).
- **`s == 1.0`** — **unchanged tempo** (exact copy of original sequence, `T_new == T`).

Target length formula:

```text
T_new = max(min_frames, int(round(T / s)))
```

Examples for median training clip (`T = 89`):
- `s = 0.90` (10% slower) → `T_new = round(89 / 0.90) = 99` frames.
- `s = 1.00` (original) → `T_new = 89` frames.
- `s = 1.10` (10% faster) → `T_new = round(89 / 1.10) = 81` frames.

---

## 2. Why It May Help ISL Sentence Recognition

With only **298 usable training samples from 5 signers** and **61 validation samples from unseen Signer 6**, cross-signer execution speed differs substantially:

| Split | Sample Count | Min `T` | P5 `T` | Median `T` | Mean `T` | P95 `T` | Max `T` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train (Signers 1–5) | 298 | 50 | 50.0 | 89.0 | 89.85 | 142.45 | 160 |
| Validation (Signer 6) | 61 | 62 | 70.0 | 98.0 | 98.25 | 128.0 | 146 |

Notice that unseen validation Signer 6 signs noticeably **slower on average** (`mean 98.25`, `median 98.0`) than the training signers (`mean 89.85`, `median 89.0`) — roughly **9.4% slower**. Exposing the Bi-GRU to modest `±10%` tempo variation (`[0.90, 1.10]`) directly covers that empirical gap without altering spatial anatomy or linguistic sign meaning.

*(Signer 7 test lengths were intentionally NOT inspected.)*

---

## 3. How It Differs from Spatial Coordinate Jitter (Experiment 4A)

| Aspect | Experiment 4A (Spatial Jitter) | Experiment 4B (Temporal Speed Scaling) |
|---|---|---|
| Domain perturbed | Spatial landmark coordinates `(x, y, z)` | Time axis (sequence duration & sampling rate) |
| Coordinate values | Slightly perturbed (`N(0, 0.01²)`, clipped `±0.03`) | **Unmodified** exact values from original frames |
| Sequence length `T` | Unchanged | Varies (`T_new = round(T / s)`) |
| Frame order | Unchanged | Strictly non-decreasing (preserved) |
| Independence | Active only when `--augment-spatial` | Active only when `--augment-temporal` |

---

## 4. Proposed Implementation

Separate module: `backend/app/ml/augmentation/temporal.py` containing:

1. `TemporalAugmentationConfig` dataclass:
   - `enabled: bool = False` (disabled by default)
   - `min_speed_factor: float = 0.90`
   - `max_speed_factor: float = 1.10`
   - `min_frames: int = 10`
   - `seed: Optional[int] = None`
   - Strict validation rejecting booleans, non-finite values (`NaN`/`Inf`), non-positive speed factors, `min_speed_factor > max_speed_factor`, and `min_frames < 10`.
2. `TemporalSpeedScaleAugmenter`:
   - Uses **nearest-neighbour index resampling** (`np.rint(np.linspace(0, T - 1, T_new)).astype(np.int64)`).
   - Explicitly pins `indices[0] = 0` and `indices[-1] = T - 1` so start and end frames are always preserved.
   - Clamps indices to `[0, T - 1]`.
   - Copies selected frames verbatim: `out_features = np.copy(features[indices])`.
   - Applies the **exact same `indices`** to `presence_mask` when present.
   - Never interpolates, never modifies spatial coordinates, never alters indicators.

### Why Nearest-Neighbour Resampling (Not Linear Interpolation)

- Linear interpolation across frames where a hand transitions between detected (`m_left = 1`) and absent (`m_left = 0`, zero coordinates) would **fabricate artificial intermediate hand poses** and fractional indicators.
- Nearest-neighbour frame selection copies complete, real observed frames verbatim, strictly upholding the project's **zero-fabrication contract**.

---

## 5. Sequence Length Handling

Empirically verified against all 298 training clips:

- Shortest clip: `T = 50` → at fastest `s = 1.10`, `T_new = round(50 / 1.10) = 45` frames (**0 clips** drop below preprocessing `MIN_FRAMES_BOUND = 30` or model `min_frames = 10`).
- Longest clip: `T = 160` → at slowest `s = 0.90`, `T_new = round(160 / 0.90) = 178` frames (`15` clips exceed `160` at the extreme `s = 0.90` end).
- `SequenceBatchCollator` and `SignBridgeGRUClassifier` (`pack_padded_sequence`) handle arbitrary variable lengths natively with no hard cap at 160.
- We intentionally do **not** truncate at 160 frames, because truncation would discard the end of the signed sentence and violate final-frame preservation.
- Safety passthrough: if an input sequence already has `T < min_frames`, the augmenter returns an unmodified copy rather than artificially inflating it.

---

## 6. Feature and Indicator Preservation

- Feature layout verified (`Candidate B`, 229D): `[0:63]` left hand, `[63:126]` right hand, `[126:225]` pose, `[225:229]` `[m_left, m_right, m_pose, m_norm]`.
- Because every output frame `t'` is an exact copy of some original frame `indices[t']`:
  - Output feature dimension is always `229`.
  - All 4 indicators stay strictly aligned with their frame's coordinates.
  - No indicator value is blended, rounded, or altered.
- `np.isfinite(out_features).all()` is asserted before returning.

---

## 7. Missing Landmark Handling

- Missingness is never inferred from zero coordinate values.
- A frame where `m_left == 0`, `m_right == 0`, `m_pose == 0`, or `m_norm == 0` retains its exact zero/fallback coordinates and exact zero indicator when sampled.
- No interpolation or extrapolation ever crosses a missing-landmark boundary.

---

## 8. Reproducibility

Consistent with Experiment 4A, `AugmentedLandmarkDataset` computes an independent deterministic seed per `(base_seed, idx, epoch)`:

```python
temporal_seed = (self.base_seed + idx * 1299709 + self.epoch * 15485863 + 17) % (2**31 - 1)
```

- Same `(base_seed, idx, epoch)` → identical sampled speed factor and identical index mapping, independent of Python process order or DataLoader worker scheduling.
- Different epochs → distinct sampled speed factors.
- Spatial seed formula remains completely unchanged from Experiment 4A.

---

## 9. Training-Only Enforcement

- `TrainingConfig` adds `temporal_augmentation_enabled: bool = False`, `temporal_min_speed_factor: float = 0.90`, `temporal_max_speed_factor: float = 1.10` (disabled by default).
- `train_gru()` wraps **only** `train_dataset` when either spatial or temporal augmentation is enabled; `val_dataset` is never wrapped.
- CLI flags `--augment-spatial` and `--augment-temporal` are completely independent. Experiment 4B runs with `--augment-temporal` ONLY (`augmentation_enabled=False`).
- `AugmentedLandmarkDataset` enforces a hard `RuntimeError` if `is_training=True` is ever combined with a `"test"` split directory path (checking both `split_dir.name` and all parent path parts).

---

## 10. Risks and Limitations

1. **Duplicate / dropped frames:** At `s = 0.90`, ~10% of frames are repeated; at `s = 1.10`, ~9% are skipped. For 45–178 frame clips at 25 FPS, this is conservative and preserves brief gestures.
2. **Batch padding overhead:** Sequences up to 178 frames slightly widen the padded batch tensor when combined with shorter clips (~11% overhead worst-case), handled safely by `pack_padded_sequence` and mask-aware mean pooling.
3. **Small validation set (`N = 61`):** A single sample flip equals ~1.64 pp accuracy. Small metric differences on Signer 6 cannot be claimed statistically significant without formal testing and larger evaluation cohorts.

---

## 11. Proposed Test Cases

Implemented in `backend/tests/test_temporal_augmentation.py` (covering all 30 requirements):
- Identity at `s = 1.0`, shorter sequence for `s > 1.0`, longer sequence for `s < 1.0`.
- First and final frame preservation, chronological order, no reversal/shuffling.
- `(T, 229)` shape, exact indicator preservation, missing left/right/pose/norm-invalid frames preserved.
- No landmark interpolation (every output frame is bit-for-bit identical to an input frame).
- No NaN/Inf, source tensor immutability, short sequence min-length handling.
- Rejection of invalid speed factors, reversed ranges, NaN/Inf, and invalid `min_frames`.
- Deterministic per-sample/per-epoch seeding, variation across epochs, disabled mode identity.
- Validation immutability, test-split guard, collator compatibility with variable lengths.
- Backward compatibility of Experiment 4A spatial, pooling, and preprocessing test suites.

---

## 12. Audit Verdict

**SAFE TO IMPLEMENT.**

The `[0.90, 1.10]` range is empirically well-matched to the observed ~9.4% tempo difference between Signers 1–5 (`mean 89.85` frames) and Signer 6 (`mean 98.25` frames), keeps every training clip well above `min_frames = 10` (minimum `45` frames), and upholds the zero-fabrication contract via nearest-neighbour whole-frame resampling.
