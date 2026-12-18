# SignBridge AI — Step 3.12: Experiment 4B — Temporal Speed Scaling Report

**Document ID:** `docs/temporal-speed-scaling-experiment-report.md`
**Milestone:** Step 3.12 — Experiment 4B (Temporal Speed Scaling)
**Date:** December 2026
**Status:** Complete — Ready for Commit Review
**Primary Control:** Experiment 3A (`models/checkpoints/exp3_dropout_04/best_gru_model.pt`)
**Secondary Reference:** Experiment 4A (`models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt`)
**Checkpoint:** `models/checkpoints/exp4b_temporal_speed_scaling/best_gru_model.pt`
**Safety Status:** Signer 7 test partition strictly untouched.

---

## 1. Experiment Objective

Evaluate whether conservative, nearest-neighbour **temporal speed scaling** (`[0.90, 1.10]`) applied solely to training sequences improves cross-signer generalization of the Bi-GRU sentence classifier over the primary control (**Experiment 3A**), while keeping spatial augmentation disabled and all other hyperparameters identical.

---

## 2. Background and Motivation

Previous milestones established:
- **Experiment 3A (Primary Control):** Bi-GRU + mean pooling + dropout 0.4 + AdamW (`lr=0.001`, `wd=0.0001`) reached **52.46%** accuracy (`32/61`), **0.3826** global 71-class macro-F1, **0.4454** active-class macro-F1, **2.2791** validation loss at epoch 39 (`328.99s`).
- **Experiment 4A (Secondary Reference):** Spatial coordinate jitter (`sigma=0.01`, clip `±3*sigma`) reached **52.46%** accuracy (`32/61`), **0.3850** macro-F1, **0.4481** active-class macro-F1, **2.2795** validation loss at epoch 39 (`284.36s`) — classified as promising but inconclusive because zero samples moved from incorrect to correct.

Inspection of the training (Signers 1–5) and validation (Signer 6) duration distributions revealed an observed tempo shift:
- Training (`n=298`): min `50`, median `89.0`, mean `89.85`, max `160` frames.
- Validation (`n=61`): min `62`, median `98.0`, mean `98.25`, max `146` frames.

Signer 6 signs approximately **9.4% slower on average** than Signers 1–5. Modest `±10%` temporal speed scaling directly covers that tempo gap without modifying spatial anatomy or fabricating landmark coordinates.

---

## 3. Dataset and Split Details

| Split | Signers | Usable Samples | Active Classes | Status |
|---|---|---:|---:|---|
| Train | Signers 1–5 | 298 | 71 | Augmented dynamically in memory (temporal only) |
| Validation | Signer 6 | 61 | 61 | Strictly unaugmented |
| Test | Signer 7 | 65 | — | **Strictly untouched / never accessed** |

Feature tensor layout (`Candidate B`, `(T, 229)`):
- `[0:63]` Left hand (21 × 3)
- `[63:126]` Right hand (21 × 3)
- `[126:225]` Pose (33 × 3)
- `[225:229]` `[m_left, m_right, m_pose, m_norm]`

---

## 4. Design and Safety Decisions

Documented in full in `docs/temporal-speed-scaling-design-review.md`. Key guarantees:
- **Zero data fabrication:** Whole-frame nearest-neighbour selection only; no linear interpolation across missing-landmark boundaries.
- **Zero indicator drift:** All four indicators `[225:229]` are copied verbatim with their frame's coordinates and aligned identically in `presence_mask`.
- **Missingness never inferred from zero coordinates:** Missing/fallback frames keep their exact values when resampled.
- **Endpoint and order preservation:** First frame (`0`), final frame (`T - 1`), and strictly non-decreasing chronological order are guaranteed.
- **No truncation at 160 frames:** Slowing a 160-frame clip by `0.90×` yields `178` frames (`15` training clips can exceed `160` at the extreme `0.90` bound). Truncation was avoided because it would destroy the end of a sign; `SequenceBatchCollator` and `pack_padded_sequence` handle variable lengths natively.
- **Short-sequence guard:** `min_frames = 10` enforced; clips shorter than `min_frames` pass through unmodified instead of being artificially inflated. All 298 training clips have `T >= 50`, so at `1.10×` the shortest resampled clip is `45` frames (`0` clips below `30` or `10`).

---

## 5. Temporal Resampling Methodology

Explicit speed-factor convention:
- `speed_factor > 1.0`: faster signing (fewer sampled frames, `T_new < T`).
- `speed_factor < 1.0`: slower signing (more sampled frames, `T_new > T`).
- `speed_factor == 1.0`: unchanged original sequence.

Algorithm (`backend/app/ml/augmentation/temporal.py`):
1. Validate `features` shape `(T, 229)`, optional `presence_mask` shape `(T, 4)`, finiteness, and `speed_factor > 0`.
2. Compute `target_len = max(min_frames, int(round(T / speed_factor)))` (or identity if `T < min_frames` or `speed_factor == 1.0`).
3. Compute monotonic nearest-neighbour indices:
   ```python
   indices = np.rint(np.linspace(0, T - 1, target_len)).astype(np.int64)
   indices[0] = 0
   indices[-1] = T - 1
   indices = np.clip(indices, 0, T - 1)
   ```
4. Return `np.copy(features[indices])` and aligned `np.copy(presence_mask[indices])`.

Prohibited operations (never implemented): linear/cubic interpolation, temporal reversal, frame shuffling, arbitrary frame deletion, or per-coordinate independent resampling.

---

## 6. Implementation Architecture

- **New module:** `backend/app/ml/augmentation/temporal.py` (`TemporalAugmentationConfig`, `compute_resample_indices`, `TemporalSpeedScaleAugmenter`).
- **Package exports:** `backend/app/ml/augmentation/__init__.py`.
- **Dataset wrapper:** `backend/app/ml/augmentation/dataset_wrapper.py` extended with optional `temporal_augmenter` (default `None`), independent deterministic seed derivation, and parent-segment `"test"` split guard.
- **Training config:** `backend/app/ml/training/config.py` added `temporal_augmentation_enabled: bool = False`, `temporal_min_speed_factor: float = 0.90`, `temporal_max_speed_factor: float = 1.10`.
- **Training loop:** `backend/app/ml/training/train.py` wraps `train_dataset` when either spatial or temporal augmentation is enabled, printing explicit active/disabled status for each. `val_dataset` is never wrapped.
- **Training CLI:** `scripts/train_gru.py` added `--augment-temporal`, `--temporal-min-speed`, and `--temporal-max-speed`.
- **Evaluation script:** `scripts/evaluate_exp4b_validation.py` (validation-only, Signer 7 guard, read-only comparison against Exp 3A and Exp 4A).
- **Backward compatibility:** Both spatial and temporal augmentations default to `False` and are independently selectable.

---

## 7. Configuration

Exact diff against Experiment 3A (`models/checkpoints/exp3_dropout_04/training_config.json`):
- `checkpoint_dir`: `models/checkpoints/exp3_dropout_04` → `models/checkpoints/exp4b_temporal_speed_scaling`
- `augmentation_enabled`: `False` (spatial jitter disabled)
- `temporal_augmentation_enabled`: `True`
- `temporal_min_speed_factor`: `0.90`
- `temporal_max_speed_factor`: `1.10`

All other settings (`seed=42`, `input_dim=229`, `hidden_dim=128`, `num_layers=1`, `bidirectional=True`, `dropout=0.4`, `pooling_strategy="mean"`, `batch_size=16`, `learning_rate=0.001`, `weight_decay=0.0001`, `epochs=100`, `early_stopping_patience=10`, `grad_clip_norm=1.0`, `min_frames=10`, `label_key="sentence_text"`, `filter_suitability=True`, `device="cpu"`) are identical.

---

## 8. Reproducibility

Per-sample/per-epoch deterministic seeding inside `AugmentedLandmarkDataset`:
- Spatial seed (unchanged from Exp 4A): `(base_seed + idx * 7919 + epoch * 104729) % (2**31 - 1)`
- Temporal seed (independent prime multipliers): `(base_seed + idx * 1299709 + epoch * 15485863 + 17) % (2**31 - 1)`

Resampling depends solely on `(base_seed, idx, epoch)` and is independent of Python process ordering or DataLoader worker scheduling.

---

## 9. Test Results

Executed using `backend\.venv\Scripts\python.exe` (PyTorch `2.15.0+cpu`, NumPy `1.26.4`, pytest `9.2.0`):

- **Focused temporal test suite (`backend/tests/test_temporal_augmentation.py`):** **44 passed, 0 failed, 0 skipped** in `8.96s`.
- **Offline ML/preprocessing/augmentation regression suite (6 files):** **143 passed, 0 failed, 0 skipped** in `13.14s`:
  - `test_temporal_augmentation.py`: 44 passed
  - `test_data_augmentation.py`: 21 passed (Exp 4A spatial suite intact)
  - `test_ml_components.py`: 11 passed
  - `test_pooling_strategies.py`: 11 passed
  - `test_attention_pooling.py`: 12 passed
  - `test_preprocessing.py`: 44 passed
- **Not executed in this step (disclosed explicitly):**
  - `backend/tests/test_archive_downloader.py` (10 tests: previously 6 passed, 4 `@pytest.mark.network` failed with HTTP 403 in sandboxed network).
  - `backend/tests/test_health.py` (4 tests: previously unverified due to FastAPI `TestClient` hang in sandbox).
- **Syntax compilation (`py_compile`):** Passed with exit code `0` across all new and modified Python files.

---

## 10. Training Configuration

Command executed (single controlled run, no retries):
```powershell
backend\.venv\Scripts\python.exe scripts/train_gru.py `
  --epochs 100 --batch-size 16 --lr 0.001 --weight-decay 0.0001 `
  --hidden-dim 128 --num-layers 1 --dropout 0.4 --pooling-strategy mean `
  --patience 10 --seed 42 --device cpu `
  --data-dir data/processed/isl_csltr_tensors_v2 `
  --checkpoint-dir models/checkpoints/exp4b_temporal_speed_scaling `
  --model-name best_gru_model.pt `
  --augment-temporal --temporal-min-speed 0.90 --temporal-max-speed 1.10
```

Confirmed startup logs:
- `[AUGMENTATION] Temporal speed scaling active on training split: range=[0.9, 1.1], min_frames=10`
- `[AUGMENTATION] Spatial jitter: DISABLED`

---

## 11. Training Results

- **Best epoch:** `44` (selected by validation global 71-class macro-F1).
- **Early stopping:** Halted at epoch `54` after 10 epochs without validation macro-F1 improvement.
- **Duration:** `366.54` seconds (~6.1 min on CPU; `+37.55s` vs. Exp 3A's `328.99s` due to 5 extra epochs and up to 178-frame padded batches).
- **At best epoch (44):** train loss `1.0567`, train acc `77.18%`, val loss `2.1377`, val acc `54.10%`, val macro-F1 `0.3920`.
- **At final epoch (54):** train loss `0.5994`, train acc `88.26%`, val loss `2.2432`, val acc `44.26%`, val macro-F1 `0.3110`.

---

## 12. Independent Validation Results (Signer 6 Only)

Evaluated via `scripts/evaluate_exp4b_validation.py --duration-sec 366.54`:
- **Checkpoint reproduction check:**
  - Macro-F1: `0.3920` (reported `0.3920`) — **PASS**
  - Accuracy: `0.5410` (reported `0.5410`) — **PASS**
- **Validation Accuracy:** **54.10%** (`33 / 61` correct; `28` misclassified)
- **Global 71-Class Macro-F1:** **0.3920**
- **Active-Class Macro-F1 (61 active classes):** **0.4563**
- **Macro-Precision:** **0.3620**
- **Macro-Recall:** **0.4648**
- **Validation Loss:** **2.1377**
- **Unique Predicted Classes:** `41 / 71`
- Full per-class metrics, `71×71` confusion matrix, and all 28 misclassified validation examples are stored in `reports/temporal_speed_scaling_results.json`.

---

## 13. Comparison with Experiment 3A (Primary Control)

| Metric | Exp 3A (Primary Control) | Exp 4B (Temporal Speed Scaling) | Absolute Delta (4B − 3A) |
|---|---:|---:|---:|
| **Validation Accuracy** | 52.46% (`32/61`) | **54.10% (`33/61`)** | **+1.64 pp (+1 sample)** |
| **Global 71-Class Macro-F1** | 0.3826 | **0.3920** | **+0.0094** |
| **Active-Class Macro-F1** | 0.4454 | **0.4563** | **+0.0109** |
| **Macro-Precision** | 0.3549 | **0.3620** | **+0.0071** |
| **Macro-Recall** | 0.4507 | **0.4648** | **+0.0141** |
| **Validation Loss (best ckpt)** | 2.2791 | **2.1377** | **-0.1414** |
| **Unique Predicted Classes** | 41 | 41 | 0 |
| **Best Epoch** | 39 | 44 | +5 epochs |
| **Train Acc at Best Epoch** | 69.13% | 77.18% | +8.05 pp |
| **Final Epoch / Train Acc** | Ep 49 / 85.57% | Ep 54 / 88.26% | +5 ep / +2.69 pp |
| **Training Duration** | 328.99s | 366.54s | +37.55s |

### Discrete Validation Prediction Shifts (Exp 4B vs. Exp 3A)

`10` total predictions changed (`3` wrong→right, `2` right→wrong, `5` wrong→wrong; net `+1` correct):
- **Wrong → Right (3):**
  - `cold_4`: `i got hurt` → `i am feeling cold` (correct)
  - `outside_3`: `i am fine. thank you sir` → `shall we go outside` (correct)
  - `room_3`: `do you need something` → `He is going into the room` (correct)
- **Right → Wrong (2):**
  - `congratulations_4`: `congratulations` → `you are good`
  - `difference_4`: `it does not make any difference to me` → `do not be stubborn`
- **Wrong → Wrong (5):** `angry_4`, `crying_4`, `happen`, `pour_4`, `truth_3`.

---

## 14. Comparison with Experiment 4A (Secondary Reference)

| Metric | Exp 4A (Spatial Jitter) | Exp 4B (Temporal Speed Scaling) | Absolute Delta (4B − 4A) |
|---|---:|---:|---:|
| **Validation Accuracy** | 52.46% (`32/61`) | **54.10% (`33/61`)** | **+1.64 pp (+1 sample)** |
| **Global 71-Class Macro-F1** | 0.3850 | **0.3920** | **+0.0070** |
| **Active-Class Macro-F1** | 0.4481 | **0.4563** | **+0.0082** |
| **Macro-Precision** | 0.3596 | **0.3620** | **+0.0024** |
| **Macro-Recall** | 0.4507 | **0.4648** | **+0.0141** |
| **Validation Loss (best ckpt)** | 2.2795 | **2.1377** | **-0.1418** |
| **Unique Predicted Classes** | 41 | 41 | 0 |
| **Best Epoch** | 39 | 44 | +5 epochs |
| **Training Duration** | 284.36s | 366.54s | +82.18s |

Prediction shifts vs. Exp 4A: `9` total changed (`3` wrong→right, `2` right→wrong, `4` wrong→wrong; net `+1` correct).

---

## 15. Per-Class Observations

- Top predicted classes remain well-dispersed (`41` unique predicted classes out of `71`, top class `you can do it` with `5` predictions — identical count to Exp 3A).
- No class collapse occurred; `33` active classes were recalled accurately vs. `32` in Exp 3A/4A.
- Complete per-class precision, recall, F1, support, TP/FP/FN, and the `71×71` confusion matrix are recorded in `reports/temporal_speed_scaling_results.json`.

---

## 16. Limitations

1. **Small validation set (`N = 61`, 1 signer):** Each sample represents **1.64 pp** in accuracy. A net `+1` sample (`3` gained, `2` lost) sits right on the resolution floor of Signer 6.
2. **Single random seed (`42`):** No multi-seed variance estimate or formal statistical significance test was run.
3. **Checkpoint-epoch confounding for validation loss:** Exp 3A's epoch 44 already had `val_loss = 2.1700` (vs. `2.2791` at its selected epoch 39). Thus, part of the `-0.1414` validation-loss difference reflects selecting a later epoch (`44` vs. `39`), not solely temporal regularization.
4. **Overfitting persists:** Training accuracy still rose to `88.26%` by epoch 54 while validation accuracy fell back to `44.26%` (`val_loss = 2.2432`).
5. **Generalization caveat:** This result does **not** prove improved real-world ISL recognition or statistical significance.

---

## 17. Scientific Interpretation

**Observed measurements (verified facts):**
- Every primary validation metric moved slightly higher than both Exp 3A and Exp 4A (`acc +1.64 pp`, `macro-F1 +0.0094`, `active macro-F1 +0.0109`, `precision +0.0071`, `recall +0.0141`, `val_loss -0.1414`).
- Unlike Exp 4A (which had `0` wrong→right flips), Exp 4B genuinely altered 10 discrete predictions (`3` wrong→right, `2` right→wrong, `5` wrong→wrong).
- Peak validation occurred 5 epochs later (`44` vs. `39`), and training did not collapse or degrade validation performance.

**Hypotheses (not proven by this single run):**
- Because Signer 6 signs ~9.4% slower than Signers 1–5 on average, `±10%` temporal speed scaling may have modestly improved alignment of temporal representations for slower clips while keeping shorter gestures intact.
- However, given the small net gain (`+1` sample out of `61`, with `2` regressions), variance from training trajectory perturbation on a single seed cannot be ruled out.

---

## 18. Final Recommendation

**Verdict: RETAIN AS OPTIONAL (KEEP DISABLED BY DEFAULT).**

Temporal speed scaling (`[0.90, 1.10]`, nearest-neighbour whole-frame resampling) is the strongest single-seed candidate tested so far on Signer 6 (**54.10%**, **0.3920 macro-F1**), strictly preserves the zero-fabrication contract, and leaves existing experiments fully intact. Because it is a single-seed result on `N = 61` validation samples, **keep it optional and disabled by default** until validated further (for example, a controlled multi-seed comparison or a carefully gated Experiment 4C combining spatial jitter and temporal speed scaling). Do **not** touch Signer 7 until final model selection is complete.
