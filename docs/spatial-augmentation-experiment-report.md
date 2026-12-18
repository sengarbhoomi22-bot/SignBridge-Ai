# SignBridge AI — Experiment 4A: Spatial Coordinate Jitter Regularization Report

**Document ID:** `docs/spatial-augmentation-experiment-report.md`
**Milestone:** Step 3.11 — Data Augmentation (Spatial Coordinate Jitter)
**Date:** November 2026
**Status:** Evaluation Complete
**Architecture:** Bidirectional GRU (1 layer, hidden 128) with Mask-Aware Temporal Mean Pooling
**Dataset:** ISL-CSLTR (Signers 1–5 Train: 298 samples, Signer 6 Val: 61 samples)
**Safety Status:** Signer 7 test partition strictly untouched.

---

## 1. Executive Summary

Experiment 4A investigated whether introducing conservative Gaussian coordinate jitter ($N(0, \sigma^2)$ with $\sigma=0.01$ clipped at $\pm 3\sigma$) to valid landmark articulators during training improves cross-signer generalization to unseen Signer 6.

### Key Results Summary

| Metric | Experiment 3A (Baseline Best) | Experiment 4A (Spatial Jitter) | Delta |
|---|---|---|---|
| **Validation Accuracy** | 52.46% | **52.46%** | +0.00 pp |
| **Global 71-Class Macro-F1** | 0.3826 | **0.3850** | **+0.0024** |
| **Active-Class Macro-F1** | 0.4454 | **0.4481** | **+0.0027** |
| **Macro-Precision** | 0.3549 | **0.3596** | **+0.0047** |
| **Macro-Recall** | 0.4507 | **0.4507** | +0.0000 |
| **Validation Loss** | 2.2791 | **2.2795** | +0.0004 |
| **Correct / Total Samples** | 32 / 61 | **32 / 61** | +0 samples |
| **Unique Predicted Classes** | 41 | **41** | +0 classes |
| **Best Checkpoint Epoch** | 39 | **39** | — |
| **Train Acc at Best Epoch (Epoch 39)** | 69.13% | **69.13%** | +0.00 pp |
| **Final Training Accuracy (Epoch 49)** | 85.57% | **85.57%** | +0.00 pp |
| **Training Duration** | 328.99s | **284.36s** | -44.63s |

---

## 2. Existing Pipeline Integration Details

Data augmentation was integrated via a dedicated, modular package: `backend/app/ml/augmentation/`:
- `config.py`: `SpatialAugmentationConfig` dataclass storing `enabled`, `sigma`, `clip_sigma`, and `seed`.
- `spatial.py`: `SpatialJitterAugmenter` class performing in-memory coordinate perturbation on valid articulators only.
- `dataset_wrapper.py`: `AugmentedLandmarkDataset` wrapping `ISLLandmarkDataset` dynamically during training without mutating raw tensors on disk.
- `backend/app/ml/training/train.py`: Wrapped `train_dataset` conditionally when `config.augmentation_enabled=True`. `val_dataset` remains untouched.
- `backend/app/ml/training/config.py`: Added `augmentation_enabled`, `augmentation_sigma`, `augmentation_clip_sigma` (default `enabled=False` ensures 100% backward compatibility).
- `scripts/train_gru.py`: Added CLI flags `--augment-spatial`, `--augment-sigma`, `--augment-clip-sigma`.

Existing files modified:
1. `backend/app/ml/training/config.py`: Added optional augmentation fields.
2. `backend/app/ml/training/train.py`: Added wrapper instantiation and `train_dataset.set_epoch(epoch)`.
3. `scripts/train_gru.py`: Added CLI arguments.

No modifications were made to `gru_classifier.py`, `collate.py`, or `dataset.py`.

---

## 3. Verified 229D Feature Layout

The feature layout was audited directly from `scripts/preprocess_isl_csltr.py` (`assemble_topology_vector` and `normalize_coordinates`):

| Slice | Dimension | Articulator / Modality | Mathematical Interpretation |
|---|---|---|---|
| `[0 : 63]` | 63 | Left Hand (21 × 3D) | Normalized image coordinates centered on torso anchor `(x-cx)/s`, `(y-cy)/s`, and scaled depth `z/s`. |
| `[63 : 126]` | 63 | Right Hand (21 × 3D) | Normalized image coordinates centered on torso anchor `(x-cx)/s`, `(y-cy)/s`, and scaled depth `z/s`. |
| `[126 : 225]` | 99 | Pose (33 × 3D) | Normalized torso-centered coordinates `(x-cx)/s`, `(y-cy)/s`, and scaled depth `z/s`. |
| `[225 : 229]` | 4 | Presence / Validity Indicators | `[m_left, m_right, m_pose, m_norm]`: factual binary detection/fallback indicators. |

Presence Flags:
- Index 225 (`m_left`): 1.0 if left hand detected, else 0.0.
- Index 226 (`m_right`): 1.0 if right hand detected, else 0.0.
- Index 227 (`m_pose`): 1.0 if pose detected, else 0.0.
- Index 228 (`m_norm`): 1.0 if torso normalization anchor was computed from shoulders, else 0.0.

Because coordinates are torso-centered, a coordinate value of 0.0 can be a valid coordinate (at the torso midpoint). Missing articulators are **never inferred from coordinate values**; they are strictly determined from `m_left`, `m_right`, `m_pose`.

---

## 4. Augmentation Algorithm

For each sample in the training batch:
1. Copy raw features `(T, 229)` to avoid in-place mutation.
2. Sample independent Gaussian noise vectors for valid articulators:
   $$\epsilon \sim N(0, \sigma^2),\quad \epsilon_{\text{clipped}} = \text{clip}(\epsilon, -3\sigma, +3\sigma)$$
3. For each frame $t \in [0, T-1]$:
   - If $m_{\text{norm}}[t] \le 0.0$: bypass frame entirely (no coordinates modified).
   - If $m_{\text{left}}[t] > 0.0$: $x_{\text{left}}[t] \leftarrow x_{\text{left}}[t] + \epsilon_{\text{left}}[t]$. Else: leave unchanged.
   - If $m_{\text{right}}[t] > 0.0$: $x_{\text{right}}[t] \leftarrow x_{\text{right}}[t] + \epsilon_{\text{right}}[t]$. Else: leave unchanged.
   - If $m_{\text{pose}}[t] > 0.0$: $x_{\text{pose}}[t] \leftarrow x_{\text{pose}}[t] + \epsilon_{\text{pose}}[t]$. Else: leave unchanged.
4. Verify indicators `[225:229]` are bit-for-bit identical to source.
5. Verify no NaN or Inf values were created.

---

## 5. Missing-Landmark Safety Mechanisms

- **Zero-Fabrication Contract:** If an articulator was not detected during MediaPipe extraction, its coordinates remain exact zeros. Noise is never added to absent articulators.
- **Indicator Preservation:** Presence indicators are never perturbed.
- **Normalization Validity Guard:** Unreliable frames where shoulder anchors expired or fell back receive zero perturbation.
- **Non-Destructive Processing:** All augmentation occurs in dynamic memory during training data fetching; disk `.npz` files are untouched.

---

## 6. Training-Only Integration Verification

- `train_gru` wraps only `train_dataset` with `AugmentedLandmarkDataset(is_training=True)`.
- `val_dataset` is passed directly to `DataLoader` without wrapping (`is_training=False`).
- A hard safety check inside `AugmentedLandmarkDataset.__init__` inspects the directory path: if the path contains `"test"`, instantiation with `is_training=True` immediately raises a `RuntimeError`.
- Validation and test forward passes evaluate purely unaugmented, factual landmark sequences.

---

## 7. Reproducibility Approach

- Per-sample seed derivation:
  $$\text{sample\_seed} = (\text{base\_seed} + \text{idx} \times 7919 + \text{epoch} \times 104729) \pmod{2^{31} - 1}$$
- This guarantees:
  1. For a given epoch and sample index, the perturbation is strictly identical regardless of worker process scheduling or batch order.
  2. Across training epochs, each sample receives diverse, valid perturbations.
  3. Re-running the training script with seed 42 produces identical training trajectories.

---

## 8. Unit Test Results

Implemented 21 tests in `backend/tests/test_data_augmentation.py`:
- `test_missing_left_hand_coords_unchanged`: PASSED
- `test_missing_right_hand_coords_unchanged`: PASSED
- `test_missing_pose_coords_unchanged`: PASSED
- `test_presence_indicators_never_modified`: PASSED
- `test_normalization_invalid_frames_unchanged`: PASSED
- `test_valid_coordinates_receive_perturbations`: PASSED
- `test_jitter_within_configured_clipping_bound`: PASSED
- `test_output_dimension_remains_229`: PASSED
- `test_sequence_length_remains_unchanged`: PASSED
- `test_no_nan_values_introduced`: PASSED
- `test_no_infinite_values_introduced`: PASSED
- `test_original_source_tensors_not_modified`: PASSED
- `test_same_seed_produces_reproducible_output`: PASSED
- `test_different_seeds_produce_different_output`: PASSED
- `test_augmentation_disabled_mode_preserves_original_input`: PASSED
- `test_validation_samples_not_augmented`: PASSED
- `test_test_samples_not_augmented_and_guarded`: PASSED
- `test_padding_values_remain_unchanged_after_collation`: PASSED
- `test_augmentation_variable_length_sequences`: PASSED
- `test_invalid_sigma_values_rejected`: PASSED
- `test_epoch_variation_changes_perturbations`: PASSED

**Result:** 21 / 21 tests passed (100%).

---

## 9. Offline ML/Preprocessing Regression Test Results

Executed 5 offline test files using `backend\.venv\Scripts\python.exe`:
- `backend/tests/test_data_augmentation.py` (21 tests): PASSED
- `backend/tests/test_ml_components.py` (11 tests): PASSED
- `backend/tests/test_pooling_strategies.py` (11 tests): PASSED
- `backend/tests/test_attention_pooling.py` (12 tests): PASSED
- `backend/tests/test_preprocessing.py` (44 tests): PASSED

**Offline ML/preprocessing subset total:** 99 / 99 passed in 8.08s (this is **not** the complete backend test suite of 113 collected tests).

**Additional backend test files (not included in the 99/99 total):**
- `backend/tests/test_archive_downloader.py` (10 tests): 6 passed; 4 network-dependent tests (`@pytest.mark.network`) failed with HTTP 403 in the sandboxed environment.
- `backend/tests/test_health.py` (4 tests): not verified in this audit due to a previously observed FastAPI `TestClient` hang in this sandbox environment.

---

## 10. Experiment 4A Configuration

| Parameter | Value |
|---|---|
| Architecture | `SignBridgeGRUClassifier` |
| Recurrent Layers | 1 |
| Hidden State Dimension | 128 (Bi-directional: 256) |
| Pooling Strategy | `mean` (mask-aware) |
| Dropout Rate | 0.4 |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Weight Decay | 0.0001 |
| Batch Size | 16 |
| Random Seed | 42 |
| Early Stopping Patience | 10 epochs on validation macro-F1 |
| Max Epochs | 100 |
| Augmentation Strategy | Gaussian Spatial Jitter |
| Jitter $\sigma$ | 0.01 |
| Jitter Clipping | $\pm 3\sigma = \pm 0.03$ |
| Checkpoint Path | `models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt` |

---

## 11. Training Results

- Early stopping triggered at **Epoch 49** (patience 10, no improvement after epoch 39).
- Best checkpoint epoch: **39**.
- Training accuracy at best epoch: **69.13%** (loss: 1.4060).
- Final training accuracy at epoch 49: **85.57%** (loss: 0.7852).
- Training duration: **284.36 seconds** (~4.7 minutes).

---

## 12. Independent Validation Metrics

Evaluated exclusively on Signer 6 validation partition (61 samples):
- Accuracy: **52.46%** (32 / 61 correct)
- Global 71-Class Macro-F1: **0.3850**
- Active-Class Macro-F1: **0.4481** (over 61 classes with support $\ge 1$)
- Macro-Precision: **0.3596**
- Macro-Recall: **0.4507**
- Validation Loss: **2.2795**
- Unique Predicted Classes: **41** / 71

Re-evaluation verification: Reproduced reported checkpoint metrics with $\Delta = 0.0000$ (PASS).

---

## 13. Comparison with Experiment 3A

| Dimension | Experiment 3A | Experiment 4A | Comparison |
|---|---|---|---|
| Accuracy | 52.46% (32/61) | 52.46% (32/61) | Identical discrete correct count |
| Global Macro-F1 | 0.3826 | 0.3850 | **+0.0024 (+0.24% macro-F1 gain)** |
| Active-Class Macro-F1 | 0.4454 | 0.4481 | **+0.0027 (+0.27% active F1 gain)** |
| Macro-Precision | 0.3549 | 0.3596 | **+0.0047 (+0.47% precision gain)** |
| Macro-Recall | 0.4507 | 0.4507 | Identical recall |
| Val Loss | 2.2791 | 2.2795 | $+0.0004$ (virtually identical) |
| Best Epoch | 39 | 39 | Identical peak epoch |

---

## 14. Overfitting Analysis

- Comparing `models/checkpoints/exp3_dropout_04/training_history.json` and `models/checkpoints/exp4a_spatial_jitter/training_history.json`, training dynamics were nearly identical across the 49-epoch run:
  - At epoch 39 (best epoch), both Exp 3A and Exp 4A recorded **69.13%** training accuracy (loss: `1.4033` in Exp 3A vs. `1.4060` in Exp 4A).
  - At epoch 49 (early stopping halt), both Exp 3A and Exp 4A recorded **85.57%** training accuracy (loss: `0.7863` in Exp 3A vs. `0.7852` in Exp 4A; **0.00 pp** difference in final training accuracy).
  - Validation accuracy at epoch 49 was **49.18%** in both runs (`val_loss`: `2.1497` in Exp 3A vs. `2.1590` in Exp 4A).
- Spatial jitter at $\sigma=0.01$ did not materially alter the train-validation generalization gap compared with Experiment 3A.

---

## 15. Limitations and Uncertainty

- **Validation Sample Size Constraint:** The Signer 6 validation set contains only 61 samples across 71 classes (61 active classes). One sample corresponds to approximately 1.64 percentage points of accuracy.
- **Per-Class Prediction Shift:** Comparing `reports/weight_decay_experiment_results.json` (Exp 3B, which has identical discrete predictions to Exp 3A) and `reports/spatial_augmentation_results.json` (Exp 4A) shows that **only two classes changed** their false-positive counts, while **no validation sample changed from incorrect to correct** (accuracy remained 32/61 = 52.46%, macro-recall remained 0.4507):
  - `i am suffering from fever`: FP `1 → 0`, precision `0.5000 → 1.0000`, F1 `0.6667 → 1.0000`
  - `do not make me angry`: FP `1 → 2`, precision `0.5000 → 0.3333`, F1 `0.6667 → 0.5000`
- **Statistical Interpretation:** The small deltas in global macro-F1 (`0.3826 → 0.3850`, `+0.0024`), active-class macro-F1 (`0.4454 → 0.4481`, `+0.0027`), and macro-precision (`0.3549 → 0.3596`, `+0.0047`) arise from that single false-positive shift rather than new correct classifications. They are **not** evidence of a statistically significant improvement or better cross-signer generalization.
- **No Formal Significance Test:** No formal statistical significance test or confidence interval was computed for this single-seed comparison.

---

## 16. Whether Spatial Jitter Should Be Retained

**Verdict: PROMISING BUT INCONCLUSIVE (RETAIN AS OPTIONAL, DISABLED BY DEFAULT)**
- Spatial coordinate jitter ($\sigma=0.01$, clip $\pm 3\sigma$) preserved accuracy at 52.46% (32/61), yielded slightly higher macro-F1 (`0.3850` vs. `0.3826`) and macro-precision (`0.3596` vs. `0.3549`), and completed in `284.36s` compared with Exp 3A's `328.99s` (`-44.63s`).
- Because no additional validation sample was classified correctly and the train-validation gap remained essentially unchanged, Experiment 4A should be treated as a **promising but inconclusive** augmentation result. Keep augmentation configurable and disabled by default until further controlled experiments (and broader validation evidence) justify enabling it in the default stack.

---

## 17. Recommendation for the Next Experiment

- **Next Step:** Proceed to **Experiment 4B (Temporal Speed Scaling)** as an independent single-variable experiment.
- Evaluate sequence resampling with speed ratio $r \in [0.8, 1.2]$ using nearest-neighbor frame mapping.
- Only consider combining spatial and temporal augmentation (Experiment 4C) after Experiment 4B is completed and evaluated independently.
