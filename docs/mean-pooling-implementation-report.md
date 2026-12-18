# SignBridge AI — Experiment 1: Mask-Aware Temporal Mean Pooling Implementation Report

**Date:** 2026-11-16  
**Status:** Complete & Verified  
**Target Checkpoint Directory:** `models/checkpoints/exp1_mean_pooling/`  
**Verdict:** **READY FOR MEAN-POOLING TRAINING**

---

## 1. Executive Summary

As formulated in the revised architecture and improvement review ([`docs/gru-improvement-design-review.md`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/docs/gru-improvement-design-review.md)), **Experiment 1** implements **Mask-Aware Temporal Mean Pooling** as a direct, hypothesis-driven alternative to the baseline bidirectional GRU endpoint pooling.

The implementation introduces a configurable pooling strategy (`endpoint` vs. `mean`), maintains complete backward compatibility with legacy checkpoints and the inference engine, preserves the 256-dimensional classifier interface, respects padding boundaries strictly via dynamic masking, and avoids discarding frames where hands are absent.

All 11 newly developed pooling unit tests and 55 existing regression unit tests (66 total tests) passed with zero regressions. The existing baseline checkpoint ([`models/checkpoints/gru_baseline_v1/best_gru_model.pt`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/models/checkpoints/gru_baseline_v1/best_gru_model.pt)) was verified on disk and loads without warning or modification.

---

## 2. Modified Files & Component Summary

| File | Change Type | Summary of Modifications |
| :--- | :--- | :--- |
| [`backend/app/ml/models/gru_classifier.py`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/backend/app/ml/models/gru_classifier.py) | Modified | Added `pooling_strategy: str = "endpoint"` to `__init__`, validating against `("endpoint", "mean")`. Implemented vectorized mask-aware temporal mean pooling in `forward()`. Updated `get_config()` to serialize `pooling_strategy` and `from_config()` to default gracefully to `"endpoint"`. |
| [`backend/app/ml/training/config.py`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/backend/app/ml/training/config.py) | Modified | Added `pooling_strategy: str = "endpoint"` field to `TrainingConfig` dataclass with type annotations and serialization compatibility. |
| [`backend/app/ml/training/train.py`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/backend/app/ml/training/train.py) | Modified | Propagated `pooling_strategy=getattr(config, "pooling_strategy", "endpoint")` during `SignBridgeGRUClassifier` model initialization. |
| [`scripts/train_gru.py`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/scripts/train_gru.py) | Modified | Added `--pooling-strategy` CLI argument (choices: `endpoint`, `mean`, default: `endpoint`). Displayed pooling strategy in runtime startup banner. Added dynamic `sys.path` repo root resolution. |
| [`scripts/evaluate_gru.py`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/scripts/evaluate_gru.py) | Modified | Added dynamic `sys.path` repo root resolution to prevent runner execution failures. |
| [`backend/tests/test_pooling_strategies.py`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/backend/tests/test_pooling_strategies.py) | New | 11 comprehensive unit tests verifying endpoint pooling invariance, masked mean pooling correctness, variable batch lengths, padding invariance, hand-absence frame inclusion, gradient stability, serialization, legacy checkpoint loading, inference engine execution, and error handling. |

---

## 3. Mathematical Formulation & Architecture

### 3.1 Bidirectional GRU Hidden Representations

Given an input sequence batch $\mathbf{X} \in \mathbb{R}^{B \times T_{\max} \times D_{\text{in}}}$ with true sample lengths $T_i \in [1, T_{\max}]$, packed sequence processing through a 2-layer bidirectional GRU ($D_{\text{hidden}} = 128$) produces:

$$\mathbf{H} = \text{pad\_packed\_sequence}(\text{GRU}(\text{pack\_padded\_sequence}(\mathbf{X}, \mathbf{T})))$$

At each timestep $t \in [1, T_i]$, the GRU output is the concatenation of the forward and backward hidden representations:

$$\mathbf{h}_t^{(i)} = \left[ \vec{h}_t^{(i)} \,\|\, \overleftarrow{h}_t^{(i)} \right] \in \mathbb{R}^{256}$$

### 3.2 Endpoint Pooling (Baseline / Default)

In endpoint pooling (`pooling_strategy="endpoint"`), the representation concatenates the forward hidden state at the final valid frame $T_i$ with the backward hidden state at the initial frame $t=1$:

$$\mathbf{h}_{\text{endpoint}}^{(i)} = \left[ \vec{h}_{T_i}^{(i)} \,\|\, \overleftarrow{h}_1^{(i)} \right] \in \mathbb{R}^{256}$$

While theoretically incorporating information from the entire sequence via recurrence, $\vec{h}_{T_i}$ and $\overleftarrow{h}_1$ carry recency bias towards the temporal boundary frames where signers are often returning to or departing from neutral resting postures.

### 3.3 Mask-Aware Temporal Mean Pooling (Experiment 1)

In mask-aware temporal mean pooling (`pooling_strategy="mean"`), the sequence embedding is the exact temporal average over all valid $T_i$ timesteps:

$$\mathbf{h}_{\text{mean}}^{(i)} = \frac{1}{T_i} \sum_{t=1}^{T_i} \mathbf{h}_t^{(i)} = \frac{1}{T_i} \sum_{t=1}^{T_i} \left[ \vec{h}_t^{(i)} \,\|\, \overleftarrow{h}_t^{(i)} \right] \in \mathbb{R}^{256}$$

#### Vectorized PyTorch Implementation

```python
# Unpack GRU output: unpacked_out is (batch_size, max_seq_len, 2 * hidden_dim)
unpacked_out, _ = pad_packed_sequence(packed_out, batch_first=True)

if self.pooling_strategy == "endpoint":
    batch_indices = torch.arange(batch_size, device=features.device)
    forward_final = unpacked_out[batch_indices, lengths - 1, :self.hidden_dim]
    backward_final = unpacked_out[batch_indices, 0, self.hidden_dim:]
    seq_embedding = torch.cat([forward_final, backward_final], dim=-1)
elif self.pooling_strategy == "mean":
    max_t = unpacked_out.size(1)
    t_range = torch.arange(max_t, device=features.device).unsqueeze(0)  # (1, max_t)
    lengths_expanded = lengths.unsqueeze(1)                            # (batch_size, 1)
    pad_mask = (t_range < lengths_expanded).float().unsqueeze(-1)       # (batch_size, max_t, 1)

    sum_pooled = torch.sum(unpacked_out * pad_mask, dim=1)              # (batch_size, 256)
    lengths_clamped = torch.clamp(lengths.unsqueeze(1).float(), min=1.0)
    seq_embedding = sum_pooled / lengths_clamped                        # (batch_size, 256)
```

### 3.4 Dimension Preservation

Because the classification head expects input dimension $2 \times D_{\text{hidden}} = 256$:
- $\text{dim}(\mathbf{h}_{\text{endpoint}}) = 128 + 128 = 256$
- $\text{dim}(\mathbf{h}_{\text{mean}}) = 256$

The classification head (`Linear(256, 128) -> ReLU -> Dropout(0.3) -> Linear(128, num_classes)`) remains completely identical and structurally unchanged across both pooling strategies.

---

## 4. Padding-Mask Handling & Zero-Fabrication Safety

### 4.1 Strict Exclusion of Padded Timesteps

Zero-padded frames beyond valid sequence length $T_i$ ($t > T_i$) must not contaminate the sequence representation:
1. `pad_mask = (t_range < lengths_expanded).float().unsqueeze(-1)` yields exact `0.0` for all $t > T_i$.
2. In `torch.sum(unpacked_out * pad_mask, dim=1)`, output representations at padded timesteps are multiplied by $0.0$.
3. The denominator is $T_i = \text{lengths}[i]$, ensuring normalization is performed strictly over the physical duration of the sign.
4. **Verification:** In `test_padding_values_do_not_affect_mean_pooling`, identical physical features with different padding lengths ($T_{\max}=5$ vs $T_{\max}=12$) produce identical mean-pooled embeddings ($\Delta < 10^{-6}$).

### 4.2 Inclusion of Missing-Hand Frames

Under SignBridge AI data invariants:
- Frames where MediaPipe fails to detect hands are normalized with zero-fabrication safety: coordinates remain `0.0`, and presence indicators `left_hand_present` and `right_hand_present` are set to `0.0`.
- Pose and face landmarks continue to provide body orientation and head context.
- Temporal mean pooling computes the average across all valid timesteps $t \in [1, T_i]$. It **does not** discard frames where hands are absent.
- **Verification:** `test_missing_hand_frames_remain_included` confirms that frames with zero hand coordinates and zero hand presence indicators participate in the valid sequence average without raising exceptions or causing NaNs.

---

## 5. Checkpoint Backward & Forward Compatibility

### 5.1 Backward Compatibility (Legacy Checkpoints)

- In `SignBridgeGRUClassifier.__init__`, `pooling_strategy: str = "endpoint"` defaults to `"endpoint"`.
- In `SignBridgeGRUClassifier.from_config(config)`, the configuration is parsed via `pooling_strategy=config.get("pooling_strategy", "endpoint")`.
- When loading `models/checkpoints/gru_baseline_v1/best_gru_model.pt` (which was trained before Experiment 1 and does not have `"pooling_strategy"` in its dictionary):
  1. The dictionary lookup defaults safely to `"endpoint"`.
  2. The model functions identically to its original state.
  3. No keys are missing or unexpected in the PyTorch `state_dict`.
- **Verification:** Tested live on disk via `test_legacy_checkpoint_without_pooling_strategy_defaults_to_endpoint` and `SignBridgeInferenceEngine.load_from_checkpoint()`.

### 5.2 Forward Compatibility (Experiment 1 Checkpoints)

- When `config.pooling_strategy = "mean"` is trained, `get_config()` serializes `"pooling_strategy": "mean"`.
- `SignBridgeInferenceEngine` dynamically instantiates the model via `SignBridgeGRUClassifier.from_config()`, automatically setting `pooling_strategy="mean"` without modifying inference code.
- **Verification:** `test_inference_engine_loads_both_endpoint_and_mean` validates full forward pass and prediction generation using both `"endpoint"` and `"mean"` checkpoints through `SignBridgeInferenceEngine`.

---

## 6. Test Suite Execution & Verification

### 6.1 New Pooling Strategy Test Suite (`backend/tests/test_pooling_strategies.py`)

Command: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_pooling_strategies.py -v`

```text
backend/tests/test_pooling_strategies.py::test_endpoint_pooling_retains_previous_behavior PASSED [  9%]
backend/tests/test_pooling_strategies.py::test_mean_pooling_averages_only_valid_sequence_outputs PASSED [ 18%]
backend/tests/test_pooling_strategies.py::test_different_sequence_lengths_in_same_batch PASSED [ 27%]
backend/tests/test_pooling_strategies.py::test_padding_values_do_not_affect_mean_pooling PASSED [ 36%]
backend/tests/test_pooling_strategies.py::test_missing_hand_frames_remain_included PASSED [ 45%]
backend/tests/test_pooling_strategies.py::test_output_shape_71_classes PASSED [ 54%]
backend/tests/test_pooling_strategies.py::test_gradients_remain_finite PASSED [ 63%]
backend/tests/test_pooling_strategies.py::test_configuration_serialization_and_roundtrip PASSED [ 72%]
backend/tests/test_pooling_strategies.py::test_legacy_checkpoint_without_pooling_strategy_defaults_to_endpoint PASSED [ 81%]
backend/tests/test_pooling_strategies.py::test_inference_engine_loads_both_endpoint_and_mean PASSED [ 90%]
backend/tests/test_pooling_strategies.py::test_invalid_pooling_strategy_raises PASSED [100%]

============================= 11 passed in 6.69s ==============================
```

### 6.2 ML Components & Preprocessing Regression Tests

Command: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_ml_components.py backend/tests/test_preprocessing.py -v`

```text
============================= 55 passed in 6.72s ==============================
```

### 6.3 Verification Summary

- **Total Unit & Regression Tests:** 66 passed, 0 failed.
- **Python Compilation Check:** `py_compile` succeeded on all modified and new files.
- **Git Diff Hygiene:** `git diff --check` clean.
- **Baseline Checkpoint Verification:** Intact at [`models/checkpoints/gru_baseline_v1/best_gru_model.pt`](file:///c:/Users/Bhoomi%20Sengar/SignBridge-Ai/models/checkpoints/gru_baseline_v1/best_gru_model.pt).

---

## 7. Experiment 1 Training Protocol & Safety Invariants

When the user requests initiating training for Experiment 1, the following parameters and safety constraints must be enforced:

1. **Target Checkpoint Directory:** `models/checkpoints/exp1_mean_pooling/`
   - Must never overwrite or delete `models/checkpoints/gru_baseline_v1/`.
2. **Execution Command:**
   ```powershell
   backend\.venv\Scripts\python.exe scripts/train_gru.py --checkpoint-dir models/checkpoints/exp1_mean_pooling --pooling-strategy mean
   ```
3. **Identical Hyperparameters:**
   - Architecture: 2-layer Bidirectional GRU, hidden_dim=128, dropout=0.3
   - Batch size: 16
   - Optimizer: Adam (lr=0.001, weight_decay=1e-4)
   - Loss: CrossEntropyLoss (unweighted, label_smoothing=0.0)
   - Max epochs: 50, Early stopping patience: 10 monitoring validation macro-F1
   - Seed: 42
4. **Data Isolation:**
   - Signers 1–5 (298 samples, 71 classes) strictly for training.
   - Signer 6 (61 samples, 61 classes) strictly for validation.
   - Signer 7 (65 samples, 65 classes) strictly quarantined and unaccessed.

---

## 8. Limitations & Open Questions

1. **Uniform Weighting vs Salience:** Temporal mean pooling weights transition frames equally with peak inflection frames. Whether this dilutes rapid lexical gestures compared to attention pooling remains an empirical question to be evaluated after training.
2. **Macro-F1 as Primary Arbiter:** As established in the design review, model selection will compare validation macro-F1 between `gru_baseline_v1` (3.76%) and `exp1_mean_pooling`.

---

## 9. Final Verdict

$$\mathbf{READY\ FOR\ MEAN\text{-}POOLING\ TRAINING}$$
