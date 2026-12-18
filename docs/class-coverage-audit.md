# SignBridge AI — Step 3.3: Sentence Class Coverage Audit

**Date:** November 2026  
**Auditor:** Automated Engineering Audit (SignBridge ML Architecture)  
**Corpus:** ISL-CSLTR Preprocessed Benchmark Tensors (`data/processed/isl_csltr_tensors_v2/`)  
**Scope:** Sentence category distribution across Train, Validation, and Test partitions; LabelEncoder safety; Evaluation metric behavior; Class imbalance assessment.  
**Verdict (see §9):** ✅ **READY FOR CPU SMOKE TEST**

---

## 1. Executive Summary

This audit evaluates the category-level composition of the preprocessed ISL-CSLTR benchmark corpus across the three signer-independent partitions (`train`, `validation`, and `test`).

### Key Findings

1. **Closed-Set Training Coverage:**
   - **Total Unique Categories Across Entire Corpus:** 71
   - **Training Set Categories:** 71 (100% vocabulary coverage)
   - **Validation Set Categories:** 61 (100% of validation categories are present in training; 0 unseen categories)
   - **Test Set Categories:** 65 (100% of test categories are present in training; 0 unseen categories)
   - **Classes in All Three Partitions (Intersection):** 59 categories
2. **Zero Unseen Evaluation Labels:**
   - Neither the validation split nor the test split contains any sentence category absent from the training set ($\text{Val} \setminus \text{Train} = \emptyset$, $\text{Test} \setminus \text{Train} = \emptyset$).
   - This eliminates the risk of open-set classification failure during validation and testing.
3. **Evaluation Zero-Support Artifact:**
   - 10 training categories do not appear in the validation set (Signer 6).
   - 6 training categories do not appear in the test set (Signer 7).
   - Because 10 classes have 0 support in validation, the standard 71-class Macro-F1 has a theoretical upper bound of **$61 / 71 \approx 85.92\%$** on validation, even with 100% classification accuracy on all validation clips.
4. **Class Imbalance:**
   - Training class support ranges from **1 to 5 samples per class** (mean: 4.20, median: 5.0).
   - 41 of 71 classes (57.7%) have the maximum of 5 training samples.
   - The imbalance ratio is mild ($5:1$). Raw inverse-frequency loss weighting is discouraged because it would over-amplify noise from 1-sample classes that are not even present in the validation set.

---

## 2. Partition Summary and Sample Counts

| Partition | Signers Included | Usable Samples | QC Excluded | Unique Categories | Samples / Class (Min / Max / Mean) |
|---|---|---|---|---|---|
| **Train** | Signers 1, 2, 3, 4, 5 | **298** | 19 | **71** | 1 / 5 / 4.20 |
| **Validation** | Signer 6 (Volunteer) | **61** | 5 | **61** | 1 / 1 / 1.00 |
| **Test** | Signer 7 (Volunteer) | **65** | 3 | **65** | 1 / 1 / 1.00 |
| **Total Usable** | — | **424** | 27 | **71** | — |

*Quarantine partition holds 2 unverified/defective clips, excluded from all evaluation.*

---

## 3. Class Overlap and Partition Discrepancies

### 3.1 Set Theoretic Overview

- **Union ($\text{Train} \cup \text{Val} \cup \text{Test}$):** 71 unique sentence classes
- **Intersection ($\text{Train} \cap \text{Val} \cap \text{Test}$):** 59 unique sentence classes
- **$\text{Train} \cap \text{Val}$ Overlap:** 61 classes
- **$\text{Train} \cap \text{Test}$ Overlap:** 65 classes
- **$\text{Val} \cap \text{Test}$ Overlap:** 59 classes

```
+-------------------------------------------------------+
| Training (71 classes)                                  |
|                                                       |
|   +-----------------------+   +-------------------+   |
|   | Validation (61)       |   | Test (65)         |   |
|   |                       |   |                   |   |
|   |        [ Intersection: 59 classes ]           |   |
|   |                       |   |                   |   |
|   | Val-only in Train: 2  |   | Test-only in      |   |
|   | ('do not be stubborn' |   | Train: 6          |   |
|   |  'i do not mean it')  |   | (see list below)  |   |
|   +-----------------------+   +-------------------+   |
|                                                       |
|   Absent from both Val & Test: 4 classes              |
|   ('how are things', 'i am sitting in the class',     |
|    'i like you i love you', 'what have you planned')  |
+-------------------------------------------------------+
```

### 3.2 Unseen Evaluation Classes: None ($\mathbf{0}$)

$$\text{Validation classes absent from Training} = \emptyset \quad (\mathbf{0} \text{ classes})$$
$$\text{Test classes absent from Training} = \emptyset \quad (\mathbf{0} \text{ classes})$$

Every sentence category that Signer 6 signs in validation and Signer 7 signs in test has representative training data signed by Signers 1–5.

### 3.3 Training Classes Absent from Validation (10 classes)

These 10 classes exist in `train/` but have **0 samples** in `validation/`:
1. `are you hiding something` (Train: 1, Val: 0, Test: 1)
2. `how are things` (Train: 2, Val: 0, Test: 0)
3. `i am in dilemma what to do` (Train: 3, Val: 0, Test: 1)
4. `i am sitting in the class` (Train: 4, Val: 0, Test: 0)
5. `i like you i love you` (Train: 2, Val: 0, Test: 0)
6. `i was stopped by some one` (Train: 4, Val: 0, Test: 1)
7. `we are all with you` (Train: 5, Val: 0, Test: 1)
8. `what have you planned for your career` (Train: 1, Val: 0, Test: 0)
9. `which collegeschool are you from` (Train: 3, Val: 0, Test: 1)
10. `you do anything, i do not care` (Train: 3, Val: 0, Test: 1)

### 3.4 Training Classes Absent from Test (6 classes)

These 6 classes exist in `train/` but have **0 samples** in `test/`:
1. `do not be stubborn` (Train: 5, Val: 1, Test: 0)
2. `how are things` (Train: 2, Val: 0, Test: 0)
3. `i am sitting in the class` (Train: 4, Val: 0, Test: 0)
4. `i do not mean it` (Train: 4, Val: 1, Test: 0)
5. `i like you i love you` (Train: 2, Val: 0, Test: 0)
6. `what have you planned for your career` (Train: 1, Val: 0, Test: 0)

### 3.5 Training Classes Absent from BOTH Validation and Test (4 classes)

These 4 classes are signed only by native signers in the training set and were never recorded or passed QC for Signers 6 and 7:
1. `how are things` (Train: 2)
2. `i am sitting in the class` (Train: 4)
3. `i like you i love you` (Train: 2)
4. `what have you planned for your career` (Train: 1)

---

## 4. Training Class Distribution and Frequency Analysis

The training set contains 298 samples distributed across 71 classes:

| Samples per Class | Number of Classes | Cumulative Samples | Percentage of Classes |
|---|---|---|---|
| **5 samples** | 41 classes | 205 samples | 57.7% |
| **4 samples** | 13 classes | 52 samples | 18.3% |
| **3 samples** | 9 classes | 27 samples | 12.7% |
| **2 samples** | 6 classes | 12 samples | 8.5% |
| **1 sample** | 2 classes | 2 samples | 2.8% |
| **Total** | **71 classes** | **298 samples** | **100.0%** |

### Classes with Low Training Support ($\le 2$ samples)

| Class Name | Train Support | Val Support | Test Support | Total Usable |
|---|---|---|---|---|
| `are you hiding something` | **1** | 0 | 1 | 2 |
| `what have you planned for your career` | **1** | 0 | 0 | 1 |
| `He is going into the room` | **2** | 1 | 1 | 4 |
| `had your food` | **2** | 1 | 1 | 4 |
| `he is on the way` | **2** | 1 | 1 | 4 |
| `how are things` | **2** | 0 | 0 | 2 |
| `i am so sorry to hear that` | **2** | 1 | 1 | 4 |
| `i like you i love you` | **2** | 0 | 0 | 2 |

---

## 5. Inspection of LabelEncoder and Evaluation Pipeline

### 5.1 `LabelEncoder` Safeguards (`backend/app/ml/labels.py`)

- **Fitting Contract:** In `train_gru()` (`train.py`), the encoder is fitted strictly on `train_dataset.get_labels()`:
  ```python
  train_labels = train_dataset.get_labels()
  label_encoder = LabelEncoder().fit(train_labels)
  ```
- **Deterministic Ordering:** `LabelEncoder._set_classes()` applies `sorted(set(classes))`, guaranteeing deterministic class-to-ID assignments:
  ```python
  unique_classes = sorted(set(classes))
  self.classes_ = unique_classes
  self.label_to_id = {cls_name: idx for idx, cls_name in enumerate(unique_classes)}
  ```
- **Strict Error on Unknown Labels:** If a label is not present in `label_to_id`, `LabelEncoder.transform()` immediately raises `KeyError`:
  ```python
  if lbl not in self.label_to_id:
      raise KeyError(f"Label '{lbl}' was not present in the fitted training set vocabulary.")
  ```
  **Guarantee:** Unknown labels are **never** silently mapped to class 0, -1, or discarded.
- **Empirical Check:** Since $\text{Val} \subseteq \text{Train}$ and $\text{Test} \subseteq \text{Train}$, all 61 validation and 65 test labels resolve without `KeyError`.

### 5.2 Inference Gating (`backend/app/ml/inference.py`)

During model inference, incoming feature sequences do not possess ground-truth labels:
1. Feature sequence is checked for dimensions (`(T, 229)`), minimum length ($\ge 10$), and `isfinite`.
2. Softmax produces scores across the 71 classes.
3. Top prediction is mapped back via `label_encoder.inverse_transform([best_class_id])`.
4. If `confidence < confidence_threshold`, the result is flagged:
   - `status = "LOW_CONFIDENCE"`
   - `is_low_confidence = True`
   - Confidence threshold is exposed explicitly rather than claiming calibrated probability.

---

## 6. Evaluation Approach for the Closed-Set GRU Classifier

Because 10 training classes have 0 support in validation, evaluation metric interpretation requires care.

### 6.1 Metric Behavior Analysis

In `backend/app/ml/metrics.py`:
```python
for c in range(num_classes):  # num_classes = 71
    support = tp + fn
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
```

For the 10 classes with `support == 0` on validation:
- `rec = 0.0`
- `f1 = 0.0`
- These 10 zero scores are averaged into `macro_f1 = np.mean(f1_scores)`.

### 6.2 Metric Implications

1. **Global 71-Class Macro-F1 (Current Implementation):**
   - Evaluates across all 71 vocabulary classes.
   - Theoretical ceiling on validation: $61 / 71 = \mathbf{0.8592}$ ($\mathbf{85.92\%}$).
   - Theoretical ceiling on test: $65 / 71 = \mathbf{0.9155}$ ($\mathbf{91.55\%}$).
   - **Advantage:** Penalizes any false-positive hallucinations into non-existent classes.
   - **Effect on Early Stopping:** Because early stopping relies on relative improvement (`val_f1 > best_val_f1`), the ceiling does **not** harm early stopping monotonicity.
2. **Overall Accuracy / Micro-F1:**
   - $\text{Accuracy} = \frac{\sum \text{Correct}}{\text{Total Samples}} = \frac{\sum \text{Correct}}{61}$.
   - Not capped: reaches 1.0 (100%) if all 61 validation clips are correctly classified.
   - Directly measures sample-level performance.
3. **Present-Class Macro-F1 (Informational):**
   - Averaging F1 only over classes with `support > 0` (61 in val, 65 in test).
   - Recommended as an auxiliary reported metric in evaluation summaries so readers understand true per-class performance on evaluated categories.

---

## 7. Class Imbalance and Loss Weighting Analysis

### 7.1 Imbalance Level: Mild ($5:1$)

- Max samples per class: 5 (57.7% of classes)
- Min samples per class: 1 (2.8% of classes)
- Mean samples per class: 4.20
- Standard deviation: 1.04

In deep sequence recognition, an imbalance ratio of $5:1$ is considered mild (unlike rare-event detection with $1000:1$ ratios).

### 7.2 Risks of Inverse-Frequency Loss Weighting in Small Datasets ($N=298$)

If raw inverse-frequency weights $w_c = \frac{N}{N_c \cdot C}$ were applied:
- Class with 1 sample: $w = \frac{298}{1 \times 71} \approx 4.20$
- Class with 5 samples: $w = \frac{298}{5 \times 71} \approx 0.84$
- The 1-sample class would receive **$5.0\times$ higher gradient weight**.

**Critical Risk:**
The 2 classes with 1 training sample (`are you hiding something`, `what have you planned for your career`) have **0 validation samples**. Weighting them $5\times$ higher would force the optimizer to overfit to single noisy clips while potentially degrading performance on the 61 classes that actually determine validation macro-F1 and early stopping.

### 7.3 Recommendation

1. **Baseline Training (Phase B):** Use standard **unweighted `nn.CrossEntropyLoss()`**.
   - Preserves gradient stability on small batch sizes ($B=8$ or $16$).
   - Avoids overfitting to the 2 single-instance classes.
2. **If Per-Class Disparity Appears (Phase C / Tuning):**
   - Apply mild smoothed weighting: $w_c = \left(\frac{1}{N_c}\right)^{0.5}$ (square root inverse frequency).
   - Alternatively, use Label Smoothing ($\alpha = 0.05$ or $0.10$) to prevent over-confident predictions on rare classes.

---

## 8. Pre-Training Readiness Checklist

| Check | Requirement | Actual Status | Pass/Fail |
|---|---|---|---|
| **Vocabulary Coverage** | $\text{Val} \subseteq \text{Train}$ | $61 / 61$ classes present in train | ✅ PASS |
| **Test Coverage** | $\text{Test} \subseteq \text{Train}$ | $65 / 65$ classes present in train | ✅ PASS |
| **Unseen Label Safety** | Strict exception on unseen | `LabelEncoder.transform()` raises `KeyError` | ✅ PASS |
| **Zero-Fabrication** | Missing landmarks $= 0.0$ | Verified on real Candidate B tensors | ✅ PASS |
| **Signer Isolation** | Signer 7 isolated to test | Enforced in dataset loader and preprocessor | ✅ PASS |
| **Loss Formulation** | Raw logits to CrossEntropyLoss | No softmax in model forward pass | ✅ PASS |
| **Metric Monotonicity** | Val F1 drives early stopping | Monotonic relative ranking verified | ✅ PASS |

---

## 9. Final Verdict

### ✅ READY FOR CPU SMOKE TEST

**Justification:**
1. **Zero Open-Set Leakage:** The vocabulary is strictly closed. All validation and test samples map into the 71-class training vocabulary.
2. **No Silent Failures:** `LabelEncoder` guarantees strict error handling if an unknown string is ever encountered.
3. **Known and Understood Evaluation Bounds:** The 85.92% validation macro-F1 ceiling is fully documented and does not impair early stopping or model selection.
4. **Mild Imbalance:** The $5:1$ class frequency ratio is manageable with unweighted cross-entropy for baseline benchmarking.

### Recommended Next Command

Execute the CPU smoke test (2 epochs, batch size 8) to verify end-to-end forward pass, backward pass, and validation step on real dataset tensors:

```powershell
backend\.venv\Scripts\python.exe scripts/train_gru.py --epochs 2 --batch-size 8
```
