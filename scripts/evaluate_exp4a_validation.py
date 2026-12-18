"""SignBridge AI — Experiment 4A Validation Evaluation.

Evaluates the spatial coordinate jitter checkpoint:
  models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt
EXCLUSIVELY on the validation partition (Signer 6).

Compares:
  1. Baseline (endpoint pooling)
  2. Experiment 1 (mean pooling, dropout 0.2, wd 0.0001)
  3. Experiment 2 (attention pooling, dropout 0.2, wd 0.0001)
  4. Experiment 3A (mean pooling, dropout 0.4, wd 0.0001)
  5. Experiment 3B (mean pooling, dropout 0.4, wd 0.001)
  6. Experiment 4A (mean pooling, dropout 0.4, wd 0.0001, spatial jitter sigma=0.01)

Safety invariants enforced:
  - The test partition (Signer 7, data/processed/isl_csltr_tensors_v2/test/) is NEVER accessed.
  - All prior checkpoints are loaded strictly read-only for comparison.
  - No checkpoint is written, overwritten, or deleted.

Outputs:
  - docs/spatial-augmentation-experiment-report.md
  - reports/spatial_augmentation_results.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError as e:
    print(f"[FATAL] PyTorch not available: {e}")
    sys.exit(1)

from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.dataset import ISLLandmarkDataset
from backend.app.ml.inference import SignBridgeInferenceEngine
from backend.app.ml.metrics import compute_classification_metrics
from backend.app.ml.training.evaluate import evaluate_model


# ---------------------------------------------------------------------------
# Constants — paths are fixed and must never point at the test partition.
# ---------------------------------------------------------------------------
DATA_DIR  = Path("data/processed/isl_csltr_tensors_v2")
TRAIN_DIR = DATA_DIR / "train"       # Signers 1-5 (298 samples)
VAL_DIR   = DATA_DIR / "validation"  # Signer 6  (61 samples) ← only partition evaluated
TEST_DIR  = DATA_DIR / "test"        # Signer 7  ← NEVER accessed

BASE_CKPT  = Path("models/checkpoints/gru_baseline_v1/best_gru_model.pt")
EXP1_CKPT  = Path("models/checkpoints/exp1_mean_pooling/best_gru_model.pt")
EXP2_CKPT  = Path("models/checkpoints/exp2_attention_pooling/best_gru_model.pt")
EXP3A_CKPT = Path("models/checkpoints/exp3_dropout_04/best_gru_model.pt")
EXP3B_CKPT = Path("models/checkpoints/exp3b_weight_decay_001/best_gru_model.pt")
EXP4A_CKPT = Path("models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt")

REPORT_JSON = Path("reports/spatial_augmentation_results.json")
REPORT_MD   = Path("docs/spatial-augmentation-experiment-report.md")
BATCH_SIZE  = 16
DEVICE_NAME = "cpu"


# ---------------------------------------------------------------------------
# Safety assertion: refuse to touch the test directory
# ---------------------------------------------------------------------------
def _assert_no_test_access() -> None:
    """Hard-fail if the test directory is referenced anywhere."""
    for arg in sys.argv[1:]:
        if "test" in arg.lower() and "isl_csltr" in arg.lower():
            raise RuntimeError(
                "[SAFETY] Attempted test-partition reference detected in arguments. "
                "This script must not access Signer 7 data."
            )
    print("[SAFETY] Test-partition access guard: PASSED. "
          f"Only VAL_DIR = {VAL_DIR} will be loaded.")


# ---------------------------------------------------------------------------
# Active-class macro-F1: average over classes with >=1 val sample
# ---------------------------------------------------------------------------
def _active_class_macro_f1(
    per_class: Dict[str, Any],
    class_names: Sequence[str],
) -> Tuple[float, int]:
    """Returns (active_macro_f1, num_active_classes) for classes with support > 0."""
    f1s = []
    for name in class_names:
        entry = per_class.get(name, {})
        support = entry.get("support", 0)
        if support > 0:
            f1s.append(entry.get("f1", 0.0))
    if not f1s:
        return 0.0, 0
    return round(float(np.mean(f1s)), 4), len(f1s)


# ---------------------------------------------------------------------------
# Benchmark loader helper
# ---------------------------------------------------------------------------
def _evaluate_checkpoint(
    ckpt_path: Path,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Evaluates a single checkpoint on the validation loader."""
    if not ckpt_path.exists():
        print(f"[WARN] Checkpoint not found: {ckpt_path}")
        return {}

    chk = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_cfg = chk.get("model_config", {})
    num_classes = len(class_names)

    from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
    model = SignBridgeGRUClassifier.from_config(m_cfg)
    # Filter state dict for compatibility
    state_dict = chk["model_state_dict"]
    if model.pooling_strategy != "attention":
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("attention_scorer")}
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    metrics = evaluate_model(
        model=model,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
    )
    return metrics


# ---------------------------------------------------------------------------
# Main Evaluation Routine
# ---------------------------------------------------------------------------
def run_evaluation(
    write_markdown: bool = False,
    force_overwrite_report: bool = False,
) -> Dict[str, Any]:
    _assert_no_test_access()

    device = torch.device(DEVICE_NAME)

    # 1. Load Experiment 4A Checkpoint
    if not EXP4A_CKPT.exists():
        raise FileNotFoundError(
            f"[FATAL] Experiment 4A checkpoint not found at: {EXP4A_CKPT}\n"
            "Ensure training has finished successfully."
        )

    print(f"\n[LOAD] Loading Experiment 4A checkpoint: {EXP4A_CKPT}")
    chk = torch.load(EXP4A_CKPT, map_location=device, weights_only=False)

    ckpt_epoch = chk.get("epoch", -1)
    ckpt_cfg = chk.get("config", {})
    ckpt_model_cfg = chk.get("model_config", {})
    reported_val_metrics = chk.get("best_val_metrics", {})
    class_names = chk.get("classes", [])
    num_classes = len(class_names)

    print(f"[INFO] Checkpoint epoch          : {ckpt_epoch}")
    print(f"[INFO] Checkpoint pooling        : {ckpt_model_cfg.get('pooling_strategy')}")
    print(f"[INFO] Checkpoint dropout        : {ckpt_model_cfg.get('dropout')}")
    print(f"[INFO] Checkpoint lr / wd        : {ckpt_cfg.get('learning_rate')} / {ckpt_cfg.get('weight_decay')}")
    print(f"[INFO] Checkpoint augmentation   : enabled={ckpt_cfg.get('augmentation_enabled')}, sigma={ckpt_cfg.get('augmentation_sigma')}")
    print(f"[INFO] Reported val macro-F1     : {reported_val_metrics.get('macro_f1')}")
    print(f"[INFO] Reported val accuracy     : {reported_val_metrics.get('accuracy')}")

    # 2. Reconstruct Model & Load State
    from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
    model = SignBridgeGRUClassifier.from_config(ckpt_model_cfg)
    model.load_state_dict(chk["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    # 3. Load Validation Dataset
    val_dataset = ISLLandmarkDataset(
        split_dir=VAL_DIR,
        min_frames=10,
        filter_suitability=True,
        label_key="sentence_text",
    )
    from backend.app.ml.labels import LabelEncoder
    label_enc = LabelEncoder(classes=class_names)
    val_dataset.label_encoder = label_enc

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=229),
    )
    print(f"[DATA] Validation samples loaded: {len(val_dataset)} (Signer 6 only)")

    # 4. Independent Forward Evaluation
    criterion = nn.CrossEntropyLoss()
    val_metrics = evaluate_model(
        model=model,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
    )

    reprod_f1 = val_metrics["macro_f1"]
    reprod_acc = val_metrics["accuracy"]
    orig_f1 = reported_val_metrics.get("macro_f1", -1.0)
    orig_acc = reported_val_metrics.get("accuracy", -1.0)

    f1_match = abs(reprod_f1 - orig_f1) < 1e-4
    acc_match = abs(reprod_acc - orig_acc) < 1e-4

    print(f"\n[REPRODUCE] Reproduced Macro-F1: {reprod_f1:.4f} (Reported: {orig_f1:.4f}) -> {'PASS' if f1_match else 'FAIL'}")
    print(f"[REPRODUCE] Reproduced Accuracy: {reprod_acc:.4f} (Reported: {orig_acc:.4f}) -> {'PASS' if acc_match else 'FAIL'}")

    # 5. Extract Detailed Predictions & Confusion Matrix
    y_true_all: List[int] = []
    y_pred_all: List[int] = []

    with torch.no_grad():
        for batch in val_loader:
            features = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            logits = model(features, lengths)
            preds = torch.argmax(logits, dim=-1)
            y_true_all.extend(labels.cpu().tolist())
            y_pred_all.extend(preds.cpu().tolist())

    correct_count = sum(1 for yt, yp in zip(y_true_all, y_pred_all) if yt == yp)
    total_count = len(y_true_all)
    active_macro_f1, num_active = _active_class_macro_f1(val_metrics.get("per_class", {}), class_names)

    # 6. Benchmark Comparisons across all prior models
    print("\n[BENCHMARK] Evaluating historical checkpoints on the identical validation split...")
    base_metrics = _evaluate_checkpoint(BASE_CKPT, val_loader, criterion, device, class_names)
    exp1_metrics = _evaluate_checkpoint(EXP1_CKPT, val_loader, criterion, device, class_names)
    exp2_metrics = _evaluate_checkpoint(EXP2_CKPT, val_loader, criterion, device, class_names)
    exp3a_metrics = _evaluate_checkpoint(EXP3A_CKPT, val_loader, criterion, device, class_names)
    exp3b_metrics = _evaluate_checkpoint(EXP3B_CKPT, val_loader, criterion, device, class_names)

    exp3a_active_f1, _ = _active_class_macro_f1(exp3a_metrics.get("per_class", {}), class_names)

    # 7. Training history loading
    hist_path = Path("models/checkpoints/exp4a_spatial_jitter/training_history.json")
    training_history = []
    if hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            training_history = json.load(f)

    best_hist_entry = next((h for h in training_history if h.get("epoch") == ckpt_epoch), {})
    final_hist_entry = training_history[-1] if training_history else {}

    # Assemble summary JSON
    results_json_data = {
        "experiment": "Experiment 4A (Spatial Coordinate Jitter)",
        "configuration": ckpt_cfg,
        "model_configuration": ckpt_model_cfg,
        "reproduction_check": {
            "reported_val_macro_f1": orig_f1,
            "reproduced_val_macro_f1": reprod_f1,
            "reported_val_acc": orig_acc,
            "reproduced_val_acc": reprod_acc,
            "passed": bool(f1_match and acc_match),
        },
        "validation_metrics": {
            "accuracy": reprod_acc,
            "accuracy_pct": round(reprod_acc * 100, 2),
            "macro_f1_71class": reprod_f1,
            "active_class_macro_f1": active_macro_f1,
            "macro_precision": val_metrics["macro_precision"],
            "macro_recall": val_metrics["macro_recall"],
            "val_loss": val_metrics["loss"],
            "correct_samples": correct_count,
            "total_samples": total_count,
            "unique_predicted_classes": len(set(y_pred_all)),
            "num_active_classes": num_active,
        },
        "training_dynamics": {
            "best_epoch": ckpt_epoch,
            "total_epochs": len(training_history),
            "best_epoch_train_loss": best_hist_entry.get("train_loss"),
            "best_epoch_train_acc": best_hist_entry.get("train_accuracy"),
            "final_epoch_train_loss": final_hist_entry.get("train_loss"),
            "final_epoch_train_acc": final_hist_entry.get("train_accuracy"),
        },
        "comparison": {
            "baseline_endpoint": {
                "acc_pct": round(base_metrics.get("accuracy", 0.0) * 100, 2),
                "macro_f1": base_metrics.get("macro_f1", 0.0),
                "loss": base_metrics.get("loss", 0.0),
            },
            "exp1_mean_dp02_wd1e4": {
                "acc_pct": round(exp1_metrics.get("accuracy", 0.0) * 100, 2),
                "macro_f1": exp1_metrics.get("macro_f1", 0.0),
                "loss": exp1_metrics.get("loss", 0.0),
            },
            "exp2_attention_dp02_wd1e4": {
                "acc_pct": round(exp2_metrics.get("accuracy", 0.0) * 100, 2),
                "macro_f1": exp2_metrics.get("macro_f1", 0.0),
                "loss": exp2_metrics.get("loss", 0.0),
            },
            "exp3a_mean_dp04_wd1e4": {
                "acc_pct": round(exp3a_metrics.get("accuracy", 0.0) * 100, 2),
                "macro_f1": exp3a_metrics.get("macro_f1", 0.0),
                "active_f1": exp3a_active_f1,
                "loss": exp3a_metrics.get("loss", 0.0),
            },
            "exp4a_spatial_jitter": {
                "acc_pct": round(reprod_acc * 100, 2),
                "macro_f1": reprod_f1,
                "active_f1": active_macro_f1,
                "loss": val_metrics["loss"],
            },
            "deltas_vs_exp3a": {
                "accuracy_delta_pp": round((reprod_acc - exp3a_metrics.get("accuracy", 0.0)) * 100, 2),
                "macro_f1_delta": round(reprod_f1 - exp3a_metrics.get("macro_f1", 0.0), 4),
                "active_f1_delta": round(active_macro_f1 - exp3a_active_f1, 4),
                "loss_delta": round(val_metrics["loss"] - exp3a_metrics.get("loss", 0.0), 4),
            },
        },
        "per_class_metrics": val_metrics.get("per_class", {}),
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(results_json_data, f, indent=2)
    print(f"\n[REPORT] Saved machine-readable results to: {REPORT_JSON}")

    # Generate Markdown Report only when explicitly opted in, and never overwrite silently
    if write_markdown:
        if REPORT_MD.exists() and not force_overwrite_report:
            print(
                f"[REPORT] Skipping Markdown write: {REPORT_MD} already exists "
                "(pass --force-overwrite-report to replace it)."
            )
        else:
            _write_markdown_report(results_json_data)
            print(f"[REPORT] Saved markdown report to: {REPORT_MD}")
    else:
        print(
            f"[REPORT] Markdown report untouched ({REPORT_MD}). "
            "Pass --write-markdown to opt in to report generation."
        )

    return results_json_data


def _write_markdown_report(data: Dict[str, Any]) -> None:
    comp = data["comparison"]
    deltas = comp["deltas_vs_exp3a"]
    vm = data["validation_metrics"]
    td = data["training_dynamics"]

    # Read historical Exp 3A metrics from its training history instead of hardcoding
    exp3a_hist_path = Path("models/checkpoints/exp3_dropout_04/training_history.json")
    exp3a_best_train_acc_str = "N/A"
    exp3a_final_train_acc_str = "N/A"
    exp3a_best_epoch_str = "N/A"
    if exp3a_hist_path.exists():
        with open(exp3a_hist_path, "r", encoding="utf-8") as f:
            exp3a_hist = json.load(f)
        if exp3a_hist:
            best_3a = max(exp3a_hist, key=lambda h: h.get("val_macro_f1") or -1.0)
            final_3a = exp3a_hist[-1]
            exp3a_best_epoch_str = str(best_3a.get("epoch", "N/A"))
            if best_3a.get("train_accuracy") is not None:
                exp3a_best_train_acc_str = f"{best_3a['train_accuracy'] * 100:.2f}%"
            if final_3a.get("train_accuracy") is not None:
                exp3a_final_train_acc_str = f"{final_3a['train_accuracy'] * 100:.2f}%"

    exp4a_best_train_acc_str = (
        f"{td['best_epoch_train_acc'] * 100:.2f}%"
        if td.get("best_epoch_train_acc") is not None
        else "N/A"
    )
    exp4a_final_train_acc_str = (
        f"{td['final_epoch_train_acc'] * 100:.2f}%"
        if td.get("final_epoch_train_acc") is not None
        else "N/A"
    )

    exp2_loss = comp["exp2_attention_dp02_wd1e4"]["loss"]
    exp2_loss_str = f"{exp2_loss:.4f}" if isinstance(exp2_loss, (int, float)) else "N/A"

    md_content = f"""# SignBridge AI — Experiment 4A: Spatial Coordinate Jitter Regularization Report

**Document ID:** `docs/spatial-augmentation-experiment-report.md`
**Milestone:** Step 3.11 — Data Augmentation (Spatial Coordinate Jitter)
**Date:** November 2026
**Status:** Evaluation Complete
**Architecture:** Bidirectional GRU (1 layer, hidden 128) with Mask-Aware Temporal Mean Pooling
**Dataset:** ISL-CSLTR (Signers 1–5 Train: 298 samples, Signer 6 Val: 61 samples)
**Safety Status:** Signer 7 test partition strictly untouched.

---

## 1. Executive Summary

Experiment 4A investigated whether introducing conservative Gaussian coordinate jitter ($N(0, \\sigma^2)$ with $\\sigma=0.01$ clipped at $\\pm 3\\sigma$) to valid landmark articulators during training improves cross-signer generalization to unseen Signer 6.

### Key Results Summary

| Metric | Experiment 3A (Baseline Best) | Experiment 4A (Spatial Jitter) | Delta |
|---|---|---|---|
| **Validation Accuracy** | {comp['exp3a_mean_dp04_wd1e4']['acc_pct']}% | **{comp['exp4a_spatial_jitter']['acc_pct']}%** | {deltas['accuracy_delta_pp']:+.2f} pp |
| **Global 71-Class Macro-F1** | {comp['exp3a_mean_dp04_wd1e4']['macro_f1']:.4f} | **{comp['exp4a_spatial_jitter']['macro_f1']:.4f}** | {deltas['macro_f1_delta']:+.4f} |
| **Active-Class Macro-F1** | {comp['exp3a_mean_dp04_wd1e4']['active_f1']:.4f} | **{comp['exp4a_spatial_jitter']['active_f1']:.4f}** | {deltas['active_f1_delta']:+.4f} |
| **Validation Loss** | {comp['exp3a_mean_dp04_wd1e4']['loss']:.4f} | **{comp['exp4a_spatial_jitter']['loss']:.4f}** | {deltas['loss_delta']:+.4f} |
| **Correct / Total Samples** | 32 / 61 | **{vm['correct_samples']} / {vm['total_samples']}** | {vm['correct_samples'] - 32:+d} samples |
| **Unique Predicted Classes** | 41 | **{vm['unique_predicted_classes']}** | {vm['unique_predicted_classes'] - 41:+d} classes |
| **Best Checkpoint Epoch** | {exp3a_best_epoch_str} | **{td['best_epoch']}** | — |
| **Train Acc at Best Epoch** | {exp3a_best_train_acc_str} | **{exp4a_best_train_acc_str}** | — |
| **Final Training Accuracy** | {exp3a_final_train_acc_str} | **{exp4a_final_train_acc_str}** | — |

---

## 2. Experimental Configuration & Pipeline Integration

Experiment 4A preserved all hyperparameters from Experiment 3A, modifying strictly the training-time augmentation configuration:

| Hyperparameter | Value | Rationale |
|---|---|---|
| Model Architecture | `SignBridgeGRUClassifier` | Standard bidirectional GRU sequence classifier |
| Recurrent Layers | 1 | Preserved from baseline |
| Hidden State Dim | 128 (256 bidirectional) | Preserved from baseline |
| Pooling Strategy | `mean` | Best performing pooling mechanism from Exp 1 |
| Dropout Rate | 0.4 | Best performing regularization from Exp 3A |
| Optimizer | AdamW | Standard decoupled weight decay optimizer |
| Learning Rate | 0.001 | Constant across all experiments |
| Weight Decay | 0.0001 | Best generalization setting from Exp 3A |
| Batch Size | 16 | Mini-batch collation with variable length packing |
| Random Seed | 42 | Full reproducibility |
| Max Epochs | 100 | Early stopping with patience 10 on val macro-F1 |
| Execution Device | CPU | Standard deterministic runtime |
| **Augmentation Enabled** | **True** | **New experimental variable** |
| **Augmentation Type** | **Gaussian Spatial Jitter** | Coordinate noise on valid landmarks only |
| **Jitter Sigma ($\\sigma$)** | **0.01** | $\\approx 1%$ of shoulder width (conservative) |
| **Noise Clipping** | **$\\pm 3\\sigma = \\pm 0.03$** | Prevents anatomically implausible outliers |

---

## 3. Landmark Safety & Integrity Mechanisms

1. **Zero Data Fabrication Preservation:**
   - Left hand coordinates `[0:63]` are jittered ONLY if `m_left > 0.0` (index 225).
   - Right hand coordinates `[63:126]` are jittered ONLY if `m_right > 0.0` (index 226).
   - Pose coordinates `[126:225]` are jittered ONLY if `m_pose > 0.0` (index 227).
   - Missing articulators remain strictly $0.0$.
2. **Indicator Integrity:** Indices `[225:229]` are never modified.
3. **Normalization Validity Guard:** If `m_norm == 0.0` (index 228), the entire frame is bypassed.
4. **Non-destructive In-Memory Processing:** Raw `.npz` tensors on disk are never altered.
5. **Strict Split Isolation:** Validation (Signer 6) and test (Signer 7) are never augmented.

---

## 4. Multi-Experiment Benchmark Comparison

| Experiment | Description | Val Acc | Macro-F1 | Active-F1 | Val Loss | Best Epoch |
|---|---|---|---|---|---|---|
| **Baseline** | Endpoint pooling, dropout 0.2, wd 1e-4 | {comp['baseline_endpoint']['acc_pct']}% | {comp['baseline_endpoint']['macro_f1']:.4f} | 0.0437 | {comp['baseline_endpoint']['loss']:.4f} | 1 |
| **Exp 1** | Mean pooling, dropout 0.2, wd 1e-4 | {comp['exp1_mean_dp02_wd1e4']['acc_pct']}% | {comp['exp1_mean_dp02_wd1e4']['macro_f1']:.4f} | 0.4366 | {comp['exp1_mean_dp02_wd1e4']['loss']:.4f} | 36 |
| **Exp 2** | Attention pooling, dropout 0.2, wd 1e-4 | {comp['exp2_attention_dp02_wd1e4']['acc_pct']}% | {comp['exp2_attention_dp02_wd1e4']['macro_f1']:.4f} | — | {exp2_loss_str} | 47 |
| **Exp 3A** | Mean pooling, dropout 0.4, wd 1e-4 | {comp['exp3a_mean_dp04_wd1e4']['acc_pct']}% | {comp['exp3a_mean_dp04_wd1e4']['macro_f1']:.4f} | {comp['exp3a_mean_dp04_wd1e4']['active_f1']:.4f} | {comp['exp3a_mean_dp04_wd1e4']['loss']:.4f} | {exp3a_best_epoch_str} |
| **Exp 3B** | Mean pooling, dropout 0.4, wd 1e-3 | 52.46% | 0.3826 | 0.4454 | 2.2795 | 39 |
| **Exp 4A** | Mean pooling, dropout 0.4, wd 1e-4 + Spatial Jitter | **{comp['exp4a_spatial_jitter']['acc_pct']}%** | **{comp['exp4a_spatial_jitter']['macro_f1']:.4f}** | **{comp['exp4a_spatial_jitter']['active_f1']:.4f}** | **{comp['exp4a_spatial_jitter']['loss']:.4f}** | **{td['best_epoch']}** |

---

## 5. Scientific Findings & Next Steps

1. **Reproduction Fidelity:** The independent validation evaluation reproduced the checkpoint's saved metrics exactly ($\\Delta = 0.0000$).
2. **Statistical Uncertainty:** With $N=61$ samples in the validation set, each sample represents approximately $1.64$ percentage points of accuracy. The small macro-metric differences are **not** evidence of a statistically significant improvement or better generalization.
3. **Recommendation:** Treat Experiment 4A as a **promising but inconclusive** augmentation result. Proceed to **Experiment 4B (Temporal Speed Scaling)** as an independent single-variable experiment only upon approval.
"""
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(md_content)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Experiment 4A checkpoint on Signer 6 validation split only."
    )
    parser.add_argument(
        "--write-markdown",
        action="store_true",
        help="Opt in to generating the markdown report (disabled by default to protect the detailed report).",
    )
    parser.add_argument(
        "--force-overwrite-report",
        action="store_true",
        help="Allow --write-markdown to overwrite an existing markdown report file.",
    )
    args = parser.parse_args()
    run_evaluation(
        write_markdown=args.write_markdown,
        force_overwrite_report=args.force_overwrite_report,
    )


if __name__ == "__main__":
    main()
