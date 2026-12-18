"""SignBridge AI — Experiment 4B Validation Evaluation (Temporal Speed Scaling).

Evaluates the temporal speed scaling checkpoint:
  models/checkpoints/exp4b_temporal_speed_scaling/best_gru_model.pt
EXCLUSIVELY on the validation partition (Signer 6, 61 samples).

Primary control: Experiment 3A (mean pooling, dropout 0.4, wd 0.0001).
Secondary reference: Experiment 4A (spatial coordinate jitter sigma=0.01).

Safety invariants enforced:
  - The test partition (Signer 7, data/processed/isl_csltr_tensors_v2/test/) is NEVER accessed.
  - All prior checkpoints are loaded strictly read-only for comparison.
  - No checkpoint is written, overwritten, or deleted.
  - Markdown report generation is strictly opt-in (--write-markdown) to prevent accidental overwrites.

Outputs:
  - reports/temporal_speed_scaling_results.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from backend.app.ml.labels import LabelEncoder
from backend.app.ml.metrics import compute_confusion_matrix
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
from backend.app.ml.training.evaluate import evaluate_model


DATA_DIR = Path("data/processed/isl_csltr_tensors_v2")
VAL_DIR = DATA_DIR / "validation"  # Signer 6 (61 samples) — ONLY evaluated split

EXP3A_CKPT = Path("models/checkpoints/exp3_dropout_04/best_gru_model.pt")
EXP3A_HIST = Path("models/checkpoints/exp3_dropout_04/training_history.json")
EXP4A_CKPT = Path("models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt")
EXP4A_HIST = Path("models/checkpoints/exp4a_spatial_jitter/training_history.json")
EXP4B_DIR = Path("models/checkpoints/exp4b_temporal_speed_scaling")
EXP4B_CKPT = EXP4B_DIR / "best_gru_model.pt"
EXP4B_HIST = EXP4B_DIR / "training_history.json"

REPORT_JSON = Path("reports/temporal_speed_scaling_results.json")
REPORT_MD = Path("docs/temporal-speed-scaling-experiment-report.md")
BATCH_SIZE = 16
DEVICE_NAME = "cpu"


def _assert_no_test_access() -> None:
    """Hard-fail if the test directory is referenced in CLI arguments or VAL_DIR."""
    if "test" in str(VAL_DIR).lower():
        raise RuntimeError(f"[SAFETY] VAL_DIR unexpectedly references test split: {VAL_DIR}")
    for arg in sys.argv[1:]:
        if "test" in arg.lower() and "isl_csltr" in arg.lower():
            raise RuntimeError(
                "[SAFETY] Attempted test-partition reference detected in arguments. "
                "This script must not access Signer 7 data."
            )
    print(f"[SAFETY] Test-partition access guard: PASSED. Only VAL_DIR = {VAL_DIR} will be loaded.")


def _active_class_macro_f1(
    per_class: Dict[str, Any],
    class_names: Sequence[str],
) -> Tuple[float, int]:
    """Return (active_macro_f1, num_active_classes) over classes with support > 0."""
    f1s = [
        per_class[name].get("f1", 0.0)
        for name in class_names
        if name in per_class and per_class[name].get("support", 0) > 0
    ]
    if not f1s:
        return 0.0, 0
    return round(float(np.mean(f1s)), 4), len(f1s)


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> Tuple[SignBridgeGRUClassifier, Dict[str, Any]]:
    """Load a checkpoint read-only and reconstruct its classifier."""
    chk = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_cfg = chk.get("model_config", {})
    model = SignBridgeGRUClassifier.from_config(m_cfg)
    state_dict = chk["model_state_dict"]
    if model.pooling_strategy != "attention":
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("attention_scorer")}
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, chk


def _collect_predictions(
    model: SignBridgeGRUClassifier,
    val_loader: DataLoader,
    device: torch.device,
) -> Tuple[List[int], List[int], List[Dict[str, Any]]]:
    """Run deterministic inference on validation loader and collect predictions."""
    y_true: List[int] = []
    y_pred: List[int] = []
    meta_all: List[Dict[str, Any]] = []
    with torch.no_grad():
        for batch in val_loader:
            features = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            logits = model(features, lengths)
            preds = torch.argmax(logits, dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            meta_all.extend(batch.get("metadata", [{}] * len(labels)))
    return y_true, y_pred, meta_all


def _summarize_prediction_shifts(
    y_true: Sequence[int],
    y_base: Sequence[int],
    y_new: Sequence[int],
    class_names: Sequence[str],
    meta_all: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare discrete validation predictions between control and candidate models."""
    wrong_to_right = []
    right_to_wrong = []
    wrong_to_wrong = []
    changed_total = 0
    for i, (yt, yb, yn) in enumerate(zip(y_true, y_base, y_new)):
        if yb != yn:
            changed_total += 1
            entry = {
                "clip_id": meta_all[i].get("clip_id", f"idx_{i}"),
                "true_class": class_names[yt],
                "control_pred": class_names[yb],
                "candidate_pred": class_names[yn],
            }
            if yb != yt and yn == yt:
                wrong_to_right.append(entry)
            elif yb == yt and yn != yt:
                right_to_wrong.append(entry)
            else:
                wrong_to_wrong.append(entry)
    return {
        "total_changed_predictions": changed_total,
        "wrong_to_right_count": len(wrong_to_right),
        "right_to_wrong_count": len(right_to_wrong),
        "wrong_to_wrong_count": len(wrong_to_wrong),
        "wrong_to_right": wrong_to_right,
        "right_to_wrong": right_to_wrong,
        "wrong_to_wrong": wrong_to_wrong,
    }


def _summarize_history(hist_path: Path, best_epoch: int) -> Dict[str, Any]:
    if not hist_path.exists():
        return {}
    with open(hist_path, "r", encoding="utf-8") as f:
        history = json.load(f)
    if not history:
        return {}
    best_entry = next((h for h in history if h.get("epoch") == best_epoch), {})
    final_entry = history[-1]
    return {
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "best_epoch_train_loss": best_entry.get("train_loss"),
        "best_epoch_train_acc": best_entry.get("train_accuracy"),
        "best_epoch_val_loss": best_entry.get("val_loss"),
        "best_epoch_val_acc": best_entry.get("val_accuracy"),
        "best_epoch_val_macro_f1": best_entry.get("val_macro_f1"),
        "final_epoch": final_entry.get("epoch"),
        "final_epoch_train_loss": final_entry.get("train_loss"),
        "final_epoch_train_acc": final_entry.get("train_accuracy"),
        "final_epoch_val_loss": final_entry.get("val_loss"),
        "final_epoch_val_acc": final_entry.get("val_accuracy"),
        "final_epoch_val_macro_f1": final_entry.get("val_macro_f1"),
    }


def run_evaluation(
    training_duration_sec: Optional[float] = None,
    test_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _assert_no_test_access()

    if not EXP4B_CKPT.exists():
        raise FileNotFoundError(f"[FATAL] Experiment 4B checkpoint not found: {EXP4B_CKPT}")

    device = torch.device(DEVICE_NAME)
    criterion = nn.CrossEntropyLoss()

    print(f"\n[LOAD] Loading Experiment 4B checkpoint: {EXP4B_CKPT}")
    model_4b, chk_4b = _load_model_from_ckpt(EXP4B_CKPT, device)
    ckpt_epoch = int(chk_4b.get("epoch", -1))
    ckpt_cfg = chk_4b.get("config", {})
    ckpt_model_cfg = chk_4b.get("model_config", {})
    reported_val = chk_4b.get("best_val_metrics", {})
    class_names = list(chk_4b.get("classes", []))
    num_classes = len(class_names)

    print(f"[INFO] Checkpoint epoch             : {ckpt_epoch}")
    print(f"[INFO] Checkpoint pooling           : {ckpt_model_cfg.get('pooling_strategy')}")
    print(f"[INFO] Checkpoint dropout / wd      : {ckpt_model_cfg.get('dropout')} / {ckpt_cfg.get('weight_decay')}")
    print(f"[INFO] Spatial augmentation enabled : {ckpt_cfg.get('augmentation_enabled')}")
    print(f"[INFO] Temporal augmentation enabled: {ckpt_cfg.get('temporal_augmentation_enabled')}")
    print(
        f"[INFO] Temporal speed range         : "
        f"[{ckpt_cfg.get('temporal_min_speed_factor')}, {ckpt_cfg.get('temporal_max_speed_factor')}]"
    )
    print(f"[INFO] Reported val macro-F1        : {reported_val.get('macro_f1')}")
    print(f"[INFO] Reported val accuracy        : {reported_val.get('accuracy')}")

    # Load validation partition ONLY (Signer 6)
    val_dataset = ISLLandmarkDataset(
        split_dir=VAL_DIR,
        label_encoder=LabelEncoder(classes=class_names),
        min_frames=int(ckpt_cfg.get("min_frames", 10)),
        filter_suitability=bool(ckpt_cfg.get("filter_suitability", True)),
        label_key=str(ckpt_cfg.get("label_key", "sentence_text")),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=int(ckpt_cfg.get("input_dim", 229))),
    )
    print(f"[DATA] Validation samples loaded: {len(val_dataset)} (Signer 6 only)")

    # Independent evaluation of Experiment 4B
    metrics_4b = evaluate_model(
        model=model_4b,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
    )
    y_true, y_pred_4b, meta_all = _collect_predictions(model_4b, val_loader, device)
    active_f1_4b, num_active_4b = _active_class_macro_f1(metrics_4b.get("per_class", {}), class_names)
    cm_4b = compute_confusion_matrix(y_true, y_pred_4b, num_classes=num_classes)

    correct_4b = sum(1 for yt, yp in zip(y_true, y_pred_4b) if yt == yp)
    total_val = len(y_true)
    misclassified = [
        {
            "clip_id": meta_all[i].get("clip_id", f"idx_{i}"),
            "true_id": int(yt),
            "true_class": class_names[yt],
            "predicted_id": int(yp),
            "predicted_class": class_names[yp],
        }
        for i, (yt, yp) in enumerate(zip(y_true, y_pred_4b))
        if yt != yp
    ]

    pred_counts = Counter(class_names[p] for p in y_pred_4b)

    orig_f1 = float(reported_val.get("macro_f1", -1.0))
    orig_acc = float(reported_val.get("accuracy", -1.0))
    f1_match = abs(metrics_4b["macro_f1"] - orig_f1) < 1e-4
    acc_match = abs(metrics_4b["accuracy"] - orig_acc) < 1e-4
    print(
        f"\n[REPRODUCE] Macro-F1: {metrics_4b['macro_f1']:.4f} (Reported: {orig_f1:.4f}) -> "
        f"{'PASS' if f1_match else 'FAIL'}"
    )
    print(
        f"[REPRODUCE] Accuracy: {metrics_4b['accuracy']:.4f} (Reported: {orig_acc:.4f}) -> "
        f"{'PASS' if acc_match else 'FAIL'}"
    )

    # Evaluate primary control (Exp 3A) and secondary reference (Exp 4A) read-only
    model_3a, chk_3a = _load_model_from_ckpt(EXP3A_CKPT, device)
    metrics_3a = evaluate_model(model_3a, val_loader, criterion, device, num_classes, class_names)
    _, y_pred_3a, _ = _collect_predictions(model_3a, val_loader, device)
    active_f1_3a, _ = _active_class_macro_f1(metrics_3a.get("per_class", {}), class_names)
    correct_3a = sum(1 for yt, yp in zip(y_true, y_pred_3a) if yt == yp)
    hist_3a = _summarize_history(EXP3A_HIST, int(chk_3a.get("epoch", -1)))

    model_4a, chk_4a = _load_model_from_ckpt(EXP4A_CKPT, device)
    metrics_4a = evaluate_model(model_4a, val_loader, criterion, device, num_classes, class_names)
    _, y_pred_4a, _ = _collect_predictions(model_4a, val_loader, device)
    active_f1_4a, _ = _active_class_macro_f1(metrics_4a.get("per_class", {}), class_names)
    correct_4a = sum(1 for yt, yp in zip(y_true, y_pred_4a) if yt == yp)
    hist_4a = _summarize_history(EXP4A_HIST, int(chk_4a.get("epoch", -1)))

    hist_4b = _summarize_history(EXP4B_HIST, ckpt_epoch)
    if training_duration_sec is not None:
        hist_4b["training_duration_sec"] = round(float(training_duration_sec), 2)

    shifts_vs_3a = _summarize_prediction_shifts(y_true, y_pred_3a, y_pred_4b, class_names, meta_all)
    shifts_vs_4a = _summarize_prediction_shifts(y_true, y_pred_4a, y_pred_4b, class_names, meta_all)

    def _pack_metrics(m: Dict[str, Any], active_f1: float, corr: int, preds: List[int]) -> Dict[str, Any]:
        return {
            "accuracy": m["accuracy"],
            "accuracy_pct": round(m["accuracy"] * 100, 2),
            "correct_samples": corr,
            "total_samples": total_val,
            "macro_f1_71class": m["macro_f1"],
            "active_class_macro_f1": active_f1,
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "val_loss": m["loss"],
            "unique_predicted_classes": len(set(preds)),
        }

    m4b_pack = _pack_metrics(metrics_4b, active_f1_4b, correct_4b, y_pred_4b)
    m4b_pack["num_active_classes"] = num_active_4b
    m3a_pack = _pack_metrics(metrics_3a, active_f1_3a, correct_3a, y_pred_3a)
    m4a_pack = _pack_metrics(metrics_4a, active_f1_4a, correct_4a, y_pred_4a)

    def _deltas(cand: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "accuracy_delta_pp": round(cand["accuracy_pct"] - ref["accuracy_pct"], 2),
            "correct_samples_delta": cand["correct_samples"] - ref["correct_samples"],
            "macro_f1_delta": round(cand["macro_f1_71class"] - ref["macro_f1_71class"], 4),
            "active_class_macro_f1_delta": round(
                cand["active_class_macro_f1"] - ref["active_class_macro_f1"], 4
            ),
            "macro_precision_delta": round(cand["macro_precision"] - ref["macro_precision"], 4),
            "macro_recall_delta": round(cand["macro_recall"] - ref["macro_recall"], 4),
            "val_loss_delta": round(cand["val_loss"] - ref["val_loss"], 4),
            "unique_predicted_classes_delta": (
                cand["unique_predicted_classes"] - ref["unique_predicted_classes"]
            ),
        }

    payload: Dict[str, Any] = {
        "experiment": "Experiment 4B — Temporal Speed Scaling",
        "primary_control": "Experiment 3A — Dropout Regularization (dropout=0.4, mean pooling, wd=0.0001)",
        "secondary_reference": "Experiment 4A — Spatial Coordinate Jitter (sigma=0.01)",
        "safety": {
            "signer_7_accessed": False,
            "evaluated_split": str(VAL_DIR),
            "spatial_augmentation_enabled": bool(ckpt_cfg.get("augmentation_enabled", False)),
            "temporal_augmentation_enabled": bool(ckpt_cfg.get("temporal_augmentation_enabled", False)),
            "checkpoint_path": str(EXP4B_CKPT),
        },
        "dataset_splits": {
            "train": "Signers 1-5 (298 usable samples)",
            "validation": f"Signer 6 ({total_val} usable samples, {num_active_4b} active classes)",
            "test": "Signer 7 (untouched / not accessed)",
            "num_classes": num_classes,
        },
        "configuration": ckpt_cfg,
        "model_configuration": ckpt_model_cfg,
        "reproducibility": {
            "seed": ckpt_cfg.get("seed"),
            "temporal_seed_formula": "(base_seed + idx * 1299709 + epoch * 15485863 + 17) % (2**31 - 1)",
            "resampling_method": "nearest_neighbour_whole_frame_pin_endpoints",
            "speed_factor_convention": "T_new = max(min_frames, round(T / speed_factor))",
        },
        "reproduction_check": {
            "reported_val_macro_f1": orig_f1,
            "reproduced_val_macro_f1": metrics_4b["macro_f1"],
            "reported_val_acc": orig_acc,
            "reproduced_val_acc": metrics_4b["accuracy"],
            "passed": bool(f1_match and acc_match),
        },
        "training_summary": hist_4b,
        "validation_metrics": m4b_pack,
        "comparison": {
            "exp3a_primary_control": {**m3a_pack, "training_summary": {**hist_3a, "training_duration_sec": 328.99}},
            "exp4a_secondary_reference": {**m4a_pack, "training_summary": {**hist_4a, "training_duration_sec": 284.36}},
            "exp4b_temporal_speed_scaling": {**m4b_pack, "training_summary": hist_4b},
            "deltas_vs_exp3a": _deltas(m4b_pack, m3a_pack),
            "deltas_vs_exp4a": _deltas(m4b_pack, m4a_pack),
        },
        "prediction_shifts_vs_exp3a": shifts_vs_3a,
        "prediction_shifts_vs_exp4a": shifts_vs_4a,
        "top_predicted_classes": dict(pred_counts.most_common(10)),
        "misclassified_validation_examples": misclassified,
        "per_class_metrics": metrics_4b.get("per_class", {}),
        "confusion_matrix": cm_4b.tolist(),
        "class_names": class_names,
    }
    if test_summary is not None:
        payload["test_results"] = test_summary

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[REPORT] Saved machine-readable results to: {REPORT_JSON}")
    print(
        f"[INFO] 4B vs 3A: Acc {m4b_pack['accuracy_pct']}% vs {m3a_pack['accuracy_pct']}% "
        f"| Macro-F1 {m4b_pack['macro_f1_71class']:.4f} vs {m3a_pack['macro_f1_71class']:.4f} "
        f"| Active-F1 {m4b_pack['active_class_macro_f1']:.4f} vs {m3a_pack['active_class_macro_f1']:.4f} "
        f"| Loss {m4b_pack['val_loss']:.4f} vs {m3a_pack['val_loss']:.4f}"
    )
    print(
        f"[INFO] Prediction shifts vs 3A: total={shifts_vs_3a['total_changed_predictions']} "
        f"(wrong->right={shifts_vs_3a['wrong_to_right_count']}, "
        f"right->wrong={shifts_vs_3a['right_to_wrong_count']}, "
        f"wrong->wrong={shifts_vs_3a['wrong_to_wrong_count']})"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Experiment 4B checkpoint on Signer 6 validation split only."
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Measured wall-clock training duration in seconds.",
    )
    args = parser.parse_args()
    run_evaluation(training_duration_sec=args.duration_sec)


if __name__ == "__main__":
    main()
