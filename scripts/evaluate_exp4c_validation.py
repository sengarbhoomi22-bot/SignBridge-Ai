"""SignBridge AI — Experiment 4C validation evaluation.

Evaluates models/checkpoints/exp4c_combined_augmentation/best_gru_model.pt
on the Signer 6 validation split only.

Comparisons reload the Experiment 3A, 4A, and 4B best checkpoints read-only.
Signer 7 is never opened. This script does not write checkpoints.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
VAL_DIR = DATA_DIR / "validation"

EXP3A_CKPT = Path("models/checkpoints/exp3_dropout_04/best_gru_model.pt")
EXP3A_HIST = Path("models/checkpoints/exp3_dropout_04/training_history.json")
EXP4A_CKPT = Path("models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt")
EXP4A_HIST = Path("models/checkpoints/exp4a_spatial_jitter/training_history.json")
EXP4B_CKPT = Path("models/checkpoints/exp4b_temporal_speed_scaling/best_gru_model.pt")
EXP4B_HIST = Path("models/checkpoints/exp4b_temporal_speed_scaling/training_history.json")
EXP4C_DIR = Path("models/checkpoints/exp4c_combined_augmentation")
EXP4C_CKPT = EXP4C_DIR / "best_gru_model.pt"
EXP4C_HIST = EXP4C_DIR / "training_history.json"

REPORT_JSON = Path("reports/combined_augmentation_results.json")
BATCH_SIZE = 16
DEVICE_NAME = "cpu"

# Wall-clock durations recorded by the earlier experiment reports.
PRIOR_DURATIONS = {
    "exp3a": 328.99,
    "exp4a": 284.36,
    "exp4b": 366.54,
}


def _assert_no_test_access() -> None:
    if "test" in str(VAL_DIR).lower().split("validation")[-1]:
        raise RuntimeError(f"[SAFETY] VAL_DIR unexpectedly references test split: {VAL_DIR}")
    if VAL_DIR.name.lower() != "validation":
        raise RuntimeError(f"[SAFETY] Refusing to evaluate split: {VAL_DIR}")
    for arg in sys.argv[1:]:
        lowered = arg.lower()
        if "signer" in lowered and "7" in lowered:
            raise RuntimeError("[SAFETY] Signer 7 reference detected in arguments.")
        if lowered.endswith("test") or "/test" in lowered or "\\test" in lowered:
            raise RuntimeError("[SAFETY] Test-partition reference detected in arguments.")
    print(f"[SAFETY] Evaluating only {VAL_DIR}. Signer 7 is not opened.")


def _active_class_macro_f1(per_class: Dict[str, Any], class_names: Sequence[str]) -> Tuple[float, int]:
    f1s = [
        per_class[name].get("f1", 0.0)
        for name in class_names
        if name in per_class and per_class[name].get("support", 0) > 0
    ]
    if not f1s:
        return 0.0, 0
    return round(float(np.mean(f1s)), 4), len(f1s)


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> Tuple[SignBridgeGRUClassifier, Dict[str, Any]]:
    chk = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = SignBridgeGRUClassifier.from_config(chk.get("model_config", {}))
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
    y_true: List[int] = []
    y_pred: List[int] = []
    meta_all: List[Dict[str, Any]] = []
    with torch.no_grad():
        for batch in val_loader:
            logits = model(batch["features"].to(device), batch["lengths"].to(device))
            preds = torch.argmax(logits, dim=-1)
            labels = batch["labels"]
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
    wrong_to_right = []
    right_to_wrong = []
    wrong_to_wrong = []
    changed_total = 0
    for i, (yt, yb, yn) in enumerate(zip(y_true, y_base, y_new)):
        if yb == yn:
            continue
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
    with open(hist_path, "r", encoding="utf-8") as handle:
        history = json.load(handle)
    if not history:
        return {}
    best_entry = next((row for row in history if row.get("epoch") == best_epoch), {})
    final_entry = history[-1]
    selected = max(history, key=lambda row: (row.get("val_macro_f1") or -1, -row.get("epoch", 0)))
    # The training loop keeps the first strict improvement, so the saved epoch is authoritative.
    return {
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "best_epoch_train_loss": best_entry.get("train_loss"),
        "best_epoch_train_acc": best_entry.get("train_accuracy"),
        "best_epoch_val_loss": best_entry.get("val_loss"),
        "best_epoch_val_acc": best_entry.get("val_accuracy"),
        "best_epoch_val_macro_f1": best_entry.get("val_macro_f1"),
        "history_argmax_epoch": selected.get("epoch"),
        "final_epoch": final_entry.get("epoch"),
        "final_epoch_train_loss": final_entry.get("train_loss"),
        "final_epoch_train_acc": final_entry.get("train_accuracy"),
        "final_epoch_val_loss": final_entry.get("val_loss"),
        "final_epoch_val_acc": final_entry.get("val_accuracy"),
        "final_epoch_val_macro_f1": final_entry.get("val_macro_f1"),
    }


def _pack_metrics(metrics: Dict[str, Any], active_f1: float, correct: int, preds: Sequence[int], total: int) -> Dict[str, Any]:
    return {
        "accuracy": metrics["accuracy"],
        "accuracy_pct": round(metrics["accuracy"] * 100, 2),
        "correct_samples": correct,
        "total_samples": total,
        "macro_f1_71class": metrics["macro_f1"],
        "active_class_macro_f1": active_f1,
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "val_loss": metrics["loss"],
        "unique_predicted_classes": len(set(preds)),
    }


def _deltas(candidate: Dict[str, Any], reference: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "accuracy_delta_pp": round(candidate["accuracy_pct"] - reference["accuracy_pct"], 2),
        "correct_samples_delta": candidate["correct_samples"] - reference["correct_samples"],
        "macro_f1_delta": round(candidate["macro_f1_71class"] - reference["macro_f1_71class"], 4),
        "active_class_macro_f1_delta": round(
            candidate["active_class_macro_f1"] - reference["active_class_macro_f1"], 4
        ),
        "macro_precision_delta": round(candidate["macro_precision"] - reference["macro_precision"], 4),
        "macro_recall_delta": round(candidate["macro_recall"] - reference["macro_recall"], 4),
        "val_loss_delta": round(candidate["val_loss"] - reference["val_loss"], 4),
        "unique_predicted_classes_delta": (
            candidate["unique_predicted_classes"] - reference["unique_predicted_classes"]
        ),
    }


def run_evaluation(
    training_duration_sec: Optional[float] = None,
    test_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _assert_no_test_access()
    for path in (EXP3A_CKPT, EXP4A_CKPT, EXP4B_CKPT, EXP4C_CKPT):
        if not path.exists():
            raise FileNotFoundError(f"[FATAL] Required checkpoint missing: {path}")

    device = torch.device(DEVICE_NAME)
    criterion = nn.CrossEntropyLoss()
    model_4c, chk_4c = _load_model_from_ckpt(EXP4C_CKPT, device)
    ckpt_epoch = int(chk_4c.get("epoch", -1))
    ckpt_cfg = chk_4c.get("config", {})
    ckpt_model_cfg = chk_4c.get("model_config", {})
    reported_val = chk_4c.get("best_val_metrics", {})
    class_names = list(chk_4c.get("classes", []))
    num_classes = len(class_names)

    if not ckpt_cfg.get("augmentation_enabled"):
        raise RuntimeError("[SAFETY] Experiment 4C checkpoint does not have spatial augmentation enabled.")
    if not ckpt_cfg.get("temporal_augmentation_enabled"):
        raise RuntimeError("[SAFETY] Experiment 4C checkpoint does not have temporal augmentation enabled.")

    print(f"[INFO] Checkpoint epoch              : {ckpt_epoch}")
    print(f"[INFO] Spatial enabled / sigma       : {ckpt_cfg.get('augmentation_enabled')} / {ckpt_cfg.get('augmentation_sigma')}")
    print(
        f"[INFO] Temporal enabled / range      : {ckpt_cfg.get('temporal_augmentation_enabled')} / "
        f"[{ckpt_cfg.get('temporal_min_speed_factor')}, {ckpt_cfg.get('temporal_max_speed_factor')}]"
    )

    val_dataset = ISLLandmarkDataset(
        split_dir=VAL_DIR,
        label_encoder=LabelEncoder(classes=class_names),
        min_frames=int(ckpt_cfg.get("min_frames", 10)),
        filter_suitability=bool(ckpt_cfg.get("filter_suitability", True)),
        label_key=str(ckpt_cfg.get("label_key", "sentence_text")),
    )
    signer_ids = sorted({str(sample["metadata"].get("signer_id")) for sample in val_dataset.samples})
    if signer_ids != ["6"]:
        raise RuntimeError(f"[SAFETY] Validation signer ids were {signer_ids}, expected ['6'].")
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=int(ckpt_cfg.get("input_dim", 229))),
    )
    print(f"[DATA] Validation samples: {len(val_dataset)} signer_ids={signer_ids}")

    metrics_4c = evaluate_model(model_4c, val_loader, criterion, device, num_classes, class_names)
    y_true, y_pred_4c, meta_all = _collect_predictions(model_4c, val_loader, device)
    active_4c, n_active = _active_class_macro_f1(metrics_4c.get("per_class", {}), class_names)
    correct_4c = sum(yt == yp for yt, yp in zip(y_true, y_pred_4c))
    total_val = len(y_true)

    orig_f1 = float(reported_val.get("macro_f1", -1.0))
    orig_acc = float(reported_val.get("accuracy", -1.0))
    orig_loss = float(reported_val.get("loss", -1.0))
    f1_match = abs(metrics_4c["macro_f1"] - orig_f1) < 1e-4
    acc_match = abs(metrics_4c["accuracy"] - orig_acc) < 1e-4
    loss_match = abs(metrics_4c["loss"] - orig_loss) < 1e-4
    print(f"[REPRODUCE] loss {metrics_4c['loss']:.4f} vs {orig_loss:.4f} -> {'PASS' if loss_match else 'FAIL'}")
    print(f"[REPRODUCE] acc  {metrics_4c['accuracy']:.4f} vs {orig_acc:.4f} -> {'PASS' if acc_match else 'FAIL'}")
    print(f"[REPRODUCE] f1   {metrics_4c['macro_f1']:.4f} vs {orig_f1:.4f} -> {'PASS' if f1_match else 'FAIL'}")

    references = {
        "exp3a": (EXP3A_CKPT, EXP3A_HIST, PRIOR_DURATIONS["exp3a"]),
        "exp4a": (EXP4A_CKPT, EXP4A_HIST, PRIOR_DURATIONS["exp4a"]),
        "exp4b": (EXP4B_CKPT, EXP4B_HIST, PRIOR_DURATIONS["exp4b"]),
    }
    packed_refs: Dict[str, Dict[str, Any]] = {}
    shifts: Dict[str, Dict[str, Any]] = {}
    for name, (ckpt_path, hist_path, duration) in references.items():
        model, chk = _load_model_from_ckpt(ckpt_path, device)
        metrics = evaluate_model(model, val_loader, criterion, device, num_classes, class_names)
        _, preds, _ = _collect_predictions(model, val_loader, device)
        active, _ = _active_class_macro_f1(metrics.get("per_class", {}), class_names)
        correct = sum(yt == yp for yt, yp in zip(y_true, preds))
        packed = _pack_metrics(metrics, active, correct, preds, total_val)
        summary = _summarize_history(hist_path, int(chk.get("epoch", -1)))
        summary["training_duration_sec"] = duration
        packed_refs[name] = {**packed, "training_summary": summary}
        shifts[name] = _summarize_prediction_shifts(y_true, preds, y_pred_4c, class_names, meta_all)
        print(
            f"[COMPARE] {name}: acc {packed['accuracy_pct']}% f1 {packed['macro_f1_71class']:.4f} "
            f"loss {packed['val_loss']:.4f} shifts {shifts[name]['total_changed_predictions']}"
        )

    hist_4c = _summarize_history(EXP4C_HIST, ckpt_epoch)
    if training_duration_sec is not None:
        hist_4c["training_duration_sec"] = round(float(training_duration_sec), 2)
    if hist_4c.get("history_argmax_epoch") not in (None, ckpt_epoch):
        raise RuntimeError(
            f"[AUDIT] Saved epoch {ckpt_epoch} is not the history macro-F1 argmax "
            f"({hist_4c.get('history_argmax_epoch')})."
        )

    pack_4c = _pack_metrics(metrics_4c, active_4c, correct_4c, y_pred_4c, total_val)
    pack_4c["num_active_classes"] = n_active
    misclassified = [
        {
            "clip_id": meta_all[i].get("clip_id", f"idx_{i}"),
            "true_id": int(yt),
            "true_class": class_names[yt],
            "predicted_id": int(yp),
            "predicted_class": class_names[yp],
        }
        for i, (yt, yp) in enumerate(zip(y_true, y_pred_4c))
        if yt != yp
    ]

    payload: Dict[str, Any] = {
        "experiment": "Experiment 4C — Combined Spatial and Temporal Augmentation",
        "primary_control": "Experiment 3A — Dropout Regularization (dropout=0.4, mean pooling, wd=0.0001)",
        "spatial_reference": "Experiment 4A — Spatial Coordinate Jitter (sigma=0.01)",
        "temporal_reference": "Experiment 4B — Temporal Speed Scaling ([0.90, 1.10])",
        "safety": {
            "signer_7_accessed": False,
            "evaluated_split": str(VAL_DIR),
            "validation_signer_ids": signer_ids,
            "spatial_augmentation_enabled": bool(ckpt_cfg.get("augmentation_enabled")),
            "temporal_augmentation_enabled": bool(ckpt_cfg.get("temporal_augmentation_enabled")),
            "checkpoint_path": str(EXP4C_CKPT),
        },
        "dataset_splits": {
            "train": "Signers 1-5 (298 usable samples)",
            "validation": f"Signer 6 ({total_val} usable samples, {n_active} active classes)",
            "test": "Signer 7 (untouched / not accessed)",
            "num_classes": num_classes,
        },
        "configuration": ckpt_cfg,
        "model_configuration": ckpt_model_cfg,
        "reproducibility": {
            "seed": ckpt_cfg.get("seed"),
            "execution_order": "spatial_jitter_then_temporal_resample",
            "spatial_seed_formula": "(base_seed + idx * 7919 + epoch * 104729) % (2**31 - 1)",
            "temporal_seed_formula": "(base_seed + idx * 1299709 + epoch * 15485863 + 17) % (2**31 - 1)",
        },
        "reproduction_check": {
            "reported_val_loss": orig_loss,
            "reproduced_val_loss": metrics_4c["loss"],
            "reported_val_macro_f1": orig_f1,
            "reproduced_val_macro_f1": metrics_4c["macro_f1"],
            "reported_val_acc": orig_acc,
            "reproduced_val_acc": metrics_4c["accuracy"],
            "passed": bool(f1_match and acc_match and loss_match),
        },
        "training_summary": hist_4c,
        "validation_metrics": pack_4c,
        "comparison": {
            "exp3a": packed_refs["exp3a"],
            "exp4a": packed_refs["exp4a"],
            "exp4b": packed_refs["exp4b"],
            "exp4c": {**pack_4c, "training_summary": hist_4c},
            "deltas_vs_exp3a": _deltas(pack_4c, packed_refs["exp3a"]),
            "deltas_vs_exp4a": _deltas(pack_4c, packed_refs["exp4a"]),
            "deltas_vs_exp4b": _deltas(pack_4c, packed_refs["exp4b"]),
        },
        "prediction_shifts_vs_exp3a": shifts["exp3a"],
        "prediction_shifts_vs_exp4a": shifts["exp4a"],
        "prediction_shifts_vs_exp4b": shifts["exp4b"],
        "top_predicted_classes": dict(Counter(class_names[p] for p in y_pred_4c).most_common(10)),
        "misclassified_validation_examples": misclassified,
        "per_class_metrics": metrics_4c.get("per_class", {}),
        "confusion_matrix": compute_confusion_matrix(y_true, y_pred_4c, num_classes=num_classes).tolist(),
        "class_names": class_names,
    }
    if test_summary is not None:
        payload["test_results"] = test_summary

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[REPORT] Wrote {REPORT_JSON}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Experiment 4C on Signer 6 validation only.")
    parser.add_argument("--duration-sec", type=float, default=None, help="Measured training duration in seconds.")
    args = parser.parse_args()
    run_evaluation(training_duration_sec=args.duration_sec)


if __name__ == "__main__":
    main()
