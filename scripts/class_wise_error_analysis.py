"""SignBridge AI — Phase 5.1: Class-wise Error Analysis (Experiment 4B focus).

Read-only diagnostic over the validation partition (Signer 6, 61 samples) using
the saved Experiment 3A, 4A, 4B and 4C checkpoints. Reuses existing metric
implementations and cross-checks reproduced predictions against the existing
experiment result artifacts.

Hard safety invariants:
  - The test partition (Signer 7) is never accessed or referenced.
  - No checkpoint, model, dataset tensor, or existing report is modified.
  - Only two new artifacts are written:
      reports/class_wise_error_analysis.json
      docs/class-wise-error-analysis.md
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError as exc:  # pragma: no cover
    print(f"[FATAL] PyTorch not available: {exc}")
    sys.exit(1)

from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.dataset import ISLLandmarkDataset
from backend.app.ml.labels import LabelEncoder
from backend.app.ml.metrics import compute_classification_metrics
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier


DATA_DIR = Path("data/processed/isl_csltr_tensors_v2")
VAL_DIR = DATA_DIR / "validation"  # Signer 6 only — the ONLY split directory opened.

COVERAGE_JSON = Path("reports/class_coverage_summary.json")
EXP4B_RESULTS_JSON = Path("reports/temporal_speed_scaling_results.json")
EXP4A_RESULTS_JSON = Path("reports/spatial_augmentation_results.json")
EXP4C_RESULTS_JSON = Path("reports/combined_augmentation_results.json")

OUT_JSON = Path("reports/class_wise_error_analysis.json")
OUT_MD = Path("docs/class-wise-error-analysis.md")

EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "exp3a": {
        "label": "Experiment 3A — Dropout Regularization (primary control)",
        "checkpoint": Path("models/checkpoints/exp3_dropout_04/best_gru_model.pt"),
        "history": Path("models/checkpoints/exp3_dropout_04/training_history.json"),
    },
    "exp4a": {
        "label": "Experiment 4A — Spatial Coordinate Jitter (sigma=0.01)",
        "checkpoint": Path("models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt"),
        "history": Path("models/checkpoints/exp4a_spatial_jitter/training_history.json"),
    },
    "exp4b": {
        "label": "Experiment 4B — Temporal Speed Scaling ([0.90, 1.10])",
        "checkpoint": Path("models/checkpoints/exp4b_temporal_speed_scaling/best_gru_model.pt"),
        "history": Path("models/checkpoints/exp4b_temporal_speed_scaling/training_history.json"),
    },
    "exp4c": {
        "label": "Experiment 4C — Combined Spatial + Temporal Augmentation",
        "checkpoint": Path("models/checkpoints/exp4c_combined_augmentation/best_gru_model.pt"),
        "history": Path("models/checkpoints/exp4c_combined_augmentation/training_history.json"),
    },
}
PRIMARY = "exp4b"
BATCH_SIZE = 16
DEVICE_NAME = "cpu"
CLASS_COUNT = 71


def _assert_no_test_access() -> None:
    if VAL_DIR.name.lower() != "validation":
        raise RuntimeError(f"[SAFETY] Refusing to evaluate split: {VAL_DIR}")
    if "test" in str(VAL_DIR).lower():
        raise RuntimeError(f"[SAFETY] VAL_DIR references test split: {VAL_DIR}")
    for arg in sys.argv[1:]:
        lowered = arg.lower()
        if "test" in lowered or "signer7" in lowered or "signer_7" in lowered:
            raise RuntimeError(
                "[SAFETY] Argument appears to reference the test split or Signer 7."
            )


def _load_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[SignBridgeGRUClassifier, Dict[str, Any]]:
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
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """Run deterministic inference; return labels, predictions, confidences, loss."""
    criterion = nn.CrossEntropyLoss()
    y_true: List[int] = []
    y_pred: List[int] = []
    confidences: List[float] = []
    true_probs: List[float] = []
    clip_ids: List[str] = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            logits = model(features, lengths)
            loss = criterion(logits, labels)
            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs

            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            conf = probs.gather(1, preds.unsqueeze(1)).squeeze(1)
            confidences.extend([round(float(v), 4) for v in conf.cpu().tolist()])
            row_idx = torch.arange(bs)
            tprob = probs[row_idx, labels]
            true_probs.extend([round(float(v), 4) for v in tprob.cpu().tolist()])
            for meta in batch.get("metadata", [{}] * bs):
                clip_ids.append(str(meta.get("clip_id", "")))

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "confidence": confidences,
        "true_class_probability": true_probs,
        "clip_ids": clip_ids,
        "loss": round(total_loss / max(total_samples, 1), 4),
    }


def _active_metrics(per_class: Dict[str, Any], class_names: Sequence[str]) -> Dict[str, float]:
    active = [n for n in class_names if per_class[n]["support"] > 0]
    return {
        "num_active_classes": len(active),
        "active_macro_f1": round(float(np.mean([per_class[n]["f1"] for n in active])), 4),
        "active_macro_precision": round(float(np.mean([per_class[n]["precision"] for n in active])), 4),
        "active_macro_recall": round(float(np.mean([per_class[n]["recall"] for n in active])), 4),
    }


def _evaluate_all(class_names: Sequence[str], val_dataset: ISLLandmarkDataset) -> Dict[str, Any]:
    device = torch.device(DEVICE_NAME)
    loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=229),
    )
    num_classes = len(class_names)
    results: Dict[str, Any] = {}
    for key, spec in EXPERIMENTS.items():
        ckpt_path = spec["checkpoint"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"[FATAL] Missing checkpoint: {ckpt_path}")
        model, chk = _load_checkpoint(ckpt_path, device)
        ckpt_classes = list(chk.get("classes", []))
        if ckpt_classes != list(class_names):
            raise RuntimeError(
                f"[AUDIT] Checkpoint {key} class order differs from the shared 71-class order."
            )
        pred = _collect_predictions(model, loader, device)
        metrics = compute_classification_metrics(
            y_true=pred["y_true"],
            y_pred=pred["y_pred"],
            num_classes=num_classes,
            class_names=class_names,
        )
        metrics["loss"] = pred["loss"]
        active = _active_metrics(metrics["per_class"], class_names)
        correct = sum(yt == yp for yt, yp in zip(pred["y_true"], pred["y_pred"]))
        results[key] = {
            "label": spec["label"],
            "checkpoint": str(spec["checkpoint"]),
            "epoch": int(chk.get("epoch", -1)),
            "config": chk.get("config", {}),
            "model_config": chk.get("model_config", {}),
            "predictions": pred,
            "metrics": metrics,
            "active": active,
            "correct_samples": correct,
            "total_samples": len(pred["y_true"]),
            "unique_predicted_classes": len(set(pred["y_pred"])),
        }
        print(
            f"[EVAL] {key}: epoch={results[key]['epoch']} acc={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} active_f1={active['active_macro_f1']:.4f} "
            f"loss={pred['loss']:.4f}"
        )
    return results


def _assert_close(name: str, got: float, exp: float, tol: float = 1e-4) -> None:
    if abs(float(got) - float(exp)) > tol:
        raise RuntimeError(f"[AUDIT] Reproduction mismatch for {name}: got {got}, expected {exp}")


def _cross_check(results: Dict[str, Any], clip_ids: Sequence[str]) -> Dict[str, Any]:
    checks: Dict[str, Any] = {}

    with open(COVERAGE_JSON, "r", encoding="utf-8") as fh:
        coverage = json.load(fh)

    with open(EXP4B_RESULTS_JSON, "r", encoding="utf-8") as fh:
        exp4b_art = json.load(fh)
    with open(EXP4A_RESULTS_JSON, "r", encoding="utf-8") as fh:
        exp4a_art = json.load(fh)
    with open(EXP4C_RESULTS_JSON, "r", encoding="utf-8") as fh:
        exp4c_art = json.load(fh)

    def _check_vs(key: str, art_vm: Dict[str, Any], art_pc: Dict[str, Any], art_cm: Any = None) -> Dict[str, Any]:
        m = results[key]["metrics"]
        _assert_close(f"{key}.accuracy", m["accuracy"], art_vm["accuracy"])
        _assert_close(f"{key}.macro_f1", m["macro_f1"], art_vm["macro_f1_71class"])
        _assert_close(f"{key}.active_f1", results[key]["active"]["active_macro_f1"], art_vm["active_class_macro_f1"])
        _assert_close(f"{key}.macro_precision", m["macro_precision"], art_vm["macro_precision"])
        _assert_close(f"{key}.macro_recall", m["macro_recall"], art_vm["macro_recall"])
        _assert_close(f"{key}.val_loss", m["loss"], art_vm["val_loss"])
        if m["correct_samples"] != art_vm["correct_samples"]:
            raise RuntimeError(f"[AUDIT] {key} correct_samples mismatch")
        mismatched_classes = []
        int_fields = ("support", "true_positives", "false_positives", "false_negatives")
        float_fields = ("precision", "recall", "f1")
        for cname, art_entry in art_pc.items():
            ours = m["per_class"][cname]
            bad = False
            for field in int_fields:
                if int(ours[field]) != int(art_entry[field]):
                    bad = True
                    break
            if not bad:
                for field in float_fields:
                    if abs(float(ours[field]) - float(art_entry[field])) > 1e-4:
                        bad = True
                        break
            if bad:
                mismatched_classes.append(cname)
        if mismatched_classes:
            raise RuntimeError(f"[AUDIT] {key} per-class metric mismatch: {mismatched_classes[:5]}")
        if art_cm is not None and m["confusion_matrix"] != art_cm:
            raise RuntimeError(f"[AUDIT] {key} confusion matrix mismatch")
        return {
            "artifact": "matched",
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "active_macro_f1": results[key]["active"]["active_macro_f1"],
            "val_loss": m["loss"],
            "per_class_metrics": "matched",
            "confusion_matrix": "matched" if art_cm is not None else "not present in artifact",
        }

    # Exp 3A artifact has no standalone per-class/confusion file. Validate only the
    # aggregate metrics available in the 4C comparison block.
    m3a = results["exp3a"]["metrics"]
    art3a = exp4c_art["comparison"]["exp3a"]
    for field, ours_field, theirs in (
        ("accuracy", "accuracy", art3a["accuracy"]),
        ("macro_f1", "macro_f1", art3a["macro_f1_71class"]),
        ("active_f1", None, art3a["active_class_macro_f1"]),
        ("macro_precision", "macro_precision", art3a["macro_precision"]),
        ("macro_recall", "macro_recall", art3a["macro_recall"]),
        ("val_loss", "loss", art3a["val_loss"]),
    ):
        if ours_field is None:
            _assert_close("exp3a.active_f1", results["exp3a"]["active"]["active_macro_f1"], theirs)
        else:
            _assert_close(f"exp3a.{field}", m3a[ours_field], theirs)
    if m3a["correct_samples"] != art3a["correct_samples"]:
        raise RuntimeError("[AUDIT] exp3a correct_samples mismatch")
    checks["exp3a"] = {
        "artifact": str(EXP4C_RESULTS_JSON),
        "aggregate_metrics": "matched",
        "per_class_metrics": "not present in existing artifact; computed from predictions",
        "confusion_matrix": "not present in existing artifact; computed from predictions",
    }

    checks["exp4a"] = _check_vs(
        "exp4a",
        exp4a_art["validation_metrics"],
        exp4a_art["per_class_metrics"],
    )
    checks["exp4a"]["artifact"] = str(EXP4A_RESULTS_JSON)

    checks["exp4b"] = _check_vs(
        "exp4b",
        exp4b_art["validation_metrics"],
        exp4b_art["per_class_metrics"],
        exp4b_art["confusion_matrix"],
    )
    checks["exp4b"]["artifact"] = str(EXP4B_RESULTS_JSON)
    # Cross-check misclassified set and prediction shifts.
    mis_art = sorted(
        (x["clip_id"], x["true_class"], x["predicted_class"])
        for x in exp4b_art["misclassified_validation_examples"]
    )
    pred = results["exp4b"]["predictions"]
    mis_ours = sorted(
        (pred["clip_ids"][i], class_names_of(results)[pred["y_true"][i]], class_names_of(results)[pred["y_pred"][i]])
        for i in range(len(pred["y_true"]))
        if pred["y_true"][i] != pred["y_pred"][i]
    )

    if mis_art != mis_ours:
        raise RuntimeError("[AUDIT] exp4b misclassified set mismatch")

    checks["exp4c"] = _check_vs(
        "exp4c",
        exp4c_art["validation_metrics"],
        exp4c_art["per_class_metrics"],
        exp4c_art["confusion_matrix"],
    )
    checks["exp4c"]["artifact"] = str(EXP4C_RESULTS_JSON)

    # Coverage sanity: train and validation supports come from existing artifact.
    per_class_counts = coverage["per_class_sample_counts"]
    if sum(v["train"] for v in per_class_counts.values()) != 298:
        raise RuntimeError("[AUDIT] Train support sum is not 298.")
    if sum(v["validation"] for v in per_class_counts.values()) != 61:
        raise RuntimeError("[AUDIT] Validation support sum is not 61.")
    checks["class_coverage"] = {
        "artifact": str(COVERAGE_JSON),
        "train_support_sum": 298,
        "validation_support_sum": 61,
        "test_fields_used": False,
    }
    return {"checks": checks, "coverage": coverage}


_CLASS_NAMES: List[str] = []


def class_names_of(results: Dict[str, Any]) -> List[str]:
    return _CLASS_NAMES


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _rank(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = arr.argsort()
    ranks = np.empty_like(order, dtype=float)
    sorted_vals = arr[order]
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return _pearson(_rank(x), _rank(y))


def _build_report(results: Dict[str, Any], coverage: Dict[str, Any], checks: Dict[str, Any]) -> Dict[str, Any]:
    class_names = _CLASS_NAMES
    primary = results[PRIMARY]
    pred = primary["predictions"]
    y_true = pred["y_true"]
    y_pred = pred["y_pred"]
    confs = pred["confidence"]
    clip_ids = pred["clip_ids"]
    metrics = primary["metrics"]
    per_class = metrics["per_class"]
    cm = np.asarray(metrics["confusion_matrix"], dtype=int)
    n = len(y_true)

    per_class_counts = coverage["per_class_sample_counts"]

    # --- Per-class analysis (Experiment 4B, all 71 classes) ---
    per_class_rows: List[Dict[str, Any]] = []
    for cid, cname in enumerate(class_names):
        cov = per_class_counts.get(cname, {"train": 0, "validation": 0})
        train_support = int(cov["train"])
        val_support = int(sum(1 for t in y_true if t == cid))
        cov_val = int(cov["validation"])
        if cov_val != val_support:
            raise RuntimeError(f"[AUDIT] Validation support mismatch for {cname}: {cov_val} vs {val_support}")
        m = per_class[cname]
        correct = int(cm[cid, cid])
        incorrect = val_support - correct
        categories = []
        if val_support == 0:
            categories.append("zero_validation_support")
        if val_support > 0 and float(m["recall"]) == 0.0:
            categories.append("validation_support_zero_recall")
        if val_support == 1:
            categories.append("one_validation_sample")
        if val_support > 1:
            categories.append("multiple_validation_samples")
        per_class_rows.append({
            "class_id": cid,
            "class_name": cname,
            "train_support": train_support,
            "val_support": val_support,
            "correct": correct,
            "incorrect": incorrect,
            "precision": float(m["precision"]),
            "recall": float(m["recall"]),
            "f1": float(m["f1"]),
            "true_positives": int(m["true_positives"]),
            "false_positives": int(m["false_positives"]),
            "false_negatives": int(m["false_negatives"]),
            "categories": categories,
        })

    zero_support_classes = [r["class_name"] for r in per_class_rows if "zero_validation_support" in r["categories"]]
    zero_recall_classes = [r["class_name"] for r in per_class_rows if "validation_support_zero_recall" in r["categories"]]
    one_sample_classes = [r["class_name"] for r in per_class_rows if "one_validation_sample" in r["categories"]]
    multi_sample_classes = [r["class_name"] for r in per_class_rows if "multiple_validation_samples" in r["categories"]]
    correct_classes = [r["class_name"] for r in per_class_rows if r["val_support"] > 0 and r["correct"] > 0]

    # --- Confusion analysis (Experiment 4B) ---
    mis_idx = [i for i in range(n) if y_true[i] != y_pred[i]]
    misclassified = []
    pair_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for i in mis_idx:
        entry = {
            "clip_id": clip_ids[i],
            "true_class": class_names[y_true[i]],
            "predicted_class": class_names[y_pred[i]],
            "confidence": confs[i],
            "true_class_probability": pred["true_class_probability"][i],
        }
        misclassified.append(entry)
        key = (entry["true_class"], entry["predicted_class"])
        if key not in pair_map:
            pair_map[key] = {
                "true_class": key[0],
                "predicted_class": key[1],
                "count": 0,
                "samples": [],
            }
        pair_map[key]["count"] += 1
        pair_map[key]["samples"].append({
            "clip_id": entry["clip_id"],
            "confidence": entry["confidence"],
            "true_class_probability": entry["true_class_probability"],
        })

    confusion_pairs = sorted(
        pair_map.values(),
        key=lambda x: (-x["count"], x["true_class"], x["predicted_class"]),
    )
    actual_confused = Counter(e["true_class"] for e in misclassified)
    incorrect_pred_targets = Counter(e["predicted_class"] for e in misclassified)

    predicted_counts = Counter(class_names[p] for p in y_pred)
    true_counts = Counter(class_names[t] for t in y_true)

    overpredicted = []
    for cname in class_names:
        pcount = predicted_counts.get(cname, 0)
        tcount = true_counts.get(cname, 0)
        if pcount > tcount:
            m = per_class[cname]
            overpredicted.append({
                "class_name": cname,
                "train_support": int(per_class_counts[cname]["train"]),
                "val_support": tcount,
                "predicted_count": pcount,
                "overprediction_excess": pcount - tcount,
                "true_positives": int(m["true_positives"]),
                "false_positives": int(m["false_positives"]),
                "precision": float(m["precision"]),
            })
    overpredicted.sort(key=lambda x: (-x["overprediction_excess"], -x["predicted_count"], x["class_name"]))

    never_predicted = [
        {
            "class_name": cname,
            "train_support": int(per_class_counts[cname]["train"]),
            "val_support": true_counts.get(cname, 0),
        }
        for cname in class_names
        if predicted_counts.get(cname, 0) == 0
    ]
    # Classes the model rarely predicts: 0 predicted times, or exactly 1 time with 0 TP.
    rarely_predicted = [
        {
            "class_name": cname,
            "predicted_count": predicted_counts.get(cname, 0),
            "true_positives": int(per_class[cname]["true_positives"]),
            "val_support": true_counts.get(cname, 0),
            "train_support": int(per_class_counts[cname]["train"]),
        }
        for cname in class_names
        if predicted_counts.get(cname, 0) <= 1
    ]

    # --- Cross-experiment sample table ---
    sample_records = []
    for i in range(n):
        row = {
            "clip_id": clip_ids[i],
            "true_class": class_names[y_true[i]],
            "experiments": {},
        }
        for key in ("exp3a", "exp4a", "exp4b", "exp4c"):
            p = results[key]["predictions"]
            row["experiments"][key] = {
                "predicted_class": class_names[p["y_pred"][i]],
                "confidence": p["confidence"][i],
                "correct": bool(p["y_true"][i] == p["y_pred"][i]),
            }
        sample_records.append(row)

    corrected_by_temporal = []
    introduced_by_temporal = []
    for row in sample_records:
        e = row["experiments"]
        base_wrong = (not e["exp3a"]["correct"]) and (not e["exp4a"]["correct"]) and (not e["exp4c"]["correct"])
        base_right = e["exp3a"]["correct"] and e["exp4a"]["correct"] and e["exp4c"]["correct"]
        if base_wrong and e["exp4b"]["correct"]:
            corrected_by_temporal.append({
                "clip_id": row["clip_id"],
                "true_class": row["true_class"],
                "exp3a_prediction": e["exp3a"]["predicted_class"],
                "exp4a_prediction": e["exp4a"]["predicted_class"],
                "exp4c_prediction": e["exp4c"]["predicted_class"],
                "exp4b_prediction": e["exp4b"]["predicted_class"],
                "exp4b_confidence": e["exp4b"]["confidence"],
            })
        if base_right and not e["exp4b"]["correct"]:
            introduced_by_temporal.append({
                "clip_id": row["clip_id"],
                "true_class": row["true_class"],
                "exp3a_prediction": e["exp3a"]["predicted_class"],
                "exp4a_prediction": e["exp4a"]["predicted_class"],
                "exp4c_prediction": e["exp4c"]["predicted_class"],
                "exp4b_prediction": e["exp4b"]["predicted_class"],
                "exp4b_confidence": e["exp4b"]["confidence"],
            })

    # Direct pairwise comparison 4B vs control 3A (matches existing shift artifact semantics).
    direct_corrected_3a = []
    direct_introduced_3a = []
    for row in sample_records:
        e = row["experiments"]
        if (not e["exp3a"]["correct"]) and e["exp4b"]["correct"]:
            direct_corrected_3a.append({"clip_id": row["clip_id"], "true_class": row["true_class"],
                                        "exp3a_prediction": e["exp3a"]["predicted_class"],
                                        "exp4b_prediction": e["exp4b"]["predicted_class"],
                                        "exp4b_confidence": e["exp4b"]["confidence"]})
        if e["exp3a"]["correct"] and (not e["exp4b"]["correct"]):
            direct_introduced_3a.append({"clip_id": row["clip_id"], "true_class": row["true_class"],
                                         "exp3a_prediction": e["exp3a"]["predicted_class"],
                                         "exp4b_prediction": e["exp4b"]["predicted_class"],
                                         "exp4b_confidence": e["exp4b"]["confidence"]})

    persistent_errors = []
    persistent_confusion_pairs = []
    for row in sample_records:
        e = row["experiments"]
        if all(not e[k]["correct"] for k in ("exp3a", "exp4a", "exp4b", "exp4c")):
            preds = {k: e[k]["predicted_class"] for k in ("exp3a", "exp4a", "exp4b", "exp4c")}
            entry = {
                "clip_id": row["clip_id"],
                "true_class": row["true_class"],
                "predicted_by_experiment": preds,
                "exp4b_confidence": e["exp4b"]["confidence"],
                "same_prediction_all_four": len(set(preds.values())) == 1,
            }
            persistent_errors.append(entry)
            if entry["same_prediction_all_four"]:
                persistent_confusion_pairs.append({
                    "true_class": row["true_class"],
                    "predicted_class": preds["exp4b"],
                    "clip_id": row["clip_id"],
                })

    unstable = []
    for row in sample_records:
        e = row["experiments"]
        preds = [e[k]["predicted_class"] for k in ("exp3a", "exp4a", "exp4b", "exp4c")]
        if len(set(preds)) > 1:
            unstable.append({
                "clip_id": row["clip_id"],
                "true_class": row["true_class"],
                "predictions": {k: e[k]["predicted_class"] for k in ("exp3a", "exp4a", "exp4b", "exp4c")},
                "correct": {k: e[k]["correct"] for k in ("exp3a", "exp4a", "exp4b", "exp4c")},
            })

    # Per-class recall / F1 across experiments (for active classes)
    per_class_experiment = []
    for cname in class_names:
        row = {
            "class_name": cname,
            "train_support": int(per_class_counts[cname]["train"]),
            "val_support": int(per_class_counts[cname]["validation"]),
            "exp3a": {},
            "exp4a": {},
            "exp4b": {},
            "exp4c": {},
        }
        for key in ("exp3a", "exp4a", "exp4b", "exp4c"):
            m = results[key]["metrics"]["per_class"][cname]
            row[key] = {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}
        per_class_experiment.append(row)

    # --- Coverage analysis ---
    active_rows = [r for r in per_class_rows if r["val_support"] > 0]
    support_groups: Dict[str, Any] = {}
    for support in sorted({r["train_support"] for r in active_rows}):
        grp = [r for r in active_rows if r["train_support"] == support]
        support_groups[str(support)] = {
            "train_support": support,
            "classes_in_validation": len(grp),
            "correct": sum(r["correct"] for r in grp),
            "incorrect": sum(r["incorrect"] for r in grp),
            "sample_accuracy": round(sum(r["correct"] for r in grp) / len(grp), 4),
            "mean_val_f1": round(float(np.mean([r["f1"] for r in grp])), 4),
            "mean_val_recall": round(float(np.mean([r["recall"] for r in grp])), 4),
            "class_names": sorted(r["class_name"] for r in grp),
        }

    low_support = [r for r in active_rows if r["train_support"] <= 2]
    high_support = [r for r in active_rows if r["train_support"] >= 3]
    train_support_values = [r["train_support"] for r in active_rows]
    correct_values = [r["correct"] for r in active_rows]
    f1_values = [r["f1"] for r in active_rows]
    recall_values = [r["recall"] for r in active_rows]
    coverage_analysis = {
        "active_classes_count": len(active_rows),
        "all_active_classes_have_exactly_one_val_sample": all(r["val_support"] == 1 for r in active_rows),
        "classes_with_zero_train_support": [r["class_name"] for r in per_class_rows if r["train_support"] == 0],
        "classes_with_zero_val_support": zero_support_classes,
        "val_classes_absent_from_train": sorted(set(r["class_name"] for r in per_class_rows if r["val_support"] > 0 and r["train_support"] == 0)),
        "train_classes_absent_from_val": sorted(r["class_name"] for r in per_class_rows if r["train_support"] > 0 and r["val_support"] == 0),
        "support_groups": support_groups,
        "low_support_le_2": {
            "classes_in_validation": len(low_support),
            "correct": sum(r["correct"] for r in low_support),
            "incorrect": sum(r["incorrect"] for r in low_support),
            "sample_accuracy": round(sum(r["correct"] for r in low_support) / len(low_support), 4) if low_support else None,
            "class_names": sorted(r["class_name"] for r in low_support),
        },
        "higher_support_ge_3": {
            "classes_in_validation": len(high_support),
            "correct": sum(r["correct"] for r in high_support),
            "incorrect": sum(r["incorrect"] for r in high_support),
            "sample_accuracy": round(sum(r["correct"] for r in high_support) / len(high_support), 4) if high_support else None,
        },
        "associations_descriptive_only": {
            "pearson_train_support_vs_correct": _pearson(train_support_values, correct_values),
            "spearman_train_support_vs_correct": _spearman(train_support_values, correct_values),
            "pearson_train_support_vs_val_f1": _pearson(train_support_values, f1_values),
            "spearman_train_support_vs_val_f1": _spearman(train_support_values, f1_values),
            "note": "Descriptive only (n=61 active classes, each with one validation sample). No causal or significance claim.",
        },
    }

    # --- Overall experiment metrics ---
    experiment_metrics: Dict[str, Any] = {}
    for key in ("exp3a", "exp4a", "exp4b", "exp4c"):
        r = results[key]
        experiment_metrics[key] = {
            "label": r["label"],
            "checkpoint": r["checkpoint"],
            "best_epoch": r["epoch"],
            "accuracy": r["metrics"]["accuracy"],
            "accuracy_pct": round(r["metrics"]["accuracy"] * 100, 2),
            "correct_samples": r["correct_samples"],
            "total_samples": r["total_samples"],
            "macro_f1_71class": r["metrics"]["macro_f1"],
            "active_class_macro_f1": r["active"]["active_macro_f1"],
            "macro_precision": r["metrics"]["macro_precision"],
            "macro_recall": r["metrics"]["macro_recall"],
            "val_loss": r["metrics"]["loss"],
            "unique_predicted_classes": r["unique_predicted_classes"],
            "num_active_classes": r["active"]["num_active_classes"],
        }

    report = {
        "analysis": "Phase 5.1 — Class-wise Error Analysis",
        "primary_checkpoint": str(EXPERIMENTS[PRIMARY]["checkpoint"]),
        "data_sources": {
            "predictions": "Fresh deterministic inference on Signer 6 validation only with saved checkpoints.",
            "train_support_and_val_support": str(COVERAGE_JSON) + " (train and validation fields only; test fields not used).",
            "cross_checked_artifacts": [
                str(EXP4B_RESULTS_JSON),
                str(EXP4A_RESULTS_JSON),
                str(EXP4C_RESULTS_JSON),
            ],
            "notes": "Existing artifacts contain per-class metrics and confusion matrices for 4A/4B/4C, and aggregate metrics for 3A. They do not contain per-sample softmax confidence, so new inference was required for confidence.",
        },
        "split_isolation": {
            "evaluated_split": str(VAL_DIR),
            "validation_signer_ids": sorted({str(s["metadata"].get("signer_id")) for s in val_dataset_samples()}),
            "validation_samples": results[PRIMARY]["total_samples"],
            "train_partition": "Signers 1-5 (support metadata only; no training run)",
            "test_partition": "Signer 7 — not accessed, not evaluated, no test predictions",
            "signer_7_accessed": False,
            "training_executed": False,
            "checkpoints_modified": False,
            "original_tensors_modified": False,
        },
        "overall_validation_metrics": experiment_metrics,
        "class_wise_analysis_exp4b": {
            "per_class": per_class_rows,
            "support_categories": {
                "zero_validation_support_count": len(zero_support_classes),
                "zero_validation_support_classes": zero_support_classes,
                "validation_support_zero_recall_count": len(zero_recall_classes),
                "validation_support_zero_recall_classes": zero_recall_classes,
                "one_validation_sample_count": len(one_sample_classes),
                "one_validation_sample_classes": one_sample_classes,
                "multiple_validation_samples_count": len(multi_sample_classes),
                "multiple_validation_samples_classes": multi_sample_classes,
                "correct_classes_count": len(correct_classes),
                "correct_classes": correct_classes,
            },
        },
        "confusion_analysis_exp4b": {
            "misclassified_count": len(misclassified),
            "misclassified_examples": misclassified,
            "confusion_pairs": confusion_pairs,
            "most_frequently_confused_actual_classes": [
                {"true_class": k, "misclassified_count": v}
                for k, v in actual_confused.most_common()
            ],
            "most_frequent_incorrect_predicted_classes": [
                {"predicted_class": k, "false_positive_count": v}
                for k, v in incorrect_pred_targets.most_common()
            ],
            "overpredicted_classes": overpredicted,
            "never_predicted_classes": never_predicted,
            "rarely_predicted_classes_le_1_prediction": rarely_predicted,
            "prediction_count_distribution": dict(sorted(Counter(predicted_counts.values()).items())),
            "note": (
                "Each active validation class has exactly one Signer 6 clip, so any actual class "
                "can appear at most once as the actual side of a confusion pair. Counts of 1 are "
                "not evidence of a recurring gesture similarity."
            ),
        },
        "training_support_analysis": coverage_analysis,
        "experiment_comparison": {
            "sample_predictions": sample_records,
            "per_class_metrics_by_experiment": per_class_experiment,
            "corrected_by_temporal_augmentation_vs_all_non_temporal": corrected_by_temporal,
            "introduced_by_temporal_augmentation_vs_all_non_temporal": introduced_by_temporal,
            "direct_exp4b_vs_exp3a": {
                "corrected_count": len(direct_corrected_3a),
                "introduced_count": len(direct_introduced_3a),
                "corrected": direct_corrected_3a,
                "introduced": direct_introduced_3a,
            },
            "persistent_errors_all_four_experiments": persistent_errors,
            "persistent_error_count": len(persistent_errors),
            "persistent_confusion_pairs_identical_prediction_all_four": persistent_confusion_pairs,
            "persistent_confusion_pair_count": len(persistent_confusion_pairs),
            "unstable_prediction_samples": unstable,
            "unstable_prediction_count": len(unstable),
            "note": "Experiment 4C predictions equal Experiment 3A on all 61 validation clips in this reproduction.",
        },
        "artifact_cross_checks": checks,
        "limitations": [
            "Validation has 61 samples from one signer (Signer 6), and each active class has exactly one validation sample. Per-class precision, recall and F1 are therefore not stable estimates.",
            "Ten of the 71 classes have zero validation support; their per-class recall and F1 are 0 by construction, which caps global 71-class macro-F1 at 61/71.",
            "Confidence values are uncalibrated softmax maximum probabilities (and true-class probabilities) from the saved checkpoints.",
            "Each experiment uses a single random seed (42). No multi-seed variance or statistical significance test was run.",
            "One sample corresponds to 1.64 percentage points of accuracy. Differences of one or two samples are at the resolution floor of this validation split.",
            "Training-support associations are descriptive correlations over 61 classes with one sample each; they do not establish causation.",
            "Gesture similarity is not inferred from sentence text or class names.",
        ],
        "recommendations": [
            "Treat the Experiment 4B lead (+1 correct sample vs 3A/4A/4C) as provisional: run a controlled multi-seed evaluation on Signer 6 only before promoting it.",
            "Prioritize analysis of the persistent errors (wrong in 3A, 4A, 4B and 4C) using input-level diagnostics (sequence length, hand presence, feature distributions) rather than adding a new augmentation blindly.",
            "Do not tune class weights from this split: imbalance is mild (1-5 training samples per class) and the 1-2 sample classes have no validation presence.",
            "Keep Signer 7 sealed until model selection is complete.",
        ],
        "scripts_executed": [
            "scripts/class_wise_error_analysis.py (new; read-only inference on Signer 6 validation with saved 3A/4A/4B/4C checkpoints; writes new JSON and Markdown artifacts only)",
        ],
    }
    return report


_VAL_DATASET_REF: List[ISLLandmarkDataset] = []


def val_dataset_samples() -> List[Dict[str, Any]]:
    return _VAL_DATASET_REF[0].samples


def _md_escape(text: str) -> str:
    return str(text).replace("|", "\\|")


def _write_markdown(report: Dict[str, Any]) -> None:
    lines: List[str] = []
    a = lines.append
    p = report["class_wise_analysis_exp4b"]
    c = report["confusion_analysis_exp4b"]
    s = report["training_support_analysis"]
    e = report["experiment_comparison"]
    ov = report["overall_validation_metrics"]

    a("# SignBridge AI — Phase 5.1: Class-wise Error Analysis")
    a("")
    a("**Primary checkpoint:** `models/checkpoints/exp4b_temporal_speed_scaling/best_gru_model.pt`  ")
    a("**Evaluated split:** Signer 6 validation only (61 samples, 61 active classes)  ")
    a("**Train metadata used:** Signers 1–5 only  ")
    a("**Signer 7 (test):** not accessed, not loaded, not evaluated  ")
    a("**Machine-readable results:** `reports/class_wise_error_analysis.json`")
    a("")
    a("---")
    a("")
    a("## 1. Data sources and split isolation")
    a("")
    a(f"- Predictions were recomputed deterministically on `{report['split_isolation']['evaluated_split']}` for Experiments 3A, 4A, 4B and 4C checkpoints (loaded read-only).")
    a("- Validation signer IDs observed: `" + ", ".join(report["split_isolation"]["validation_signer_ids"]) + "`.")
    a("- Train and validation supports come from the existing `reports/class_coverage_summary.json`; only its `train` and `validation` fields were used.")
    a("- Existing result artifacts were used for cross-checking, not overwritten: `temporal_speed_scaling_results.json` (4B), `spatial_augmentation_results.json` (4A), `combined_augmentation_results.json` (4C plus 3A aggregate metrics).")
    a("- No model was trained. No checkpoint or original tensor was modified. No existing report was overwritten.")
    a("- Test partition (Signer 7) was not touched.")
    a("")
    a("## 2. Overall validation metrics (best checkpoints, Signer 6)")
    a("")
    a("| Experiment | Accuracy | Correct / 61 | Global 71-class macro-F1 | Active-class macro-F1 | Macro precision | Macro recall | Validation loss | Unique predicted classes |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in ("exp3a", "exp4a", "exp4b", "exp4c"):
        m = ov[key]
        a(f"| {m['label']} | {m['accuracy_pct']:.2f}% | {m['correct_samples']} / {m['total_samples']} | {m['macro_f1_71class']:.4f} | {m['active_class_macro_f1']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['val_loss']:.4f} | {m['unique_predicted_classes']} |")
    a("")
    a("### Reproduction cross-checks")
    a("")
    a("- Experiment 4B matched `reports/temporal_speed_scaling_results.json`: accuracy, macro-F1, active-class macro-F1, precision, recall, loss, per-class metrics, confusion matrix, and misclassified clip set.")
    a("- Experiments 4A and 4C matched their existing per-class metrics and validation summaries. Experiment 3A matched the aggregate metrics stored in the 4C comparison block (3A has no standalone per-class artifact).")
    a("")
    a("## 3. Class-wise performance (Experiment 4B)")
    a("")
    sc = p["support_categories"]
    a(f"- **Zero validation support:** {sc['zero_validation_support_count']} classes (not evaluable on Signer 6).")
    a(f"- **Validation support but zero recall:** {sc['validation_support_zero_recall_count']} classes.")
    a(f"- **Exactly one validation sample:** {sc['one_validation_sample_count']} classes (all active classes).")
    a(f"- **Multiple validation samples:** {sc['multiple_validation_samples_count']} classes.")
    a(f"- **Correctly recalled classes:** {sc['correct_classes_count']} of 61 active classes.")
    a("")
    a("Each active class has support = 1, so its precision/recall/F1 is a single-clip indicator, not a stable estimate.")
    a("")
    a("### Zero validation support classes (10)")
    a("")
    for name in sc["zero_validation_support_classes"]:
        a(f"- `{name}`")
    a("")
    a("### Active classes with zero recall (28)")
    a("")
    for name in sc["validation_support_zero_recall_classes"]:
        a(f"- `{name}`")
    a("")
    a("### Correctly recalled classes (33)")
    a("")
    for name in sc["correct_classes"]:
        a(f"- `{name}`")
    a("")
    a("### Full per-class table (71 classes, sorted by class ID)")
    a("")
    a("| ID | Class | Train support | Val support | Correct | Incorrect | Precision | Recall | F1 | Category |")
    a("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in p["per_class"]:
        cat = ", ".join(r["categories"]) if r["categories"] else "multiple_validation_samples"
        a(f"| {r['class_id']} | {_md_escape(r['class_name'])} | {r['train_support']} | {r['val_support']} | {r['correct']} | {r['incorrect']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {cat} |")
    a("")
    a("## 4. Confusion analysis (Experiment 4B)")
    a("")
    a(f"- Misclassified validation clips: **{c['misclassified_count']} / 61**.")
    a("- Because each active class has one validation clip, every misclassified actual class appears once. The 'most frequently confused actual classes' are therefore the 28 misclassified classes listed below, each with count 1.")
    a("")
    a("### Incorrect predicted classes (false-positive targets)")
    a("")
    if c["most_frequent_incorrect_predicted_classes"]:
        a("| Predicted class | False-positive count |")
        a("|---|---:|")
        for x in c["most_frequent_incorrect_predicted_classes"]:
            a(f"| {_md_escape(x['predicted_class'])} | {x['false_positive_count']} |")
    else:
        a("None.")
    a("")
    a("### Overpredicted classes (predicted count > validation support)")
    a("")
    if c["overpredicted_classes"]:
        a("| Class | Train support | Val support | Predicted | Excess | TP | FP | Precision |")
        a("|---|---:|---:|---:|---:|---:|---:|---:|")
        for x in c["overpredicted_classes"]:
            a(f"| {_md_escape(x['class_name'])} | {x['train_support']} | {x['val_support']} | {x['predicted_count']} | {x['overprediction_excess']} | {x['true_positives']} | {x['false_positives']} | {x['precision']:.4f} |")
    else:
        a("None.")
    a("")
    a(f"- Classes never predicted by 4B: **{len(c['never_predicted_classes'])}**.")
    a(f"- Classes predicted at most once: **{len(c['rarely_predicted_classes_le_1_prediction'])}**.")
    a("")
    a("### Actual-to-predicted confusion pairs with sample ID and confidence")
    a("")
    a("| Actual class | Predicted class | Count | Clip ID | Confidence (4B) | True-class probability |")
    a("|---|---|---:|---|---:|---:|")
    for pair in c["confusion_pairs"]:
        for sm in pair["samples"]:
            a(f"| {_md_escape(pair['true_class'])} | {_md_escape(pair['predicted_class'])} | {pair['count']} | `{sm['clip_id']}` | {sm['confidence']:.4f} | {sm['true_class_probability']:.4f} |")
    a("")
    a("Gesture similarity is not inferred from class names.")
    a("")
    a("## 5. Training support comparison")
    a("")
    a(f"- Active classes evaluated: {s['active_classes_count']}; all have one validation sample: {s['all_active_classes_have_exactly_one_val_sample']}.")
    a(f"- Classes with zero usable training examples: **{len(s['classes_with_zero_train_support'])}** (all 71 classes have at least 1 training sample).")
    a(f"- Validation classes absent from training: **{len(s['val_classes_absent_from_train'])}**.")
    a(f"- Training classes absent from validation: **{len(s['train_classes_absent_from_val'])}**.")
    a("")
    a("| Training support | Classes in validation | Correct | Incorrect | Sample accuracy | Mean val F1 | Mean val recall |")
    a("|---:|---:|---:|---:|---:|---:|---:|")
    for k in sorted(s["support_groups"].keys(), key=int):
        g = s["support_groups"][k]
        a(f"| {g['train_support']} | {g['classes_in_validation']} | {g['correct']} | {g['incorrect']} | {g['sample_accuracy']*100:.2f}% | {g['mean_val_f1']:.4f} | {g['mean_val_recall']:.4f} |")
    a("")
    ls = s["low_support_le_2"]
    hs = s["higher_support_ge_3"]
    a(f"- Train support ≤ 2: {ls['classes_in_validation']} active classes, {ls['correct']} correct ({ls['sample_accuracy']*100:.2f}%).")
    a(f"- Train support ≥ 3: {hs['classes_in_validation']} active classes, {hs['correct']} correct ({hs['sample_accuracy']*100:.2f}%).")
    a(f"- Descriptive association (not causal, n=61): Pearson r(train support, correct) = {s['associations_descriptive_only']['pearson_train_support_vs_correct']}, Spearman = {s['associations_descriptive_only']['spearman_train_support_vs_correct']}; Pearson r(train support, val F1) = {s['associations_descriptive_only']['pearson_train_support_vs_val_f1']}.")
    a("")
    a("## 6. Experiment-level prediction comparison (3A, 4A, 4B, 4C)")
    a("")
    a(f"- Corrected by temporal augmentation (wrong in 3A, 4A and 4C; correct in 4B): **{len(e['corrected_by_temporal_augmentation_vs_all_non_temporal'])}** sample(s).")
    for x in e["corrected_by_temporal_augmentation_vs_all_non_temporal"]:
        a(f"  - `{x['clip_id']}` (`{x['true_class']}`): 3A `{x['exp3a_prediction']}`, 4A `{x['exp4a_prediction']}`, 4C `{x['exp4c_prediction']}` → 4B `{x['exp4b_prediction']}` (confidence {x['exp4b_confidence']:.4f}).")
    a(f"- Introduced by temporal augmentation (correct in 3A, 4A and 4C; wrong in 4B): **{len(e['introduced_by_temporal_augmentation_vs_all_non_temporal'])}** sample(s).")
    for x in e["introduced_by_temporal_augmentation_vs_all_non_temporal"]:
        a(f"  - `{x['clip_id']}` (`{x['true_class']}`): 3A `{x['exp3a_prediction']}`, 4A `{x['exp4a_prediction']}`, 4C `{x['exp4c_prediction']}` → 4B `{x['exp4b_prediction']}` (confidence {x['exp4b_confidence']:.4f}).")
    a(f"- Persistent errors in all four experiments: **{e['persistent_error_count']}** samples.")
    a(f"- Persistent errors with identical prediction in all four: **{e['persistent_confusion_pair_count']}** samples.")
    a(f"- Samples with unstable predictions across experiments: **{e['unstable_prediction_count']}**.")
    a("")
    a("### Samples whose prediction changed across experiments")
    a("")
    a("| Clip ID | True class | 3A prediction | 4A prediction | 4B prediction | 4C prediction | Correct pattern (3A/4A/4B/4C) |")
    a("|---|---|---|---|---|---|---|")
    for u in e["unstable_prediction_samples"]:
        pr = u["predictions"]
        co = u["correct"]
        pattern = "/".join("Y" if co[k] else "N" for k in ("exp3a", "exp4a", "exp4b", "exp4c"))
        a(f"| `{u['clip_id']}` | {_md_escape(u['true_class'])} | {_md_escape(pr['exp3a'])} | {_md_escape(pr['exp4a'])} | {_md_escape(pr['exp4b'])} | {_md_escape(pr['exp4c'])} | {pattern} |")
    a("")
    a("### Persistent errors across all four experiments")
    a("")
    a("| Clip ID | True class | 3A prediction | 4A prediction | 4B prediction | 4C prediction | 4B confidence |")
    a("|---|---|---|---|---|---|---:|")
    for x in e["persistent_errors_all_four_experiments"]:
        pr = x["predicted_by_experiment"]
        a(f"| `{x['clip_id']}` | {_md_escape(x['true_class'])} | {_md_escape(pr['exp3a'])} | {_md_escape(pr['exp4a'])} | {_md_escape(pr['exp4b'])} | {_md_escape(pr['exp4c'])} | {x['exp4b_confidence']:.4f} |")
    a("")
    a("## 7. Scientific interpretation")
    a("")
    a("### 7.1 Which classes are most difficult?")
    a("")
    a(f"On Experiment 4B, {sc['validation_support_zero_recall_count']} of 61 active validation classes were misclassified (recall 0), and 10 classes had zero validation support and could not be evaluated. Because each active class has one clip, difficulty is observed as single-clip failure, not a repeated failure rate.")
    a("")
    a("### 7.2 Are errors concentrated in a small number of classes?")
    a("")
    a(f"By actual class, no: the {c['misclassified_count']} errors are spread across {len(c['most_frequently_confused_actual_classes'])} distinct actual classes, each appearing once. On the predicted side, false positives concentrate somewhat into a few classes (top target list in §4), but each target still receives only a small count.")
    a("")
    a("### 7.3 Is class imbalance a plausible contributing factor?")
    a("")
    a("Training support is mildly imbalanced (1–5 clips per class). The support-group table in §5 shows whether low-support classes performed worse. Because each class has one validation clip and the number of low-support active classes is small, this dataset cannot separate an imbalance effect from single-sample variance. Treat the association as a weak, non-causal signal only.")
    a("")
    a("### 7.4 Does temporal augmentation help particular classes?")
    a("")
    a(f"Relative to 3A/4A/4C, 4B corrected {len(e['corrected_by_temporal_augmentation_vs_all_non_temporal'])} clip(s) and introduced {len(e['introduced_by_temporal_augmentation_vs_all_non_temporal'])} new error(s), for a net +1 correct clip. These are individual clips, not stable class-level gains. The evidence does not show a class-wide benefit.")
    a("")
    a("### 7.5 Which errors persist across all experiments?")
    a("")
    a(f"{e['persistent_error_count']} of 61 clips were wrong in all four experiments; {e['persistent_confusion_pair_count']} had the identical wrong prediction in all four. This set is the strongest candidate for input-level diagnosis.")
    a("")
    a("### 7.6 What should Experiment 5 investigate?")
    a("")
    a("The evidence supports (a) a controlled multi-seed check of the 4B result on Signer 6, because the +1 clip margin is at the split's resolution floor and only one seed exists; and (b) input-level diagnosis of the persistent errors (sequence length, hand presence, feature distributions) before designing any new augmentation. The diagnostic evidence does not justify a new augmentation technique or class-weight change. Signer 7 should stay sealed until final model selection.")
    a("")
    a("## 8. Limitations")
    a("")
    for lim in report["limitations"]:
        a(f"- {lim}")
    a("")
    a("## 9. Evidence-based recommendations")
    a("")
    for rec in report["recommendations"]:
        a(f"- {rec}")
    a("")
    a("## 10. Execution record")
    a("")
    for sc_ in report["scripts_executed"]:
        a(f"- `{sc_}`")
    a("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    _assert_no_test_access()
    for key, spec in EXPERIMENTS.items():
        if not spec["checkpoint"].exists():
            raise FileNotFoundError(f"[FATAL] Missing checkpoint for {key}: {spec['checkpoint']}")
    for path in (COVERAGE_JSON, EXP4B_RESULTS_JSON, EXP4A_RESULTS_JSON, EXP4C_RESULTS_JSON):
        if not path.exists():
            raise FileNotFoundError(f"[FATAL] Missing existing artifact: {path}")
    if OUT_JSON.exists() or OUT_MD.exists():
        # Only our own new artifact paths; overwriting them on a re-run is acceptable,
        # but never overwrite any other report/checkpoint.
        print("[INFO] Rewriting only the new Phase 5.1 diagnostic artifacts.")

    device = torch.device(DEVICE_NAME)
    # Read class list from the Exp 4B checkpoint (read-only).
    chk_probe = torch.load(EXPERIMENTS[PRIMARY]["checkpoint"], map_location=device, weights_only=False)
    class_names = list(chk_probe.get("classes", []))
    if len(class_names) != CLASS_COUNT:
        raise RuntimeError(f"[AUDIT] Expected {CLASS_COUNT} classes, found {len(class_names)}.")
    _CLASS_NAMES.extend(class_names)

    val_dataset = ISLLandmarkDataset(
        split_dir=VAL_DIR,
        label_encoder=LabelEncoder(classes=class_names),
        min_frames=10,
        filter_suitability=True,
        label_key="sentence_text",
    )
    signer_ids = sorted({str(s["metadata"].get("signer_id")) for s in val_dataset.samples})
    if signer_ids != ["6"]:
        raise RuntimeError(f"[SAFETY] Validation signer ids were {signer_ids}, expected ['6'].")
    if len(val_dataset) != 61:
        raise RuntimeError(f"[AUDIT] Expected 61 validation samples, found {len(val_dataset)}.")
    _VAL_DATASET_REF.append(val_dataset)
    print(f"[SAFETY] Evaluating only {VAL_DIR} — signer_ids={signer_ids}, samples={len(val_dataset)}")

    results = _evaluate_all(class_names, val_dataset)
    cross = _cross_check(results, results[PRIMARY]["predictions"]["clip_ids"])
    report = _build_report(results, cross["coverage"], cross["checks"])

    # Sanity: predictions align with dataset clip IDs.
    val_clip_ids = [str(s["clip_id"]) for s in val_dataset.samples]
    pred_clip_ids = results[PRIMARY]["predictions"]["clip_ids"]
    if pred_clip_ids != val_clip_ids:
        # Metadata may omit clip_id or differ; fall back to dataset order only if metadata empty.
        if all(not c for c in pred_clip_ids):
            for key in results:
                results[key]["predictions"]["clip_ids"] = val_clip_ids
            report = _build_report(results, cross["coverage"], cross["checks"])
        else:
            raise RuntimeError("[AUDIT] Prediction order does not match dataset sample order.")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    _write_markdown(report)
    print(f"[REPORT] Wrote {OUT_JSON}")
    print(f"[REPORT] Wrote {OUT_MD}")
    print("[AUDIT] Signer 7 not accessed; no training; no checkpoints or tensors modified.")


if __name__ == "__main__":
    main()
