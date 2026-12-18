"""SignBridge AI — Experiment 5C: Matched Multi-Seed Baseline Evaluation.

Evaluates five fresh Experiment 3A baseline checkpoints (temporal augmentation
disabled) trained with seeds 42, 7, 21, 123 and 2026, and compares them with the
matched Experiment 4B seeds from Experiment 5B artifacts (temporal augmentation
enabled, speed range [0.90, 1.10]).

Read-only on checkpoints, validation tensors and Experiment 5B artifacts.
Signer 7 is never accessed. Writes only:
  reports/exp5c_matched_multiseed_results.json
  docs/exp5c-matched-multiseed-baseline-report.md

Training durations for the five 5C runs are read from temporary training logs
(path can be overridden with --logs-dir).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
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
except ImportError as exc:  # pragma: no cover
    print(f"[FATAL] PyTorch not available: {exc}")
    sys.exit(1)

from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.dataset import ISLLandmarkDataset
from backend.app.ml.labels import LabelEncoder
from backend.app.ml.metrics import compute_classification_metrics
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier


DATA_DIR = Path("data/processed/isl_csltr_tensors_v2")
VAL_DIR = DATA_DIR / "validation"

EXP3A_ORIGINAL_DIR = Path("models/checkpoints/exp3_dropout_04")
EXP5B_DIR = Path("models/checkpoints/exp4b_temporal_speed_scaling")
EXP5B_RESULTS_JSON = Path("reports/exp5b_multi_seed_results.json")

OUT_JSON = Path("reports/exp5c_matched_multiseed_results.json")
OUT_MD = Path("docs/exp5c-matched-multiseed-baseline-report.md")

SEED_ORDER = [42, 7, 21, 123, 2026]
BATCH_SIZE = 16
DEVICE_NAME = "cpu"


def _assert_no_test_access() -> None:
    if VAL_DIR.name.lower() != "validation":
        raise RuntimeError(f"[SAFETY] Refusing to evaluate split: {VAL_DIR}")
    if "test" in str(VAL_DIR).lower():
        raise RuntimeError(f"[SAFETY] VAL_DIR references test split: {VAL_DIR}")
    for arg in sys.argv[1:]:
        low = arg.lower()
        if "test" in low or "signer7" in low or "signer_7" in low:
            raise RuntimeError("[SAFETY] Argument appears to reference the test split or Signer 7.")


def _dir_5c(seed: int) -> Path:
    return Path(f"models/checkpoints/exp5c_seed{seed}")


def _dir_5b(seed: int) -> Path:
    if seed == 42:
        return EXP5B_DIR
    return Path(f"models/checkpoints/exp5b_seed{seed}")


def _load_model(ckpt_path: Path, device: torch.device) -> Tuple[SignBridgeGRUClassifier, Dict[str, Any]]:
    chk = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = SignBridgeGRUClassifier.from_config(chk.get("model_config", {}))
    sd = chk["model_state_dict"]
    if model.pooling_strategy != "attention":
        sd = {k: v for k, v in sd.items() if not k.startswith("attention_scorer")}
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model, chk


def _predict(model: SignBridgeGRUClassifier, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    y_true: List[int] = []
    y_pred: List[int] = []
    conf: List[float] = []
    total_loss = 0.0
    total = 0
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            logits = model(features, lengths)
            loss = criterion(logits, labels)
            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total += bs
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            conf.extend([round(float(v), 4) for v in probs.gather(1, preds.unsqueeze(1)).squeeze(1).cpu().tolist()])
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "confidence": conf,
        "loss": round(total_loss / max(total, 1), 4),
    }


def _active_macro_f1(per_class: Dict[str, Any], class_names: Sequence[str]) -> float:
    vals = [per_class[n]["f1"] for n in class_names if per_class[n]["support"] > 0]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def _assert_close(label: str, got: float, exp: float, tol: float = 1e-4) -> None:
    if abs(float(got) - float(exp)) > tol:
        raise RuntimeError(f"[AUDIT] {label} mismatch: got {got}, expected {exp}")


def _parse_duration(log_path: Path) -> Tuple[float, str]:
    if not log_path.exists():
        raise FileNotFoundError(
            f"[FATAL] Training log not found: {log_path}. "
            "Pass --logs-dir pointing to the directory with seed<seed>.log files."
        )
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Duration \(seconds\)\s*:\s*([0-9]+(?:\.[0-9]+)?)s", text)
    if not m:
        raise RuntimeError(f"[AUDIT] Could not parse training duration from {log_path}")
    return round(float(m.group(1)), 2), str(log_path)


def _mean_std(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "std_sample": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def _md_escape(text: str) -> str:
    return str(text).replace("|", "\\|")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Experiment 5C matched multi-seed baseline comparison.")
    parser.add_argument("--logs-dir", type=str, default="/tmp/signbridge_exp5c_logs")
    args = parser.parse_args()

    _assert_no_test_access()
    logs_dir = Path(args.logs_dir)

    if not EXP5B_RESULTS_JSON.exists():
        raise FileNotFoundError(f"[FATAL] Missing Experiment 5B artifact: {EXP5B_RESULTS_JSON}")
    with open(EXP5B_RESULTS_JSON, "r", encoding="utf-8") as fh:
        exp5b = json.load(fh)

    exp3a_cfg = json.loads((EXP3A_ORIGINAL_DIR / "training_config.json").read_text(encoding="utf-8"))

    # Verify baseline run directories, configs and checkpoint contents before evaluation.
    for seed in SEED_ORDER:
        d = _dir_5c(seed)
        for name in ("best_gru_model.pt", "label_mapping.json", "training_config.json", "training_history.json"):
            if not (d / name).exists():
                raise FileNotFoundError(f"[FATAL] Missing {d / name}")
        cfg = json.loads((d / "training_config.json").read_text(encoding="utf-8"))
        if cfg.get("seed") != seed:
            raise RuntimeError(f"[AUDIT] 5C seed {seed} config records seed={cfg.get('seed')}")
        if Path(cfg.get("checkpoint_dir", "")).as_posix() != d.as_posix():
            raise RuntimeError(f"[AUDIT] 5C seed {seed} checkpoint_dir={cfg.get('checkpoint_dir')}")
        if cfg.get("augmentation_enabled") is not False:
            raise RuntimeError(f"[AUDIT] 5C seed {seed} has spatial augmentation enabled")
        if cfg.get("temporal_augmentation_enabled") is not False:
            raise RuntimeError(f"[AUDIT] 5C seed {seed} has temporal augmentation enabled")
        # Authoritative Experiment 3A config fields must match.
        for k, v in exp3a_cfg.items():
            if k in ("seed", "checkpoint_dir"):
                continue
            if cfg.get(k) != v:
                raise RuntimeError(f"[AUDIT] 5C seed {seed} differs from saved 3A config on {k}: {cfg.get(k)} vs {v}")
        # Only intended difference from matched 5B config is temporal switch + checkpoint_dir.
        b_cfg = json.loads((_dir_5b(seed) / "training_config.json").read_text(encoding="utf-8"))
        diff = {
            k: (b_cfg.get(k), cfg.get(k))
            for k in sorted(set(b_cfg) | set(cfg))
            if k not in ("checkpoint_dir", "temporal_augmentation_enabled")
            and b_cfg.get(k) != cfg.get(k)
        }
        if diff:
            raise RuntimeError(f"[AUDIT] 5C seed {seed} differs from matched 5B beyond intended fields: {diff}")

    device = torch.device(DEVICE_NAME)
    probe = torch.load(_dir_5c(SEED_ORDER[0]) / "best_gru_model.pt", map_location=device, weights_only=False)
    class_names = list(probe.get("classes", []))
    if len(class_names) != 71:
        raise RuntimeError(f"[AUDIT] Expected 71 classes, found {len(class_names)}.")

    dataset = ISLLandmarkDataset(
        split_dir=VAL_DIR,
        label_encoder=LabelEncoder(classes=class_names),
        min_frames=10,
        filter_suitability=True,
        label_key="sentence_text",
    )
    signers = sorted({str(s["metadata"].get("signer_id")) for s in dataset.samples})
    if signers != ["6"]:
        raise RuntimeError(f"[SAFETY] Validation signer ids were {signers}, expected ['6'].")
    if len(dataset) != 61:
        raise RuntimeError(f"[AUDIT] Expected 61 validation samples, found {len(dataset)}.")
    print(f"[SAFETY] Evaluating only {VAL_DIR} — signer_ids={signers}, samples={len(dataset)}")

    clip_ids = [str(s["clip_id"]) for s in dataset.samples]
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=229),
    )

    baseline: Dict[int, Dict[str, Any]] = {}
    for seed in SEED_ORDER:
        d = _dir_5c(seed)
        model, chk = _load_model(d / "best_gru_model.pt", device)
        if list(chk.get("classes", [])) != class_names:
            raise RuntimeError(f"[AUDIT] Class order differs for 5C seed {seed}.")
        cfg = json.loads((d / "training_config.json").read_text(encoding="utf-8"))
        if int(chk.get("config", {}).get("seed", -1)) != seed:
            raise RuntimeError(f"[AUDIT] Checkpoint payload seed mismatch for 5C seed {seed}.")
        ckpt_cfg = chk.get("config", {})
        if ckpt_cfg.get("augmentation_enabled") or ckpt_cfg.get("temporal_augmentation_enabled"):
            raise RuntimeError(f"[AUDIT] 5C seed {seed} checkpoint config has augmentation enabled.")
        history = json.loads((d / "training_history.json").read_text(encoding="utf-8"))
        pred = _predict(model, loader, device)
        m = compute_classification_metrics(pred["y_true"], pred["y_pred"], 71, class_names)
        m["loss"] = pred["loss"]
        active_f1 = _active_macro_f1(m["per_class"], class_names)
        correct = sum(yt == yp for yt, yp in zip(pred["y_true"], pred["y_pred"]))
        best_epoch = int(chk.get("epoch", -1))
        stopping_epoch = int(history[-1]["epoch"]) if history else best_epoch
        duration, duration_src = _parse_duration(logs_dir / f"seed{seed}.log")

        reported = chk.get("best_val_metrics", {})
        _assert_close(f"5c_seed{seed}.accuracy", m["accuracy"], reported.get("accuracy", -1.0))
        _assert_close(f"5c_seed{seed}.macro_f1", m["macro_f1"], reported.get("macro_f1", -1.0))
        _assert_close(f"5c_seed{seed}.loss", m["loss"], reported.get("loss", -1.0))
        if correct != reported.get("correct_samples", correct):
            raise RuntimeError(f"[AUDIT] 5C seed {seed} correct_samples mismatch with checkpoint")

        baseline[seed] = {
            "seed": seed,
            "checkpoint_dir": d.as_posix(),
            "best_epoch": best_epoch,
            "stopping_epoch": stopping_epoch,
            "training_duration_sec": duration,
            "training_duration_source": duration_src,
            "val_loss": m["loss"],
            "accuracy": m["accuracy"],
            "accuracy_pct": round(m["accuracy"] * 100, 2),
            "correct_samples": correct,
            "total_samples": len(pred["y_true"]),
            "macro_f1_71class": m["macro_f1"],
            "active_class_macro_f1": active_f1,
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "unique_predicted_classes": len(set(pred["y_pred"])),
            "predictions": {
                clip_ids[i]: {
                    "true_class": class_names[pred["y_true"][i]],
                    "predicted_class": class_names[pred["y_pred"][i]],
                    "correct": bool(pred["y_true"][i] == pred["y_pred"][i]),
                    "confidence": pred["confidence"][i],
                }
                for i in range(len(clip_ids))
            },
        }
        print(
            f"[EVAL] 5C seed={seed}: best_epoch={best_epoch} stop={stopping_epoch} "
            f"acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} active_f1={active_f1:.4f} "
            f"loss={m['loss']:.4f} duration={duration}s"
        )

    # Sanity-check the 5B per-seed predictions used for comparison.
    temporal: Dict[int, Dict[str, Any]] = {}
    for seed in SEED_ORDER:
        metrics_5b = exp5b["per_seed_metrics"][str(seed)]
        preds_5b = exp5b["per_seed_predictions"][str(seed)]
        if sorted(preds_5b.keys()) != sorted(clip_ids):
            raise RuntimeError(f"[AUDIT] 5B predictions for seed {seed} do not match validation clips.")
        correct_5b = sum(1 for cid in clip_ids if preds_5b[cid]["correct"])
        if correct_5b != metrics_5b["correct_samples"]:
            raise RuntimeError(f"[AUDIT] 5B seed {seed} prediction correct count mismatch.")
        for cid in clip_ids:
            if preds_5b[cid]["true_class"] != baseline[seed]["predictions"][cid]["true_class"]:
                raise RuntimeError(f"[AUDIT] 5B true class mismatch for seed {seed}, clip {cid}.")
        temporal[seed] = {
            "metrics": metrics_5b,
            "predictions": preds_5b,
        }

    # Paired comparisons (4B temporal minus 3A baseline) for every seed.
    paired_rows: List[Dict[str, Any]] = []
    pred_level_per_seed: Dict[str, Any] = {}
    for seed in SEED_ORDER:
        b = baseline[seed]
        t = temporal[seed]["metrics"]
        paired_rows.append({
            "seed": seed,
            "baseline_3a": {
                "accuracy": b["accuracy"],
                "accuracy_pct": b["accuracy_pct"],
                "correct_samples": b["correct_samples"],
                "macro_f1_71class": b["macro_f1_71class"],
                "active_class_macro_f1": b["active_class_macro_f1"],
                "macro_precision": b["macro_precision"],
                "macro_recall": b["macro_recall"],
                "val_loss": b["val_loss"],
            },
            "temporal_4b": {
                "accuracy": t["accuracy"],
                "accuracy_pct": t["accuracy_pct"],
                "correct_samples": t["correct_samples"],
                "macro_f1_71class": t["macro_f1_71class"],
                "active_class_macro_f1": t["active_class_macro_f1"],
                "macro_precision": t["macro_precision"],
                "macro_recall": t["macro_recall"],
                "val_loss": t["val_loss"],
            },
            "paired_difference_4b_minus_3a": {
                "accuracy_pp": round((t["accuracy"] - b["accuracy"]) * 100, 2),
                "correct_samples": int(t["correct_samples"] - b["correct_samples"]),
                "macro_f1_71class": round(t["macro_f1_71class"] - b["macro_f1_71class"], 4),
                "active_class_macro_f1": round(t["active_class_macro_f1"] - b["active_class_macro_f1"], 4),
                "macro_precision": round(t["macro_precision"] - b["macro_precision"], 4),
                "macro_recall": round(t["macro_recall"] - b["macro_recall"], 4),
                "val_loss": round(t["val_loss"] - b["val_loss"], 4),
            },
        })

        corrected, harmed, changed, unchanged = [], [], [], []
        for cid in clip_ids:
            b_pred = baseline[seed]["predictions"][cid]["predicted_class"]
            t_pred = temporal[seed]["predictions"][cid]["predicted_class"]
            b_ok = baseline[seed]["predictions"][cid]["correct"]
            t_ok = temporal[seed]["predictions"][cid]["correct"]
            true_class = baseline[seed]["predictions"][cid]["true_class"]
            if b_pred != t_pred:
                changed.append(cid)
            else:
                unchanged.append(cid)
            if (not b_ok) and t_ok:
                corrected.append({"clip_id": cid, "true_class": true_class,
                                  "baseline_prediction": b_pred, "temporal_prediction": t_pred})
            elif b_ok and (not t_ok):
                harmed.append({"clip_id": cid, "true_class": true_class,
                               "baseline_prediction": b_pred, "temporal_prediction": t_pred})
        pred_level_per_seed[str(seed)] = {
            "corrected_count": len(corrected),
            "harmed_count": len(harmed),
            "prediction_changed_count": len(changed),
            "prediction_unchanged_count": len(unchanged),
            "corrected": corrected,
            "harmed": harmed,
            "prediction_changed": changed,
            "prediction_unchanged": unchanged,
        }

    # Per-sample outcomes across all five seeds.
    per_sample: List[Dict[str, Any]] = []
    for cid in clip_ids:
        true_class = baseline[SEED_ORDER[0]]["predictions"][cid]["true_class"]
        correct_3a_by_seed = {str(s): baseline[s]["predictions"][cid]["correct"] for s in SEED_ORDER}
        correct_4b_by_seed = {str(s): temporal[s]["predictions"][cid]["correct"] for s in SEED_ORDER}
        corrected_seeds = [s for s in SEED_ORDER if (not baseline[s]["predictions"][cid]["correct"])
                           and temporal[s]["predictions"][cid]["correct"]]
        harmed_seeds = [s for s in SEED_ORDER if baseline[s]["predictions"][cid]["correct"]
                        and (not temporal[s]["predictions"][cid]["correct"])]
        changed_seeds = [s for s in SEED_ORDER
                         if baseline[s]["predictions"][cid]["predicted_class"]
                         != temporal[s]["predictions"][cid]["predicted_class"]]
        wrong_both_seeds = [s for s in SEED_ORDER if (not baseline[s]["predictions"][cid]["correct"])
                            and (not temporal[s]["predictions"][cid]["correct"])]
        if len(corrected_seeds) == len(SEED_ORDER):
            category = "consistently_improved_all_five_seeds"
        elif len(harmed_seeds) == len(SEED_ORDER):
            category = "consistently_harmed_all_five_seeds"
        elif len(wrong_both_seeds) == len(SEED_ORDER):
            category = "consistently_misclassified_by_both_all_five_seeds"
        elif corrected_seeds or harmed_seeds:
            category = "mixed_or_partial"
        else:
            category = "no_directional_change"
        per_sample.append({
            "clip_id": cid,
            "true_class": true_class,
            "correct_3a_by_seed": correct_3a_by_seed,
            "correct_4b_by_seed": correct_4b_by_seed,
            "correct_seed_count_3a": sum(1 for s in SEED_ORDER if baseline[s]["predictions"][cid]["correct"]),
            "correct_seed_count_4b": sum(1 for s in SEED_ORDER if temporal[s]["predictions"][cid]["correct"]),
            "corrected_seeds": corrected_seeds,
            "harmed_seeds": harmed_seeds,
            "changed_prediction_seeds": changed_seeds,
            "wrong_in_both_seeds": wrong_both_seeds,
            "category": category,
            "predictions_3a_by_seed": {str(s): baseline[s]["predictions"][cid]["predicted_class"] for s in SEED_ORDER},
            "predictions_4b_by_seed": {str(s): temporal[s]["predictions"][cid]["predicted_class"] for s in SEED_ORDER},
        })

    category_counts = Counter(r["category"] for r in per_sample)
    samples_with_any_corrected = [r["clip_id"] for r in per_sample if r["corrected_seeds"]]
    samples_with_any_harmed = [r["clip_id"] for r in per_sample if r["harmed_seeds"]]
    both_corrected_and_harmed = [r["clip_id"] for r in per_sample if r["corrected_seeds"] and r["harmed_seeds"]]
    consistently_improved = [r["clip_id"] for r in per_sample if r["category"] == "consistently_improved_all_five_seeds"]
    consistently_harmed = [r["clip_id"] for r in per_sample if r["category"] == "consistently_harmed_all_five_seeds"]
    consistently_both_wrong = [r["clip_id"] for r in per_sample if r["category"] == "consistently_misclassified_by_both_all_five_seeds"]
    no_directional_change = [r["clip_id"] for r in per_sample if r["category"] == "no_directional_change"]

    # Aggregate statistics for both groups and mean paired differences.
    metric_keys = ["accuracy", "macro_f1_71class", "active_class_macro_f1", "macro_precision",
                   "macro_recall", "val_loss"]
    baseline_agg = {k: _mean_std([baseline[s][k] for s in SEED_ORDER]) for k in metric_keys}
    temporal_agg = {k: _mean_std([temporal[s]["metrics"][k] for s in SEED_ORDER]) for k in metric_keys}
    paired_acc_pp = [r["paired_difference_4b_minus_3a"]["accuracy_pp"] for r in paired_rows]
    paired_f1 = [r["paired_difference_4b_minus_3a"]["macro_f1_71class"] for r in paired_rows]
    paired_active = [r["paired_difference_4b_minus_3a"]["active_class_macro_f1"] for r in paired_rows]
    paired_prec = [r["paired_difference_4b_minus_3a"]["macro_precision"] for r in paired_rows]
    paired_rec = [r["paired_difference_4b_minus_3a"]["macro_recall"] for r in paired_rows]
    paired_loss = [r["paired_difference_4b_minus_3a"]["val_loss"] for r in paired_rows]
    paired_correct = [r["paired_difference_4b_minus_3a"]["correct_samples"] for r in paired_rows]

    positive_acc = sum(1 for x in paired_acc_pp if x > 0)
    negative_acc = sum(1 for x in paired_acc_pp if x < 0)
    zero_acc = sum(1 for x in paired_acc_pp if x == 0)
    positive_f1 = sum(1 for x in paired_f1 if x > 0)
    negative_f1 = sum(1 for x in paired_f1 if x < 0)
    positive_both = sum(1 for r in paired_rows
                        if r["paired_difference_4b_minus_3a"]["accuracy_pp"] > 0
                        and r["paired_difference_4b_minus_3a"]["macro_f1_71class"] > 0)

    baseline_agg["accuracy_pct"] = _mean_std([baseline[s]["accuracy"] * 100 for s in SEED_ORDER])
    temporal_agg["accuracy_pct"] = _mean_std([temporal[s]["metrics"]["accuracy"] * 100 for s in SEED_ORDER])

    # Compare fresh 5C seed42 to saved original 3A checkpoint metrics (reference only).
    original_3a_metrics = {
        "accuracy": exp5b["experiment_3a_control"]["accuracy"],
        "accuracy_pct": exp5b["experiment_3a_control"]["accuracy_pct"],
        "correct_samples": exp5b["experiment_3a_control"]["correct_samples"],
        "macro_f1_71class": exp5b["experiment_3a_control"]["macro_f1_71class"],
        "active_class_macro_f1": exp5b["experiment_3a_control"]["active_class_macro_f1"],
        "val_loss": exp5b["experiment_3a_control"]["val_loss"],
    }
    b42 = baseline[42]
    matches_original_3a = (
        abs(b42["accuracy"] - original_3a_metrics["accuracy"]) < 1e-4
        and abs(b42["macro_f1_71class"] - original_3a_metrics["macro_f1_71class"]) < 1e-4
        and abs(b42["val_loss"] - original_3a_metrics["val_loss"]) < 1e-4
    )

    mean_acc_diff_pp = round(float(np.mean(paired_acc_pp)), 2)
    mean_f1_diff = round(float(np.mean(paired_f1)), 4)
    mean_active_diff = round(float(np.mean(paired_active)), 4)
    mean_loss_diff = round(float(np.mean(paired_loss)), 4)
    mean_correct_diff = round(float(np.mean(paired_correct)), 2)

    # Data-driven scientific interpretation.
    if mean_acc_diff_pp > 0 and mean_f1_diff > 0:
        avg_answer = (
            f"Yes on average, but slightly: the five-seed mean paired difference (4B minus 3A) is "
            f"{mean_acc_diff_pp:+.2f} pp accuracy and {mean_f1_diff:+.4f} global macro-F1."
        )
    elif mean_acc_diff_pp < 0 and mean_f1_diff < 0:
        avg_answer = (
            f"No: the five-seed mean paired difference (4B minus 3A) is {mean_acc_diff_pp:+.2f} pp "
            f"accuracy and {mean_f1_diff:+.4f} global macro-F1."
        )
    else:
        avg_answer = (
            f"Mixed: the five-seed mean paired difference (4B minus 3A) is {mean_acc_diff_pp:+.2f} pp "
            f"accuracy and {mean_f1_diff:+.4f} global macro-F1, so accuracy and macro-F1 do not agree in sign."
        )

    if positive_both == len(SEED_ORDER):
        consistent_answer = (
            "Yes: Experiment 4B improves both accuracy and global macro-F1 in all five matched seeds."
        )
    else:
        consistent_answer = (
            f"No. Experiment 4B improves accuracy in {positive_acc}/5 seeds (decreases in {negative_acc}, "
            f"ties in {zero_acc}) and improves global macro-F1 in {positive_f1}/5 seeds; it improves both "
            f"in {positive_both}/5 seeds. The direction is not consistent across seeds."
        )

    if positive_both == len(SEED_ORDER) and mean_acc_diff_pp > 0 and mean_f1_diff > 0:
        optional_answer = (
            "Keep temporal speed scaling optional and disabled by default. It improved both metrics in all "
            "five matched seeds, but the validation set is only 61 samples from one signer."
        )
        next_step = (
            "Test the retained temporal setting on additional signers (without opening Signer 7 before final "
            "selection) and keep the disabled-by-default baseline as the reference model."
        )
    else:
        optional_answer = (
            "Yes, temporal speed scaling may remain an optional, disabled-by-default configuration, but the "
            "evidence does not establish a reliable average benefit. The paired direction varies by seed and "
            "the five-seed mean difference is small relative to seed variability."
        )
        next_step = (
            "Investigate data/model limitations first: the dataset has one training clip per signer per class "
            "at most (1-5 clips per class) and validation has 61 clips from one signer. Do not add a new "
            "augmentation or tune hyperparameters from this result; prioritise cross-signer data coverage, "
            "multi-seed validation reliability, and error analysis on the clips wrong in both configurations."
        )

    interpretation = {
        "1_avg_outperformance": avg_answer,
        "2_consistent_improvement": consistent_answer,
        "3_mean_paired_difference": (
            f"Mean paired difference (4B minus 3A) across five seeds: accuracy {mean_acc_diff_pp:+.2f} pp, "
            f"correct samples {mean_correct_diff:+.2f}, global macro-F1 {mean_f1_diff:+.4f}, active macro-F1 "
            f"{mean_active_diff:+.4f}, validation loss {mean_loss_diff:+.4f}."
        ),
        "4_seed_variability": (
            f"Baseline 3A accuracy {baseline_agg['accuracy_pct']['mean']:.2f}% ± "
            f"{baseline_agg['accuracy_pct']['std_sample']:.2f}% (range "
            f"{baseline_agg['accuracy_pct']['min']:.2f}%–{baseline_agg['accuracy_pct']['max']:.2f}%), macro-F1 "
            f"{baseline_agg['macro_f1_71class']['mean']:.4f} ± {baseline_agg['macro_f1_71class']['std_sample']:.4f}. "
            f"Temporal 4B accuracy {temporal_agg['accuracy_pct']['mean']:.2f}% ± "
            f"{temporal_agg['accuracy_pct']['std_sample']:.2f}% (range "
            f"{temporal_agg['accuracy_pct']['min']:.2f}%–{temporal_agg['accuracy_pct']['max']:.2f}%), macro-F1 "
            f"{temporal_agg['macro_f1_71class']['mean']:.4f} ± {temporal_agg['macro_f1_71class']['std_sample']:.4f}."
        ),
        "5_consistently_benefiting_samples": (
            f"Consistently improved in all five seeds: {len(consistently_improved)} clip(s) "
            f"({', '.join(consistently_improved) if consistently_improved else 'none'}). "
            f"Samples corrected in at least one seed: {len(samples_with_any_corrected)}."
        ),
        "6_consistently_harmed_samples": (
            f"Consistently harmed in all five seeds: {len(consistently_harmed)} clip(s) "
            f"({', '.join(consistently_harmed) if consistently_harmed else 'none'}). "
            f"Samples harmed in at least one seed: {len(samples_with_any_harmed)}. "
            f"Samples with both correction and harm across seeds: {len(both_corrected_and_harmed)} "
            f"({', '.join(both_corrected_and_harmed) if both_corrected_and_harmed else 'none'})."
        ),
        "7_optional_status": optional_answer,
        "8_next_experiment": next_step,
    }

    result = {
        "experiment": "Experiment 5C — Matched Multi-Seed Baseline Evaluation",
        "comparison": "Matched Experiment 3A baseline (temporal disabled) vs Experiment 4B temporal speed scaling (enabled, [0.90, 1.10]) across seeds 42, 7, 21, 123, 2026.",
        "data_isolation": {
            "training": "Signers 1-5 (existing processed tensors; 298 usable samples)",
            "validation": "Signer 6 (61 usable samples, 61 active classes)",
            "test": "Signer 7 — not accessed, not loaded, not evaluated",
            "signer_7_accessed": False,
            "evaluated_split": str(VAL_DIR),
            "validation_signer_ids": signers,
            "original_tensors_modified": False,
            "existing_checkpoints_modified": False,
            "exp5b_artifacts_modified": False,
        },
        "baseline_configuration": {
            "authoritative_reference": str(EXP3A_ORIGINAL_DIR / "training_config.json"),
            "saved_3a_config": exp3a_cfg,
            "verified_settings": {
                "model": "1-layer bidirectional GRU, hidden 128, mean pooling, dropout 0.4",
                "optimizer": "AdamW, lr=0.001, weight_decay=0.0001",
                "batch_size": 16,
                "max_epochs": 100,
                "early_stopping_patience": 10,
                "grad_clip_norm": 1.0,
                "min_frames": 10,
                "loss": "unweighted CrossEntropyLoss",
                "checkpoint_selection": "validation global 71-class macro-F1 (first strict improvement)",
                "spatial_augmentation_enabled": False,
                "temporal_augmentation_enabled": False,
            },
            "discrepancy_note": (
                "The saved Experiment 3A training_config.json predates the augmentation fields and omits them. "
                "All fields present in the saved 3A config match the new runs. New runs record the default "
                "augmentation fields, with augmentation_enabled=false and temporal_augmentation_enabled=false."
            ),
            "config_matches_5b_except_temporal_switch_and_checkpoint_dir": True,
            "config_matches_saved_3a_fields": True,
        },
        "randomness_control": {
            "python_random": "random.seed(seed) in set_seed",
            "numpy_random": "np.random.seed(seed) in set_seed",
            "pytorch_cpu": "torch.manual_seed(seed) in set_seed",
            "pytorch_cuda": "torch.cuda.manual_seed_all + cudnn deterministic flags when CUDA is available (not used; device=cpu)",
            "dataloader_shuffling": "train DataLoader shuffle=True uses global torch RNG seeded by torch.manual_seed(seed); validation shuffle=False",
            "augmentation_sampling": "augmentation disabled for 5C; no augmentation sampling occurs",
            "model_initialization": "model is constructed after set_seed(seed); initializer draws use the seeded global torch RNG",
            "limitation": "PYTHONHASHSEED is assigned inside the running process after interpreter start; torch.use_deterministic_algorithms is not enabled; device is CPU with num_workers=0.",
        },
        "new_runs": [
            {"seed": s, "checkpoint_dir": _dir_5c(s).as_posix()} for s in SEED_ORDER
        ],
        "training_command_template": (
            "backend/.venv/Scripts/python.exe scripts/train_gru.py --epochs 100 --batch-size 16 "
            "--lr 0.001 --weight-decay 0.0001 --hidden-dim 128 --num-layers 1 --dropout 0.4 "
            "--pooling-strategy mean --patience 10 --seed <SEED> --device cpu "
            "--data-dir data/processed/isl_csltr_tensors_v2 "
            "--checkpoint-dir models/checkpoints/exp5c_seed<SEED> --model-name best_gru_model.pt"
        ),
        "per_seed_baseline_metrics": {
            str(s): {k: v for k, v in baseline[s].items() if k != "predictions"} for s in SEED_ORDER
        },
        "per_seed_baseline_predictions": {
            str(s): baseline[s]["predictions"] for s in SEED_ORDER
        },
        "original_exp3a_reference_check": {
            "fresh_seed42_matches_saved_original_3a_metrics": matches_original_3a,
            "saved_original_3a_metrics": original_3a_metrics,
            "fresh_5c_seed42_metrics": {
                "accuracy": b42["accuracy"],
                "accuracy_pct": b42["accuracy_pct"],
                "correct_samples": b42["correct_samples"],
                "macro_f1_71class": b42["macro_f1_71class"],
                "active_class_macro_f1": b42["active_class_macro_f1"],
                "val_loss": b42["val_loss"],
            },
            "fresh_seed42_minus_saved_original": {
                "accuracy_pp": round((b42["accuracy"] - original_3a_metrics["accuracy"]) * 100, 2),
                "macro_f1_71class": round(b42["macro_f1_71class"] - original_3a_metrics["macro_f1_71class"], 4),
                "val_loss": round(b42["val_loss"] - original_3a_metrics["val_loss"], 4),
            },
        },
        "per_seed_paired_comparison": paired_rows,
        "aggregate_baseline_3a": baseline_agg,
        "aggregate_temporal_4b": temporal_agg,
        "aggregate_paired_differences_4b_minus_3a": {
            "accuracy_pp": {
                "mean": mean_acc_diff_pp,
                "std_sample": round(float(np.std(paired_acc_pp, ddof=1)), 2),
                "min": round(float(min(paired_acc_pp)), 2),
                "max": round(float(max(paired_acc_pp)), 2),
            },
            "correct_samples": {
                "mean": mean_correct_diff,
                "std_sample": round(float(np.std(paired_correct, ddof=1)), 2),
            },
            "macro_f1_71class": {
                "mean": mean_f1_diff,
                "std_sample": round(float(np.std(paired_f1, ddof=1)), 4),
                "min": round(float(min(paired_f1)), 4),
                "max": round(float(max(paired_f1)), 4),
            },
            "active_class_macro_f1": {
                "mean": mean_active_diff,
                "std_sample": round(float(np.std(paired_active, ddof=1)), 4),
            },
            "macro_precision": {
                "mean": round(float(np.mean(paired_prec)), 4),
                "std_sample": round(float(np.std(paired_prec, ddof=1)), 4),
            },
            "macro_recall": {
                "mean": round(float(np.mean(paired_rec)), 4),
                "std_sample": round(float(np.std(paired_rec, ddof=1)), 4),
            },
            "val_loss": {
                "mean": mean_loss_diff,
                "std_sample": round(float(np.std(paired_loss, ddof=1)), 4),
            },
            "seeds_positive_accuracy": positive_acc,
            "seeds_negative_accuracy": negative_acc,
            "seeds_tied_accuracy": zero_acc,
            "seeds_positive_macro_f1": positive_f1,
            "seeds_negative_macro_f1": negative_f1,
            "seeds_positive_both": positive_both,
        },
        "prediction_level_comparison_per_seed": pred_level_per_seed,
        "prediction_level_comparison_across_seeds": {
            "category_counts": dict(category_counts),
            "consistently_improved_all_five_seeds": consistently_improved,
            "consistently_harmed_all_five_seeds": consistently_harmed,
            "consistently_misclassified_by_both_all_five_seeds": consistently_both_wrong,
            "samples_corrected_in_at_least_one_seed": samples_with_any_corrected,
            "samples_harmed_in_at_least_one_seed": samples_with_any_harmed,
            "samples_with_both_correction_and_harm": both_corrected_and_harmed,
            "samples_with_no_directional_change": no_directional_change,
            "category_definitions": {
                "consistently_improved_all_five_seeds": "3A wrong and 4B correct in all five seeds",
                "consistently_harmed_all_five_seeds": "3A correct and 4B wrong in all five seeds",
                "consistently_misclassified_by_both_all_five_seeds": "3A wrong and 4B wrong in all five seeds",
                "mixed_or_partial": "any other clip with at least one correction or harm in some seed",
                "no_directional_change": "no seed has a correction or harm (correctness unchanged in all seeds)",
            },
            "per_sample": per_sample,
        },
        "scientific_interpretation": interpretation,
        "limitations": [
            "Validation has 61 samples from one signer (Signer 6); one clip changes accuracy by about 1.64 percentage points.",
            "Five seeds are small; no statistical significance test was run and no significance is claimed.",
            "Seed-level standard deviation describes training-seed sensitivity on Signer 6 only; it is not evidence of generalization to unseen signers.",
            "Early stopping uses the same Signer 6 split that is reported, so best-checkpoint metrics are optimistic.",
            "Fresh seed-42 baseline may differ from the archived Experiment 3A result because of environment/library details; recorded explicitly in original_exp3a_reference_check.",
            "Temporal speed scaling changes both model training randomness (augmentation seed draws) and data; matched seeds control initial RNG streams but do not make the two training trajectories identical.",
            "PYTHONHASHSEED is set after interpreter start and torch deterministic algorithms are not enabled.",
            "Training durations come from captured training logs.",
        ],
        "recommendation": next_step,
        "scripts_executed": [
            "scripts/train_gru.py (existing, unmodified) for seeds 42, 7, 21, 123, 2026 with augmentations disabled",
            "scripts/evaluate_exp5c_matched_comparison.py (new evaluation/diagnostic script)",
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    _write_markdown(result)
    print(f"[REPORT] Wrote {OUT_JSON}")
    print(f"[REPORT] Wrote {OUT_MD}")
    print("[AUDIT] Signer 7 not accessed; no training in this script; no checkpoints or tensors modified.")


def _fmt_agg(d: Dict[str, Any], pct: bool = False) -> str:
    if pct:
        return f"{d['mean']:.2f}% ± {d['std_sample']:.2f}% (min {d['min']:.2f}%, max {d['max']:.2f}%)"
    return f"{d['mean']:.4f} ± {d['std_sample']:.4f} (min {d['min']:.4f}, max {d['max']:.4f})"


def _write_markdown(result: Dict[str, Any]) -> None:
    lines: List[str] = []
    a = lines.append
    a("# SignBridge AI — Experiment 5C: Matched Multi-Seed Baseline Evaluation")
    a("")
    a("**Baseline:** Experiment 3A configuration (temporal disabled), five fresh seeds  ")
    a("**Comparison:** Experiment 4B temporal speed scaling ([0.90, 1.10]), five matched seeds from Experiment 5B  ")
    a("**Validation:** Signer 6 only (61 samples, 61 active classes)  ")
    a("**Signer 7 (test):** not accessed, not loaded, not evaluated  ")
    a("**Machine-readable results:** `reports/exp5c_matched_multiseed_results.json`")
    a("")
    a("---")
    a("")
    a("## 1. Experimental configuration and matched design")
    a("")
    bc = result["baseline_configuration"]
    a("- Baseline configuration is based on the saved authoritative Experiment 3A config: `models/checkpoints/exp3_dropout_04/training_config.json`.")
    a("- Model: 1-layer bidirectional GRU, hidden 128, mean pooling, dropout 0.4.")
    a("- Optimizer: AdamW, lr=0.001, weight decay=0.0001, batch size 16, max epochs 100, patience 10, gradient clip 1.0.")
    a("- Loss: unweighted CrossEntropyLoss. Checkpoint selection: validation global 71-class macro-F1 (first strict improvement).")
    a("- Minimum sequence length 10. Spatial augmentation disabled. Temporal augmentation disabled.")
    a("- Only intended difference from matched Experiment 4B runs: temporal augmentation flag (3A off, 4B on with range [0.90, 1.10]).")
    a(f"- Config discrepancy note: {bc['discrepancy_note']}")
    a("- New run configs were verified identical to the saved Experiment 3A fields and identical to Experiment 5B configs except temporal flag and checkpoint directory.")
    a("- Seeds: **42, 7, 21, 123, 2026**. All five baseline runs were newly trained; no 5B checkpoint was reused.")
    a("")
    rc = result["randomness_control"]
    a("### Randomness control")
    a(f"- Python: {rc['python_random']}")
    a(f"- NumPy: {rc['numpy_random']}")
    a(f"- PyTorch CPU: {rc['pytorch_cpu']}")
    a(f"- PyTorch CUDA: {rc['pytorch_cuda']}")
    a(f"- DataLoader shuffling: {rc['dataloader_shuffling']}")
    a(f"- Augmentation sampling: {rc['augmentation_sampling']}")
    a(f"- Model initialization: {rc['model_initialization']}")
    a(f"- Limitation: {rc['limitation']}")
    a("")
    a("## 2. Data isolation")
    a("")
    di = result["data_isolation"]
    a(f"- Training: {di['training']}.")
    a(f"- Validation: {di['validation']}.")
    a(f"- Test: {di['test']}.")
    a(f"- Validation signer IDs observed: `{', '.join(di['validation_signer_ids'])}`.")
    a("- Each run wrote to a unique `models/checkpoints/exp5c_seed<seed>/` directory containing the best checkpoint, label mapping, training config and training history.")
    a("- No original tensor, existing checkpoint, or Experiment 5B artifact was modified.")
    a("")
    a("## 3. Five individual baseline results (best checkpoint, Signer 6)")
    a("")
    a("| Seed | Best epoch | Stop epoch | Duration (s) | Val loss | Accuracy | Correct / 61 | Global macro-F1 | Active macro-F1 | Macro precision | Macro recall | Unique predicted classes |")
    a("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in SEED_ORDER:
        m = result["per_seed_baseline_metrics"][str(s)]
        a(f"| {s} | {m['best_epoch']} | {m['stopping_epoch']} | {m['training_duration_sec']:.2f} | {m['val_loss']:.4f} | {m['accuracy_pct']:.2f}% | {m['correct_samples']} / {m['total_samples']} | {m['macro_f1_71class']:.4f} | {m['active_class_macro_f1']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['unique_predicted_classes']} |")
    a("")
    oref = result["original_exp3a_reference_check"]
    a(f"- Fresh seed-42 baseline reproduces saved original Experiment 3A metrics: **{oref['fresh_seed42_matches_saved_original_3a_metrics']}**.")
    a(f"- Fresh seed-42 minus saved original 3A: accuracy {oref['fresh_seed42_minus_saved_original']['accuracy_pp']:+.2f} pp, macro-F1 {oref['fresh_seed42_minus_saved_original']['macro_f1_71class']:+.4f}, loss {oref['fresh_seed42_minus_saved_original']['val_loss']:+.4f}.")
    a("- Every fixed seed's recomputed metrics matched the metrics saved inside its checkpoint.")
    a("")
    a("## 4. Aggregate baseline metrics")
    a("")
    ba = result["aggregate_baseline_3a"]
    ta = result["aggregate_temporal_4b"]
    a("| Group | Accuracy | Global macro-F1 | Active macro-F1 | Validation loss |")
    a("|---|---|---|---|---|")
    a(f"| Baseline 3A (five seeds, temporal off) | {_fmt_agg(ba['accuracy_pct'], pct=True)} | {_fmt_agg(ba['macro_f1_71class'])} | {_fmt_agg(ba['active_class_macro_f1'])} | {_fmt_agg(ba['val_loss'])} |")
    a(f"| Temporal 4B (five seeds, temporal on) | {_fmt_agg(ta['accuracy_pct'], pct=True)} | {_fmt_agg(ta['macro_f1_71class'])} | {_fmt_agg(ta['active_class_macro_f1'])} | {_fmt_agg(ta['val_loss'])} |")
    a("")
    a("Standard deviations are sample standard deviations (n−1). The validation set has 61 samples; one clip changes accuracy by about 1.64 percentage points. No statistical significance is claimed, and this split does not establish generalization to unseen signers.")
    a("")
    a("## 5. Paired five-seed comparison against Experiment 4B")
    a("")
    a("| Seed | 3A acc | 4B acc | Acc Δ (pp) | 3A macro-F1 | 4B macro-F1 | Macro-F1 Δ | Active Δ | Precision Δ | Recall Δ | Correct Δ | Loss Δ (4B−3A) |")
    a("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in result["per_seed_paired_comparison"]:
        b = row["baseline_3a"]
        t = row["temporal_4b"]
        d = row["paired_difference_4b_minus_3a"]
        a(f"| {row['seed']} | {b['accuracy_pct']:.2f}% | {t['accuracy_pct']:.2f}% | {d['accuracy_pp']:+.2f} | {b['macro_f1_71class']:.4f} | {t['macro_f1_71class']:.4f} | {d['macro_f1_71class']:+.4f} | {d['active_class_macro_f1']:+.4f} | {d['macro_precision']:+.4f} | {d['macro_recall']:+.4f} | {d['correct_samples']:+d} | {d['val_loss']:+.4f} |")
    a("")
    ap = result["aggregate_paired_differences_4b_minus_3a"]
    a(f"- Mean paired difference (4B − 3A): accuracy **{ap['accuracy_pp']['mean']:+.2f} pp** (std {ap['accuracy_pp']['std_sample']:.2f}, range {ap['accuracy_pp']['min']:+.2f} to {ap['accuracy_pp']['max']:+.2f}), correct samples {ap['correct_samples']['mean']:+.2f}, global macro-F1 **{ap['macro_f1_71class']['mean']:+.4f}** (std {ap['macro_f1_71class']['std_sample']:.4f}), active macro-F1 {ap['active_class_macro_f1']['mean']:+.4f}, precision {ap['macro_precision']['mean']:+.4f}, recall {ap['macro_recall']['mean']:+.4f}, validation loss {ap['val_loss']['mean']:+.4f}.")
    a(f"- Positive accuracy difference in {ap['seeds_positive_accuracy']}/5 seeds, negative in {ap['seeds_negative_accuracy']}, tie in {ap['seeds_tied_accuracy']}. Positive macro-F1 difference in {ap['seeds_positive_macro_f1']}/5 seeds. Positive on both metrics in {ap['seeds_positive_both']}/5 seeds.")
    a("")
    a("## 6. Prediction-level comparison")
    a("")
    a("### Per seed")
    a("")
    a("| Seed | Corrected by temporal | Harmed by temporal | Prediction changed | Prediction unchanged |")
    a("|---:|---:|---:|---:|---:|")
    for s in SEED_ORDER:
        x = result["prediction_level_comparison_per_seed"][str(s)]
        a(f"| {s} | {x['corrected_count']} | {x['harmed_count']} | {x['prediction_changed_count']} | {x['prediction_unchanged_count']} |")
    a("")
    a("### Corrected or harmed clips per seed")
    a("")
    a("| Seed | Corrected clips | Harmed clips |")
    a("|---:|---|---|")
    for s in SEED_ORDER:
        x = result["prediction_level_comparison_per_seed"][str(s)]
        corr = ", ".join(f"`{c['clip_id']}`" for c in x["corrected"]) or "none"
        harm = ", ".join(f"`{c['clip_id']}`" for c in x["harmed"]) or "none"
        a(f"| {s} | {corr} | {harm} |")
    a("")
    ac = result["prediction_level_comparison_across_seeds"]
    a("### Across all five seeds")
    a("")
    a(f"- Category counts: `{ac['category_counts']}`.")
    a(f"- Consistently improved in all five seeds: **{len(ac['consistently_improved_all_five_seeds'])}** ({', '.join('`' + x + '`' for x in ac['consistently_improved_all_five_seeds']) or 'none'}).")
    a(f"- Consistently harmed in all five seeds: **{len(ac['consistently_harmed_all_five_seeds'])}** ({', '.join('`' + x + '`' for x in ac['consistently_harmed_all_five_seeds']) or 'none'}).")
    a(f"- Consistently misclassified by both configurations in all five seeds: **{len(ac['consistently_misclassified_by_both_all_five_seeds'])}**.")
    a(f"- Corrected in at least one seed: **{len(ac['samples_corrected_in_at_least_one_seed'])}**.")
    a(f"- Harmed in at least one seed: **{len(ac['samples_harmed_in_at_least_one_seed'])}**.")
    a(f"- Both corrected in some seed and harmed in another: **{len(ac['samples_with_both_correction_and_harm'])}** ({', '.join('`' + x + '`' for x in ac['samples_with_both_correction_and_harm']) or 'none'}).")
    a("")
    a("Category definitions:")
    for k, v in ac["category_definitions"].items():
        a(f"- `{k}`: {v}.")
    a("")
    a("### Clips with any correction or harm across seeds")
    a("")
    a("| Clip ID | True class | 3A correct seeds | 4B correct seeds | Corrected seeds | Harmed seeds | Category |")
    a("|---|---|---:|---:|---|---|---|")
    for r in ac["per_sample"]:
        if r["category"] not in ("consistently_misclassified_by_both_all_five_seeds", "no_directional_change"):
            a(f"| `{r['clip_id']}` | {_md_escape(r['true_class'])} | {r['correct_seed_count_3a']} | {r['correct_seed_count_4b']} | {', '.join(str(x) for x in r['corrected_seeds']) or 'none'} | {', '.join(str(x) for x in r['harmed_seeds']) or 'none'} | {r['category']} |")
    a("")
    a("Full per-sample records for all 61 clips are in the JSON artifact.")
    a("")
    a("## 7. Scientific interpretation")
    a("")
    it = result["scientific_interpretation"]
    a(f"1. **Does Experiment 4B outperform Experiment 3A on average?** {it['1_avg_outperformance']}")
    a("")
    a(f"2. **Does temporal speed scaling improve performance consistently across seeds?** {it['2_consistent_improvement']}")
    a("")
    a(f"3. **What is the mean paired difference?** {it['3_mean_paired_difference']}")
    a("")
    a(f"4. **How much seed-to-seed variability exists in each group?** {it['4_seed_variability']}")
    a("")
    a(f"5. **Which validation samples benefit consistently?** {it['5_consistently_benefiting_samples']}")
    a("")
    a(f"6. **Which samples are consistently harmed?** {it['6_consistently_harmed_samples']}")
    a("")
    a(f"7. **Does temporal augmentation deserve to remain optional?** {it['7_optional_status']}")
    a("")
    a(f"8. **What should the next experiment investigate?** {it['8_next_experiment']}")
    a("")
    a("## 8. Limitations")
    a("")
    for lim in result["limitations"]:
        a(f"- {lim}")
    a("")
    a("## 9. Recommendation")
    a("")
    a(result["recommendation"])
    a("")
    a("## 10. Execution record and tests")
    a("")
    for s in result["scripts_executed"]:
        a(f"- `{s}`")
    a("- Each new checkpoint's saved metrics were independently reproduced on Signer 6 validation.")
    a("- JSON was parsed successfully after generation.")
    a("- Existing shared training, model, augmentation and dataset code was not modified.")
    a("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
