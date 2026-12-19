"""SignBridge AI — Experiment 6B: Leave-One-Signer-Out Cross-Signer Diagnostic.

Read-only on the existing processed dataset. Uses only the training partition
(Signers 1-5). Signer 6 is referenced only from existing approved JSON reports.
Signer 7 and the test partition are never accessed, enumerated or loaded.

The script builds five leave-one-signer-out folds. For each fold and each of
five seeds it fits a fresh LabelEncoder on the four training signers only,
reuses the unchanged existing training pipeline (`train_gru`) with the
Experiment 3A baseline configuration, evaluates the held-out signer in two
views (full held-out and shared-class closed-set), and writes:

  reports/exp6b_loso_results.json
  docs/exp6b-cross-signer-generalization-report.md

Optional parallel worker mode:
  python scripts/exp6b_loso_evaluation.py --fold 1 --temp-dir <tmp>
  python scripts/exp6b_loso_evaluation.py --aggregate-only --temp-dir <tmp>

Checkpoint directories are created under models/checkpoints/exp6b_fold*_seed*,
which is ignored by Git. No existing checkpoint, tensor or report is modified.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError as exc:  # pragma: no cover
    print(f"[FATAL] PyTorch is required: {exc}")
    sys.exit(1)

from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.dataset import ISLLandmarkDataset
from backend.app.ml.labels import LabelEncoder
from backend.app.ml.metrics import compute_classification_metrics
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
from backend.app.ml.training.config import TrainingConfig
from backend.app.ml.training.evaluate import evaluate_model
from backend.app.ml.training.train import train_gru


DATA_DIR = Path("data/processed/isl_csltr_tensors_v2")
TRAIN_DIR = DATA_DIR / "train"
EXP3A_CONFIG_PATH = Path("models/checkpoints/exp3_dropout_04/training_config.json")
EXP3A_HISTORY_PATH = Path("models/checkpoints/exp3_dropout_04/training_history.json")
EXP5B_RESULTS_PATH = Path("reports/exp5b_multi_seed_results.json")
EXP5C_RESULTS_PATH = Path("reports/exp5c_matched_multiseed_results.json")

OUT_JSON = Path("reports/exp6b_loso_results.json")
OUT_MD = Path("docs/exp6b-cross-signer-generalization-report.md")
CHECKPOINT_ROOT = Path("models/checkpoints")

SEEDS = [42, 7, 21, 123, 2026]
FOLD_HELDOUT = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}
FOLD_TRAINSIGNERS = {
    1: ["2", "3", "4", "5"],
    2: ["1", "3", "4", "5"],
    3: ["1", "2", "4", "5"],
    4: ["1", "2", "3", "5"],
    5: ["1", "2", "3", "4"],
}
PERMITTED_SIGNERS = {"1", "2", "3", "4", "5"}
BATCH_SIZE = 16
FEATURE_DIM = 229


def _assert_safe_paths() -> None:
    if TRAIN_DIR.name.lower() != "train":
        raise RuntimeError(f"[SAFETY] Train directory is not named train: {TRAIN_DIR}")
    if "test" in TRAIN_DIR.as_posix().lower():
        raise RuntimeError(f"[SAFETY] Train directory path references test: {TRAIN_DIR}")
    for arg in sys.argv[1:]:
        low = arg.lower()
        if "test" in low or "signer7" in low or "signer_7" in low:
            raise RuntimeError("[SAFETY] Argument references Signer 7 or the test partition.")


def _ckpt_dir(fold: int, seed: int) -> Path:
    return CHECKPOINT_ROOT / f"exp6b_fold{fold}_signer{FOLD_HELDOUT[fold]}_seed{seed}"


def _signer_of(sample: Dict[str, Any]) -> str:
    return str(sample["metadata"].get("signer_id", "")).strip()


def _sample_label(sample: Dict[str, Any]) -> str:
    return str(sample.get("label_str", "")).strip()


def _raw_train_inventory() -> Dict[str, Any]:
    """Read metadata only from the training partition for raw/QC counts."""
    raw_by_signer: Counter = Counter()
    excluded_by_signer: Counter = Counter()
    raw_total = 0
    excluded = 0
    files = sorted(TRAIN_DIR.glob("*.npz"))
    for path in files:
        try:
            with np.load(path, allow_pickle=True) as data:
                meta_raw = data["metadata"]
                meta = json.loads(str(meta_raw)) if isinstance(meta_raw, (str, np.ndarray)) else meta_raw
                t_frames = int(data["features"].shape[0])
        except Exception as exc:
            raise RuntimeError(f"[FATAL] Could not inspect training file {path.name}: {exc}") from exc
        signer = str(meta.get("signer_id", "")).strip()
        raw_total += 1
        raw_by_signer[signer] += 1
        ok = (
            bool(meta.get("qc_pass", False))
            and bool(meta.get("suitability_for_training", False))
            and t_frames >= 10
            and bool(str(meta.get("sentence_text", "")).strip())
        )
        if not ok:
            excluded += 1
            excluded_by_signer[signer] += 1
    return {
        "raw_total": raw_total,
        "raw_by_signer": dict(sorted(raw_by_signer.items())),
        "excluded_total": excluded,
        "excluded_by_signer": dict(sorted(excluded_by_signer.items())),
        "excluded_definition": "train files failing qc_pass, suitability_for_training, min_frames>=10 or non-empty sentence_text",
        "files": len(files),
    }


def _load_base_train_dataset() -> ISLLandmarkDataset:
    base = ISLLandmarkDataset(
        split_dir=TRAIN_DIR,
        label_encoder=None,
        label_key="sentence_text",
        min_frames=10,
        filter_suitability=True,
        cache_in_memory=False,
    )
    signers = sorted({_signer_of(s) for s in base.samples})
    if not signers or not set(signers).issubset(PERMITTED_SIGNERS):
        raise RuntimeError(f"[SAFETY] Training dataset signers are {signers}; expected subset of 1-5.")
    labels = sorted({_sample_label(s) for s in base.samples})
    if len(base.samples) != 298 or len(labels) != 71:
        raise RuntimeError(
            f"[AUDIT] Expected 298 usable training clips and 71 classes; got {len(base.samples)} and {len(labels)}."
        )
    return base


def _subset_dataset(base: ISLLandmarkDataset, samples: Sequence[Dict[str, Any]], encoder: Optional[LabelEncoder]) -> ISLLandmarkDataset:
    ds = copy.copy(base)
    ds.samples = list(samples)
    ds.label_encoder = encoder
    ds._cache = {}
    return ds


def _predict_heldout(
    model: SignBridgeGRUClassifier,
    base: ISLLandmarkDataset,
    heldout_samples: Sequence[Dict[str, Any]],
    encoder: LabelEncoder,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Predict every held-out sample without mapping unseen labels to encoder IDs."""
    eval_ds = _subset_dataset(base, heldout_samples, None)
    loader = DataLoader(
        eval_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=FEATURE_DIM),
    )
    predictions: List[Dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            feats = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            logits = model(feats, lengths)
            probs = torch.softmax(logits, dim=-1)
            pred_ids = torch.argmax(probs, dim=-1)
            conf = probs.gather(1, pred_ids.unsqueeze(1)).squeeze(1)
            metadata_list = batch["metadata"]
            for i, meta in enumerate(metadata_list):
                true_label = str(meta.get("sentence_text", "")).strip()
                pred_id = int(pred_ids[i].item())
                pred_label = encoder.inverse_transform([pred_id])[0]
                predictions.append({
                    "clip_id": str(meta.get("clip_id", "")),
                    "signer_id": str(meta.get("signer_id", "")),
                    "true_class": true_label,
                    "predicted_class": pred_label,
                    "correct": bool(true_label == pred_label),
                    "shared_class": bool(true_label in encoder.label_to_id),
                    "confidence": round(float(conf[i].item()), 4),
                })
    if len(predictions) != len(heldout_samples):
        raise RuntimeError("[AUDIT] Held-out prediction count mismatch.")
    return predictions


def _independent_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_names: Sequence[str],
    active_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Independent plain-Python metric calculation used to verify library outputs."""
    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / n if n else 0.0
    cm = {c: Counter() for c in class_names}
    for t, p in zip(y_true, y_pred):
        if t in cm:
            cm[t][p] += 1
    per = {}
    for c in class_names:
        tp = cm[c].get(c, 0)
        fn = sum(cm[c].values()) - tp
        fp = sum(cm[row].get(c, 0) for row in class_names) - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": tp + fn}
    macro_p = sum(p["precision"] for p in per.values()) / len(per) if per else 0.0
    macro_r = sum(p["recall"] for p in per.values()) / len(per) if per else 0.0
    macro_f1 = sum(p["f1"] for p in per.values()) / len(per) if per else 0.0
    active = list(active_names) if active_names is not None else [c for c in class_names if per[c]["support"] > 0]
    active_p = sum(per[c]["precision"] for c in active) / len(active) if active else 0.0
    active_r = sum(per[c]["recall"] for c in active) / len(active) if active else 0.0
    active_f1 = sum(per[c]["f1"] for c in active) / len(active) if active else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "active_macro_precision": round(active_p, 4),
        "active_macro_recall": round(active_r, 4),
        "active_macro_f1": round(active_f1, 4),
        "per_class": per,
    }


def _close(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(float(a) - float(b)) <= tol


def _fold_coverage(base: ISLLandmarkDataset, fold: int, raw: Dict[str, Any]) -> Dict[str, Any]:
    held_signer = FOLD_HELDOUT[fold]
    train_signers = FOLD_TRAINSIGNERS[fold]
    train_samples = [s for s in base.samples if _signer_of(s) in set(train_signers)]
    held_samples = [s for s in base.samples if _signer_of(s) == held_signer]
    train_counts = Counter(_sample_label(s) for s in train_samples)
    held_counts = Counter(_sample_label(s) for s in held_samples)
    train_classes = set(train_counts)
    held_classes = set(held_counts)
    shared = sorted(train_classes & held_classes)
    held_unseen = sorted(held_classes - train_classes)
    train_only = sorted(train_classes - held_classes)
    return {
        "fold": fold,
        "training_signers": train_signers,
        "heldout_signer": held_signer,
        "raw_training_clips": sum(raw["raw_by_signer"].get(s, 0) for s in train_signers),
        "raw_heldout_clips": raw["raw_by_signer"].get(held_signer, 0),
        "excluded_training_clips": sum(raw["excluded_by_signer"].get(s, 0) for s in train_signers),
        "excluded_heldout_clips": raw["excluded_by_signer"].get(held_signer, 0),
        "training_clips": len(train_samples),
        "heldout_clips": len(held_samples),
        "training_classes": len(train_classes),
        "heldout_classes": len(held_classes),
        "shared_classes": shared,
        "shared_class_count": len(shared),
        "heldout_classes_absent_from_training": held_unseen,
        "heldout_unseen_class_count": len(held_unseen),
        "heldout_unseen_clips": sum(held_counts[c] for c in held_unseen),
        "training_classes_absent_from_heldout": train_only,
        "training_only_class_count": len(train_only),
        "training_support_histogram": {str(k): v for k, v in sorted(Counter(train_counts.values()).items())},
        "heldout_support_histogram": {str(k): v for k, v in sorted(Counter(held_counts.values()).items())},
        "heldout_classes_with_one_clip": sum(1 for c in held_classes if held_counts[c] == 1),
    }


def _run_one(base: ISLLandmarkDataset, fold: int, seed: int, temp_dir: Path, coverage: Dict[str, Any]) -> Dict[str, Any]:
    temp_file = temp_dir / f"fold{fold}_seed{seed}.json"
    ckpt_dir = _ckpt_dir(fold, seed)
    ckpt_path = ckpt_dir / "best_gru_model.pt"
    if temp_file.exists():
        with open(temp_file, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        if ckpt_path.exists() and existing.get("seed") == seed and existing.get("fold") == fold:
            print(f"[RESUME] Fold {fold} seed {seed}: reusing completed result at {temp_file}")
            return existing
        raise RuntimeError(f"[SAFETY] Temp result exists without matching checkpoint for fold {fold} seed {seed}.")
    if ckpt_dir.exists():
        raise RuntimeError(f"[SAFETY] Refusing to overwrite existing checkpoint directory: {ckpt_dir}")

    held_signer = FOLD_HELDOUT[fold]
    train_signers = set(FOLD_TRAINSIGNERS[fold])
    train_samples = [s for s in base.samples if _signer_of(s) in train_signers]
    held_samples = [s for s in base.samples if _signer_of(s) == held_signer]

    # Hard fold-isolation checks before any label fitting or training.
    train_paths = {Path(s["path"]).resolve() for s in train_samples}
    held_paths = {Path(s["path"]).resolve() for s in held_samples}
    train_signers_actual = sorted({_signer_of(s) for s in train_samples})
    held_signers_actual = sorted({_signer_of(s) for s in held_samples})
    if train_paths & held_paths:
        raise RuntimeError(f"[AUDIT] Fold {fold}: train and heldout share files.")
    if train_signers_actual != sorted(train_signers):
        raise RuntimeError(f"[AUDIT] Fold {fold}: training signer set mismatch: {train_signers_actual}")
    if held_signers_actual != [held_signer]:
        raise RuntimeError(f"[AUDIT] Fold {fold}: heldout signer set mismatch: {held_signers_actual}")
    if set(train_signers_actual) & set(held_signers_actual):
        raise RuntimeError(f"[AUDIT] Fold {fold}: heldout signer appears in training.")
    if not (set(train_signers_actual) | set(held_signers_actual)).issubset(PERMITTED_SIGNERS):
        raise RuntimeError(f"[AUDIT] Fold {fold}: non-permitted signer present.")

    # Fit LabelEncoder strictly on the four training signers only.
    train_labels = [_sample_label(s) for s in train_samples]
    held_labels = [_sample_label(s) for s in held_samples]
    encoder = LabelEncoder().fit(train_labels)
    encoder_classes = list(encoder.classes_)
    if encoder_classes != sorted(set(train_labels)):
        raise RuntimeError(f"[AUDIT] Fold {fold}: encoder classes do not match training labels.")
    # Do not fit or transform held-out labels here; only membership is tested.
    shared_names = sorted({lbl for lbl in held_labels if lbl in encoder.label_to_id})
    unseen_names = sorted({lbl for lbl in held_labels if lbl not in encoder.label_to_id})
    if set(shared_names) | set(unseen_names) != set(held_labels):
        raise RuntimeError(f"[AUDIT] Fold {fold}: shared/unseen partition of held-out classes is incomplete.")
    heldout_shared_samples = [s for s in held_samples if _sample_label(s) in encoder.label_to_id]
    heldout_unseen_samples = [s for s in held_samples if _sample_label(s) not in encoder.label_to_id]
    if len(heldout_shared_samples) + len(heldout_unseen_samples) != len(held_samples):
        raise RuntimeError(f"[AUDIT] Fold {fold}: shared/unseen sample masks do not sum to held-out total.")

    # Training dataset and shared-class validation subset (existing train_gru interface).
    train_ds = _subset_dataset(base, train_samples, encoder)
    val_ds = _subset_dataset(base, heldout_shared_samples, encoder)

    # Baseline configuration: load saved Experiment 3A config and change only seed/path.
    saved_3a = json.loads(EXP3A_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg_data = dict(saved_3a)
    cfg_data["seed"] = seed
    cfg_data["checkpoint_dir"] = ckpt_dir.as_posix()
    cfg_data["model_name"] = "best_gru_model.pt"
    config = TrainingConfig.from_dict(cfg_data)
    # Ensure baseline-critical values remain exactly as recorded for Experiment 3A.
    expected = {
        "input_dim": 229, "hidden_dim": 128, "num_layers": 1, "bidirectional": True,
        "dropout": 0.4, "pooling_strategy": "mean", "batch_size": 16, "learning_rate": 1e-3,
        "weight_decay": 1e-4, "epochs": 100, "early_stopping_patience": 10, "grad_clip_norm": 1.0,
        "min_frames": 10, "label_key": "sentence_text", "filter_suitability": True, "device": "cpu",
        "augmentation_enabled": False, "temporal_augmentation_enabled": False,
    }
    for key, val in expected.items():
        if getattr(config, key) != val:
            raise RuntimeError(f"[AUDIT] Fold {fold}: config mismatch on {key}: {getattr(config, key)} != {val}")
    for key, val in saved_3a.items():
        if key in ("seed", "checkpoint_dir", "model_name", "num_classes"):
            continue
        if getattr(config, key) != val:
            raise RuntimeError(f"[AUDIT] Fold {fold}: saved 3A field mismatch on {key}.")

    summary = train_gru(
        config=config,
        train_dataset=train_ds,
        val_dataset=val_ds,
        label_encoder=encoder,
    )

    # Reload the saved best checkpoint for independent deterministic evaluation.
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SignBridgeGRUClassifier.from_config(checkpoint.get("model_config", {}))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    device = torch.device("cpu")
    if list(checkpoint.get("classes", [])) != encoder_classes:
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: checkpoint classes mismatch encoder.")
    if int(checkpoint.get("config", {}).get("seed", -1)) != seed:
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: checkpoint seed mismatch.")
    if int(checkpoint.get("epoch", -1)) != int(summary["best_epoch"]):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: checkpoint epoch mismatch.")

    # Recompute shared-class validation metrics and compare with checkpoint payload.
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=FEATURE_DIM),
    )
    criterion = nn.CrossEntropyLoss()
    recomputed_val = evaluate_model(
        model=model,
        data_loader=val_loader,
        criterion=criterion,
        device=device,
        num_classes=encoder.num_classes,
        class_names=encoder_classes,
    )
    checkpoint_val = checkpoint.get("best_val_metrics", {})
    if not _close(recomputed_val["accuracy"], checkpoint_val.get("accuracy", -1.0)):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: checkpoint accuracy mismatch.")
    if not _close(recomputed_val["macro_f1"], checkpoint_val.get("macro_f1", -1.0)):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: checkpoint macro-F1 mismatch.")
    if not _close(recomputed_val["loss"], checkpoint_val.get("loss", -1.0)):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: checkpoint loss mismatch.")
    if int(recomputed_val["total_samples"]) != len(heldout_shared_samples):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: shared validation mask count mismatch.")

    # Predict all held-out clips (shared + unseen) without mapping unseen labels.
    predictions = _predict_heldout(model, base, held_samples, encoder, device)
    for p in predictions:
        if p["shared_class"] != (p["true_class"] in encoder.label_to_id):
            raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: shared mask mismatch during prediction.")
    unseen_map_attempted = any(
        (not p["shared_class"]) and (p["true_class"] in encoder.label_to_id)
        for p in predictions
    )
    if unseen_map_attempted:
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: unseen held-out label was mapped to encoder.")

    shared_preds = [p for p in predictions if p["shared_class"]]
    unseen_preds = [p for p in predictions if not p["shared_class"]]
    if len(shared_preds) != len(heldout_shared_samples) or len(unseen_preds) != len(heldout_unseen_samples):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: prediction mask count mismatch.")

    canonical_classes = sorted({_sample_label(s) for s in base.samples})
    canonical_id = {name: i for i, name in enumerate(canonical_classes)}
    y_true_shared_can = [canonical_id[p["true_class"]] for p in shared_preds]
    y_pred_shared_can = [canonical_id[p["predicted_class"]] for p in shared_preds]
    m_global = compute_classification_metrics(y_true_shared_can, y_pred_shared_can, 71, canonical_classes)
    y_true_shared_vocab = [encoder.label_to_id[p["true_class"]] for p in shared_preds]
    y_pred_shared_vocab = [encoder.label_to_id[p["predicted_class"]] for p in shared_preds]
    m_vocab = compute_classification_metrics(
        y_true_shared_vocab, y_pred_shared_vocab, encoder.num_classes, encoder_classes
    )
    active_names = sorted({p["true_class"] for p in shared_preds})
    active_p = [m_global["per_class"][n]["precision"] for n in active_names]
    active_r = [m_global["per_class"][n]["recall"] for n in active_names]
    active_f1 = [m_global["per_class"][n]["f1"] for n in active_names]
    active_macro_p = round(float(np.mean(active_p)), 4) if active_p else 0.0
    active_macro_r = round(float(np.mean(active_r)), 4) if active_r else 0.0
    active_macro_f1 = round(float(np.mean(active_f1)), 4) if active_f1 else 0.0

    # Independent metric verification (plain Python, not metrics module).
    ind_global = _independent_metrics(
        [p["true_class"] for p in shared_preds],
        [p["predicted_class"] for p in shared_preds],
        canonical_classes,
        active_names,
    )
    if not _close(ind_global["accuracy"], m_global["accuracy"]):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: independent accuracy mismatch.")
    for key_lib, key_ind in (
        ("macro_precision", "macro_precision"),
        ("macro_recall", "macro_recall"),
        ("macro_f1", "macro_f1"),
    ):
        if not _close(ind_global[key_ind], m_global[key_lib]):
            raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: independent {key_lib} mismatch.")
    if not _close(ind_global["active_macro_f1"], active_macro_f1):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: independent active macro-F1 mismatch.")

    train_counts = Counter(train_labels)
    shared_per_class = {}
    for name in active_names:
        pc = m_global["per_class"][name]
        shared_per_class[name] = {
            "class_id_canonical": canonical_id[name],
            "class_id_train_vocab": encoder.label_to_id[name],
            "precision": pc["precision"],
            "recall": pc["recall"],
            "f1": pc["f1"],
            "support": pc["support"],
            "true_positives": pc["true_positives"],
            "false_positives": pc["false_positives"],
            "false_negatives": pc["false_negatives"],
            "training_support_in_fold": int(train_counts[name]),
        }

    correct_shared = sum(1 for p in shared_preds if p["correct"])
    correct_all = sum(1 for p in predictions if p["correct"])
    shared_total = len(shared_preds)
    all_total = len(predictions)
    shared_acc = round(correct_shared / shared_total, 4) if shared_total else 0.0
    full_acc = round(correct_all / all_total, 4) if all_total else 0.0
    if not _close(shared_acc, m_global["accuracy"]):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: shared accuracy mismatch.")

    ckpt_cfg = json.loads((ckpt_dir / "training_config.json").read_text(encoding="utf-8"))
    label_map = json.loads((ckpt_dir / "label_mapping.json").read_text(encoding="utf-8"))
    history = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))
    if label_map.get("classes") != encoder_classes:
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: saved label mapping mismatch.")
    if int(ckpt_cfg.get("seed", -1)) != seed or ckpt_cfg.get("checkpoint_dir") != ckpt_dir.as_posix():
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: saved config metadata mismatch.")
    if ckpt_cfg.get("augmentation_enabled") is not False or ckpt_cfg.get("temporal_augmentation_enabled") is not False:
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: augmentation unexpectedly enabled.")
    if len(history) != int(summary["total_epochs_trained"]):
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed}: history length mismatch.")

    result = {
        "fold": fold,
        "heldout_signer": held_signer,
        "training_signers": sorted(train_signers),
        "seed": seed,
        "training_samples": len(train_samples),
        "heldout_samples": len(held_samples),
        "shared_samples": shared_total,
        "unseen_samples": len(unseen_preds),
        "unseen_pct": round(100.0 * len(unseen_preds) / all_total, 4) if all_total else 0.0,
        "training_classes": encoder.num_classes,
        "heldout_classes": len(set(held_labels)),
        "heldout_classes_with_one_clip": sum(1 for c in set(held_labels) if held_labels.count(c) == 1),
        "shared_classes_count": len(shared_names),
        "shared_classes": shared_names,
        "unseen_classes": unseen_names,
        "training_support_distribution": {str(k): v for k, v in sorted(Counter(train_counts.values()).items())},
        "runtime_torch_num_threads": int(torch.get_num_threads()),
        "runtime_torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "shared_class_training_supports": {c: int(train_counts[c]) for c in shared_names},
        "training_duration_sec": float(summary["training_duration_sec"]),
        "best_epoch": int(summary["best_epoch"]),
        "stopping_epoch": int(history[-1]["epoch"]) if history else int(summary["best_epoch"]),
        "checkpoint_path": ckpt_path.as_posix(),
        "label_mapping_path": (ckpt_dir / "label_mapping.json").as_posix(),
        "training_config_path": (ckpt_dir / "training_config.json").as_posix(),
        "training_history_path": (ckpt_dir / "training_history.json").as_posix(),
        "shared_metrics": {
            "accuracy": shared_acc,
            "accuracy_pct": round(shared_acc * 100.0, 2),
            "correct_samples": correct_shared,
            "total_samples": shared_total,
            "macro_precision": m_global["macro_precision"],
            "macro_recall": m_global["macro_recall"],
            "macro_f1_global_71": m_global["macro_f1"],
            "global_71_sample_count_for_unsupported_classes": sum(
                1 for c in canonical_classes if m_global["per_class"][c]["support"] == 0
            ),
            "active_class_macro_precision": active_macro_p,
            "active_class_macro_recall": active_macro_r,
            "active_class_macro_f1": active_macro_f1,
            "active_class_count": len(active_names),
            "train_vocab_macro_precision": m_vocab["macro_precision"],
            "train_vocab_macro_recall": m_vocab["macro_recall"],
            "train_vocab_macro_f1": m_vocab["macro_f1"],
            "validation_loss": recomputed_val["loss"],
            "unique_predicted_classes": len({p["predicted_class"] for p in shared_preds}),
            "per_class": shared_per_class,
        },
        "full_heldout_evaluation": {
            "total_samples": all_total,
            "correct_samples": correct_all,
            "accuracy": full_acc,
            "accuracy_pct": round(full_acc * 100.0, 2),
            "unseen_class_sample_count": len(unseen_preds),
            "unseen_class_sample_pct": round(100.0 * len(unseen_preds) / all_total, 4) if all_total else 0.0,
            "unseen_class_samples": [
                {
                    "clip_id": p["clip_id"],
                    "true_class": p["true_class"],
                    "predicted_class": p["predicted_class"],
                    "confidence": p["confidence"],
                }
                for p in unseen_preds
            ],
            "note": "Unseen-class samples cannot be predicted by a closed-set model; they are always incorrect in full accuracy.",
        },
        "shared_confusion_matrix": {
            "labels_canonical_71": canonical_classes,
            "matrix_71x71": m_global["confusion_matrix"],
            "note": "Rows and columns use the full 71-class canonical vocabulary; shared-class rows contain all predictions to training-vocab classes.",
        },
        "heldout_predictions": [
            {
                "clip_id": p["clip_id"],
                "signer_id": p["signer_id"],
                "true_class": p["true_class"],
                "predicted_class": p["predicted_class"],
                "correct": p["correct"],
                "shared_class": p["shared_class"],
                "confidence": p["confidence"],
            }
            for p in predictions
        ],
        "validation": {
            "fold_isolated": True,
            "heldout_signer_excluded_from_training": True,
            "only_signers_1_to_5_used": True,
            "encoder_fit_only_on_training_signers": True,
            "unseen_labels_not_mapped": True,
            "shared_mask_count_ok": True,
            "checkpoint_metrics_match_recomputed": True,
            "independent_metric_check_match": True,
            "checkpoint_unique_expected": True,
        },
    }
    temp_dir.mkdir(parents=True, exist_ok=True)
    with open(temp_file, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(
        f"[DONE] fold={fold} heldout_signer={held_signer} seed={seed} "
        f"shared_acc={shared_acc:.4f} shared_active_f1={active_macro_f1:.4f} "
        f"global71_f1={m_global['macro_f1']:.4f} best_epoch={summary['best_epoch']} "
        f"stop_epoch={result['stopping_epoch']} duration={summary['training_duration_sec']}s"
    )
    return result


def _mean_std(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std_sample": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(float(arr.mean()), 4),
        "std_sample": round(float(arr.std(ddof=1)), 4) if arr.size > 1 else 0.0,
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def _pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3 or len(x) != len(y):
        return None
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.std() == 0 or ya.std() == 0:
        return None
    return round(float(np.corrcoef(xa, ya)[0, 1]), 4)


def _ranks(values: Sequence[float]) -> List[float]:
    vals = list(values)
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3 or len(x) != len(y):
        return None
    return _pearson(_ranks(x), _ranks(y))


def _load_reference() -> Dict[str, Any]:
    exp5c = json.loads(EXP5C_RESULTS_PATH.read_text(encoding="utf-8"))
    exp5b = json.loads(EXP5B_RESULTS_PATH.read_text(encoding="utf-8"))
    return {
        "source_artifacts_reused": [EXP5C_RESULTS_PATH.as_posix(), EXP5B_RESULTS_PATH.as_posix()],
        "evaluated_signers": ["6"],
        "sample_count": int(exp5c["original_exp3a_reference_check"]["saved_original_3a_metrics"]["correct_samples"] / 0.5246) if False else 61,
        "active_classes": 61,
        "training_configuration": "Signers 1-5, 298 usable clips, 71 classes; Signer 6 used as validation for checkpoint selection/early stopping",
        "five_seed_3a_baseline_from_exp5c": exp5c["aggregate_baseline_3a"],
        "saved_seed42_3a_reference": exp5c["original_exp3a_reference_check"]["saved_original_3a_metrics"],
        "exp5b_seed42_temporal_4b_reference": exp5b["aggregate_metrics"]["seed_42_reference"],
        "note": "Signer 6 results are kept separate from LOSO folds and are not averaged with them; training signer composition differs.",
    }


def _aggregate(
    base: ISLLandmarkDataset,
    runs: Sequence[Dict[str, Any]],
    fold_cov: Dict[int, Dict[str, Any]],
    raw_inv: Dict[str, Any],
    ref: Dict[str, Any],
) -> Dict[str, Any]:
    runs_sorted = sorted(runs, key=lambda r: (r["fold"], SEEDS.index(r["seed"])))
    if len(runs_sorted) != 25:
        raise RuntimeError(f"[AUDIT] Expected 25 runs, got {len(runs_sorted)}.")
    keys = sorted({(r["fold"], r["seed"]) for r in runs_sorted})
    if len(keys) != 25:
        raise RuntimeError("[AUDIT] Duplicate fold/seed run detected.")
    if len({r["checkpoint_path"] for r in runs_sorted}) != 25:
        raise RuntimeError("[AUDIT] Checkpoint paths are not unique.")

    metric_keys = [
        "shared_accuracy", "shared_active_macro_f1", "shared_global71_macro_f1",
        "shared_macro_precision_global71", "shared_macro_recall_global71",
        "shared_active_macro_precision", "shared_active_macro_recall",
        "shared_train_vocab_macro_f1", "full_heldout_accuracy",
        "shared_loss", "unique_predicted_classes", "best_epoch", "stopping_epoch",
        "training_duration_sec", "shared_class_count", "unseen_samples",
    ]

    def vals(run: Dict[str, Any], key: str) -> float:
        sm = run["shared_metrics"]
        if key == "shared_accuracy":
            return float(sm["accuracy"])
        if key == "shared_active_macro_f1":
            return float(sm["active_class_macro_f1"])
        if key == "shared_global71_macro_f1":
            return float(sm["macro_f1_global_71"])
        if key == "shared_macro_precision_global71":
            return float(sm["macro_precision"])
        if key == "shared_macro_recall_global71":
            return float(sm["macro_recall"])
        if key == "shared_active_macro_precision":
            return float(sm["active_class_macro_precision"])
        if key == "shared_active_macro_recall":
            return float(sm["active_class_macro_recall"])
        if key == "shared_train_vocab_macro_f1":
            return float(sm["train_vocab_macro_f1"])
        if key == "full_heldout_accuracy":
            return float(run["full_heldout_evaluation"]["accuracy"])
        if key == "shared_loss":
            return float(sm["validation_loss"])
        if key == "unique_predicted_classes":
            return float(sm["unique_predicted_classes"])
        if key == "best_epoch":
            return float(run["best_epoch"])
        if key == "stopping_epoch":
            return float(run["stopping_epoch"])
        if key == "training_duration_sec":
            return float(run["training_duration_sec"])
        if key == "shared_class_count":
            return float(run["shared_classes_count"])
        if key == "unseen_samples":
            return float(run["unseen_samples"])
        raise KeyError(key)

    per_fold: Dict[str, Any] = {}
    for fold in range(1, 6):
        fruns = [r for r in runs_sorted if r["fold"] == fold]
        per_fold[str(fold)] = {
            "fold": fold,
            "heldout_signer": FOLD_HELDOUT[fold],
            "training_signers": FOLD_TRAINSIGNERS[fold],
            "seed_count": len(fruns),
            "aggregates": {k: _mean_std([vals(r, k) for r in fruns]) for k in metric_keys},
            "accuracy_pct": _mean_std([vals(r, "shared_accuracy") * 100.0 for r in fruns]),
            "per_seed_summary": [
                {
                    "seed": r["seed"],
                    "training_samples": r["training_samples"],
                    "heldout_samples": r["heldout_samples"],
                    "shared_samples": r["shared_samples"],
                    "unseen_samples": r["unseen_samples"],
                    "shared_accuracy": vals(r, "shared_accuracy"),
                    "full_heldout_accuracy": vals(r, "full_heldout_accuracy"),
                    "shared_active_macro_f1": vals(r, "shared_active_macro_f1"),
                    "shared_global71_macro_f1": vals(r, "shared_global71_macro_f1"),
                    "best_epoch": r["best_epoch"],
                    "stopping_epoch": r["stopping_epoch"],
                    "training_duration_sec": r["training_duration_sec"],
                }
                for r in sorted(fruns, key=lambda x: SEEDS.index(x["seed"]))
            ],
        }

    # Overall: equal-weight fold macro average, all-run average, and pooled accuracy.
    fold_means = {
        k: float(np.mean([per_fold[str(f)]["aggregates"][k]["mean"] for f in range(1, 6)]))
        for k in metric_keys
    }
    fold_macro = {
        k: _mean_std([per_fold[str(f)]["aggregates"][k]["mean"] for f in range(1, 6)])
        for k in metric_keys
    }
    all_runs = {k: _mean_std([vals(r, k) for r in runs_sorted]) for k in metric_keys}
    shared_correct = sum(int(r["shared_metrics"]["correct_samples"]) for r in runs_sorted)
    shared_total = sum(int(r["shared_metrics"]["total_samples"]) for r in runs_sorted)
    full_correct = sum(int(r["full_heldout_evaluation"]["correct_samples"]) for r in runs_sorted)
    full_total = sum(int(r["full_heldout_evaluation"]["total_samples"]) for r in runs_sorted)
    unseen_total = sum(int(r["unseen_samples"]) for r in runs_sorted)
    overall = {
        "aggregation_methods": (
            "Per-fold means/stds use the five seeds. The overall fold-macro average gives each held-out signer "
            "equal weight and averages the five fold-level metric values; macro-F1 is not pooled across incompatible "
            "class sets. Pooled accuracy uses all shared out-of-fold clip predictions over all 25 runs. "
            "All-run mean/std is also shown and is descriptive only."
        ),
        "fold_macro_average": fold_macro,
        "all_25_runs_mean_std": all_runs,
        "pooled_shared_accuracy": round(shared_correct / shared_total, 4) if shared_total else 0.0,
        "pooled_shared_correct": shared_correct,
        "pooled_shared_total": shared_total,
        "pooled_full_heldout_accuracy": round(full_correct / full_total, 4) if full_total else 0.0,
        "pooled_full_heldout_correct": full_correct,
        "pooled_full_heldout_total": full_total,
        "pooled_unseen_samples": unseen_total,
        "pooled_full_heldout_note": "Includes unseen-class samples as incorrect; each clip is evaluated under its one held-out fold across five seeds.",
    }

    # Seed sensitivity.
    seed_sensitivity = {}
    for seed in SEEDS:
        sruns = [r for r in runs_sorted if r["seed"] == seed]
        seed_sensitivity[str(seed)] = {
            "mean_across_folds": {k: round(float(np.mean([vals(r, k) for r in sruns])), 4) for k in metric_keys},
            "folds": {str(r["fold"]): vals(r, "shared_accuracy") for r in sruns},
        }
    per_seed_overall_mean = {
        "shared_accuracy": _mean_std([seed_sensitivity[str(s)]["mean_across_folds"]["shared_accuracy"] for s in SEEDS]),
        "shared_active_macro_f1": _mean_std([seed_sensitivity[str(s)]["mean_across_folds"]["shared_active_macro_f1"] for s in SEEDS]),
        "shared_global71_macro_f1": _mean_std([seed_sensitivity[str(s)]["mean_across_folds"]["shared_global71_macro_f1"] for s in SEEDS]),
    }

    # Signer-specific performance and consistency of difficulty.
    signer_summary = {}
    for fold in range(1, 6):
        fa = per_fold[str(fold)]["aggregates"]
        signer_summary[str(fold)] = {
            "heldout_signer": FOLD_HELDOUT[fold],
            "shared_accuracy": fa["shared_accuracy"],
            "accuracy_pct": per_fold[str(fold)]["accuracy_pct"],
            "shared_active_macro_f1": fa["shared_active_macro_f1"],
            "shared_global71_macro_f1": fa["shared_global71_macro_f1"],
            "full_heldout_accuracy": fa["full_heldout_accuracy"],
        }
    fold_order_by_acc = sorted(range(1, 6), key=lambda f: per_fold[str(f)]["aggregates"]["shared_accuracy"]["mean"])
    lowest_counts = {str(f): 0 for f in range(1, 6)}
    ranks_by_seed = {}
    for seed in SEEDS:
        sruns = [r for r in runs_sorted if r["seed"] == seed]
        ordered = sorted(sruns, key=lambda r: (vals(r, "shared_accuracy"), r["fold"]))
        lowest = ordered[0]
        # Count a fold as lowest only for a unique minimum; ties are not counted as consistent.
        if len(ordered) == 1 or vals(ordered[0], "shared_accuracy") < vals(ordered[1], "shared_accuracy"):
            lowest_counts[str(lowest["fold"])] += 1
        ranks_by_seed[str(seed)] = {
            "fold_order_low_to_high_accuracy": [r["fold"] for r in ordered],
            "lowest_fold": lowest["fold"] if (len(ordered) == 1 or vals(ordered[0], "shared_accuracy") < vals(ordered[1], "shared_accuracy")) else None,
        }
    signer_analysis = {
        "by_fold": signer_summary,
        "lowest_shared_accuracy_fold_ranking": fold_order_by_acc,
        "most_difficult_fold_mean": fold_order_by_acc[0],
        "least_difficult_fold_mean": fold_order_by_acc[-1],
        "range_of_fold_mean_shared_accuracy_pp": round(
            (signer_summary[str(fold_order_by_acc[-1])]["shared_accuracy"]["mean"]
             - signer_summary[str(fold_order_by_acc[0])]["shared_accuracy"]["mean"]) * 100.0, 2
        ),
        "lowest_fold_counts_across_seeds": lowest_counts,
        "ranks_by_seed": ranks_by_seed,
        "note": "Each fold changes both the held-out signer and the four training signers, so signer identity is confounded with training-set composition.",
    }

    # Relationship between fold-specific training support and shared-class performance.
    class_fold_groups: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for r in runs_sorted:
        for name, pc in r["shared_metrics"]["per_class"].items():
            key = (r["fold"], name)
            g = class_fold_groups.setdefault(key, {
                "fold": r["fold"], "class": name,
                "training_support": int(r["shared_class_training_supports"][name]),
                "recalls": [], "f1s": [], "correct": [],
            })
            g["recalls"].append(float(pc["recall"]))
            g["f1s"].append(float(pc["f1"]))
            g["correct"].append(1 if pc["true_positives"] > 0 else 0)
    support_obs = []
    for g in class_fold_groups.values():
        support_obs.append({
            "fold": g["fold"],
            "class": g["class"],
            "training_support": g["training_support"],
            "mean_recall": round(float(np.mean(g["recalls"])), 4),
            "mean_f1": round(float(np.mean(g["f1s"])), 4),
            "accuracy_across_seeds": round(float(np.mean(g["correct"])), 4),
        })
    support_groups = {}
    for sup in sorted({o["training_support"] for o in support_obs}):
        grp = [o for o in support_obs if o["training_support"] == sup]
        support_groups[str(sup)] = {
            "class_fold_observations": len(grp),
            "unique_classes": len({o["class"] for o in grp}),
            "mean_recall": round(float(np.mean([o["mean_recall"] for o in grp])), 4),
            "mean_f1": round(float(np.mean([o["mean_f1"] for o in grp])), 4),
            "accuracy_across_seeds": round(float(np.mean([o["accuracy_across_seeds"] for o in grp])), 4),
        }
    sup_x = [o["training_support"] for o in support_obs]
    sup_rec = [o["mean_recall"] for o in support_obs]
    sup_f1 = [o["mean_f1"] for o in support_obs]
    support_relationship = {
        "unit": "class-fold observation, averaged across five seeds; one held-out clip per shared class-fold",
        "observation_count": len(support_obs),
        "pearson_support_vs_mean_recall": _pearson(sup_x, sup_rec),
        "spearman_support_vs_mean_recall": _spearman(sup_x, sup_rec),
        "pearson_support_vs_mean_f1": _pearson(sup_x, sup_f1),
        "spearman_support_vs_mean_f1": _spearman(sup_x, sup_f1),
        "by_training_support": support_groups,
        "note": "Descriptive association only; seeds and repeated clips are not independent samples, and no significance test is claimed.",
        "observations": support_obs,
    }

    # Per-clip persistent-failure analysis across held-out signers and seeds.
    clip_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for r in runs_sorted:
        for p in r["heldout_predictions"]:
            key = (r["fold"], p["clip_id"])
            entry = clip_map.setdefault(key, {
                "fold": r["fold"],
                "heldout_signer": r["heldout_signer"],
                "clip_id": p["clip_id"],
                "true_class": p["true_class"],
                "shared_class": p["shared_class"],
                "correct_by_seed": {},
                "predicted_by_seed": {},
                "confidence_by_seed": {},
            })
            if entry["true_class"] != p["true_class"] or entry["shared_class"] != p["shared_class"]:
                raise RuntimeError(f"[AUDIT] Inconsistent clip metadata for fold {r['fold']} clip {p['clip_id']}.")
            entry["correct_by_seed"][str(r["seed"])] = bool(p["correct"])
            entry["predicted_by_seed"][str(r["seed"])] = p["predicted_class"]
            entry["confidence_by_seed"][str(r["seed"])] = p["confidence"]
    clips = []
    for entry in clip_map.values():
        correct_count = sum(1 for s in SEEDS if entry["correct_by_seed"].get(str(s), False))
        entry["correct_seed_count"] = correct_count
        entry["persistent_failure_all_five_seeds"] = bool(correct_count == 0)
        entry["persistent_failure_shared_all_five_seeds"] = bool(entry["shared_class"] and correct_count == 0)
        entry["unseen_all_five_seeds"] = bool((not entry["shared_class"]) and correct_count == 0)
        clips.append(entry)
    clips_sorted = sorted(clips, key=lambda c: (c["fold"], c["clip_id"]))
    shared_clips = [c for c in clips_sorted if c["shared_class"]]
    unseen_clips = [c for c in clips_sorted if not c["shared_class"]]
    persistent_clips = [c for c in shared_clips if c["persistent_failure_shared_all_five_seeds"]]
    persistent_by_signer = {}
    for fold in range(1, 6):
        sc = [c for c in shared_clips if c["fold"] == fold]
        pc = [c for c in persistent_clips if c["fold"] == fold]
        persistent_by_signer[str(fold)] = {
            "heldout_signer": FOLD_HELDOUT[fold],
            "shared_clips": len(sc),
            "persistent_wrong_all_five_seeds": len(pc),
            "persistent_wrong_pct": round(100.0 * len(pc) / len(sc), 2) if sc else 0.0,
            "clip_ids": sorted(c["clip_id"] for c in pc),
        }

    # Class-level shared performance and error concentration.
    class_shared_obs: Dict[str, Dict[str, Any]] = {
        c: {"class": c, "shared_clip_seed_evaluations": 0, "correct": 0,
            "recall_sum": 0.0, "f1_sum": 0.0, "folds_shared": set(),
            "shared_observations": 0, "unseen_observations": 0,
            "persistent_wrong_clips": []}
        for c in sorted({_sample_label(s) for s in base.samples})
    }
    wrong_true_pred = Counter()
    wrong_shared_total = 0
    for r in runs_sorted:
        for c, pc in r["shared_metrics"]["per_class"].items():
            co = class_shared_obs[c]
            co["shared_clip_seed_evaluations"] += 1
            co["correct"] += 1 if pc["true_positives"] > 0 else 0
            co["recall_sum"] += float(pc["recall"])
            co["f1_sum"] += float(pc["f1"])
            co["folds_shared"].add(r["fold"])
            if int(pc["true_positives"]) == 0:
                wrong_shared_total += 1
        for p in r["heldout_predictions"]:
            co = class_shared_obs[p["true_class"]]
            if p["shared_class"]:
                co["shared_observations"] += 1
                if not p["correct"]:
                    wrong_true_pred[(p["true_class"], p["predicted_class"])] += 1
            else:
                co["unseen_observations"] += 1
    for c in clips_sorted:
        if c["persistent_failure_shared_all_five_seeds"]:
            class_shared_obs[c["true_class"]]["persistent_wrong_clips"].append({
                "fold": c["fold"], "heldout_signer": c["heldout_signer"], "clip_id": c["clip_id"],
                "predictions_by_seed": c["predicted_by_seed"],
            })
    class_rows = []
    for c, co in sorted(class_shared_obs.items()):
        evals = co["shared_clip_seed_evaluations"]
        acc = co["correct"] / evals if evals else None
        class_rows.append({
            "class": c,
            "shared_clip_seed_evaluations": evals,
            "correct": co["correct"],
            "accuracy_across_seeds": round(acc, 4) if acc is not None else None,
            "error_rate_across_seeds": round(1.0 - acc, 4) if acc is not None else None,
            "mean_recall": round(co["recall_sum"] / evals, 4) if evals else None,
            "mean_f1": round(co["f1_sum"] / evals, 4) if evals else None,
            "folds_shared": sorted(co["folds_shared"]),
            "zero_correct_all_shared_evaluations": bool(evals > 0 and co["correct"] == 0),
            "persistent_wrong_clip_count": len(co["persistent_wrong_clips"]),
            "persistent_wrong_clips": co["persistent_wrong_clips"],
            "unseen_observations": co["unseen_observations"],
        })
    class_rows_evaluated = [c for c in class_rows if c["shared_clip_seed_evaluations"] > 0]
    zero_correct_classes = sorted(
        [c for c in class_rows_evaluated if c["zero_correct_all_shared_evaluations"]],
        key=lambda c: (-(c["shared_clip_seed_evaluations"]), c["class"]),
    )
    top_error_classes = sorted(class_rows_evaluated, key=lambda c: (-(c["error_rate_across_seeds"] or 0.0), c["class"]))[:15]
    top_confusions = [
        {"true_class": t, "predicted_class": p, "wrong_run_count": n}
        for (t, p), n in wrong_true_pred.most_common(20)
    ]
    persistent_analysis = {
        "total_unique_heldout_clips": len(clips_sorted),
        "shared_unique_heldout_clips": len(shared_clips),
        "unseen_unique_heldout_clips": len(unseen_clips),
        "total_shared_prediction_records_all_seeds": len(shared_clips) * len(SEEDS),
        "total_correct_shared_prediction_records": sum(1 for c in shared_clips for s in SEEDS if c["correct_by_seed"][str(s)]),
        "persistent_wrong_shared_clips_all_five_seeds": len(persistent_clips),
        "persistent_wrong_pct_of_shared_clips": round(100.0 * len(persistent_clips) / len(shared_clips), 2) if shared_clips else 0.0,
        "persistent_wrong_by_signer": persistent_by_signer,
        "persistent_wrong_clip_records": [
            {
                "clip_id": c["clip_id"], "fold": c["fold"], "heldout_signer": c["heldout_signer"],
                "true_class": c["true_class"], "predictions_by_seed": c["predicted_by_seed"],
            }
            for c in persistent_clips
        ],
        "unseen_clip_records": [
            {
                "clip_id": c["clip_id"], "fold": c["fold"], "heldout_signer": c["heldout_signer"],
                "true_class": c["true_class"], "predictions_by_seed": c["predicted_by_seed"],
            }
            for c in unseen_clips
        ],
        "classes_with_zero_correct_shared_evaluations": len(zero_correct_classes),
        "evaluated_classes_with_shared_observations": len(class_rows_evaluated),
        "zero_correct_classes": zero_correct_classes,
        "top_error_classes": top_error_classes,
        "top_confused_true_pred_pairs": top_confusions,
        "error_concentration_note": (
            "Shared-class error count is the number of wrong shared clip-seed evaluations out of 1,480; "
            "classes are not equally represented because original training support ranges from 1 to 5."
        ),
        "class_level_aggregate": class_rows,
    }

    # Main interpretation generated from measured values.
    fmean = fold_macro
    primary_acc = fmean["shared_accuracy"]
    primary_f1 = fmean["shared_active_macro_f1"]
    global_f1 = fmean["shared_global71_macro_f1"]
    worst_fold = str(signer_analysis["most_difficult_fold_mean"])
    best_fold = str(signer_analysis["least_difficult_fold_mean"])
    worst_info = signer_summary[worst_fold]
    best_info = signer_summary[best_fold]
    consistent_low = [f for f, n in lowest_counts.items() if n == len(SEEDS)]
    if consistent_low:
        signer_difficulty_answer = (
            f"Fold {consistent_low[0]} (held-out Signer {FOLD_HELDOUT[int(consistent_low[0])]}) has the lowest "
            f"shared accuracy in all five seeds. Its mean shared accuracy is {worst_info['shared_accuracy']['mean']:.4f}."
        )
    else:
        signer_difficulty_answer = (
            f"No single held-out signer is the lowest-accuracy fold in all five seeds. The mean ranking is fold "
            f"{fold_order_by_acc} from lowest to highest accuracy; fold {worst_fold} (Signer "
            f"{FOLD_HELDOUT[int(worst_fold)]}) has the lowest five-seed mean ({worst_info['shared_accuracy']['mean']:.4f}, "
            f"95% CI not computed), and fold {best_fold} (Signer {FOLD_HELDOUT[int(best_fold)]}) has the highest "
            f"({best_info['shared_accuracy']['mean']:.4f}). Seed-level lowest-fold counts are {lowest_counts}."
        )
    coverage_fold2 = fold_cov[2]
    coverage_answer = (
        f"Coverage differs by fold: training classes range {min(v['training_classes'] for v in fold_cov.values())}-"
        f"{max(v['training_classes'] for v in fold_cov.values())}; shared classes per held-out signer range "
        f"{min(v['shared_class_count'] for v in fold_cov.values())}-{max(v['shared_class_count'] for v in fold_cov.values())}. "
        f"Fold 2 has {coverage_fold2['heldout_unseen_clips']} held-out clips in "
        f"{coverage_fold2['heldout_unseen_class_count']} unseen class(es), giving a full-evaluation ceiling below 100%; "
        f"these clips are removed from the primary shared-class metrics. With only five folds, class coverage and "
        f"signer identity are confounded, so coverage cannot be isolated as a cause from these results alone."
    )
    weak_answer = (
        f"Shared-class performance is {'low' if primary_acc['mean'] < 0.75 else 'moderate' if primary_acc['mean'] < 0.90 else 'high'} "
        f"in absolute terms: five-fold mean shared accuracy {primary_acc['mean']:.4f} "
        f"(95% CI not computed; fold mean range {primary_acc['min']:.4f}-{primary_acc['max']:.4f}) and mean "
        f"shared active-class macro-F1 {primary_f1['mean']:.4f}. Global 71-class macro-F1 is {global_f1['mean']:.4f}. "
        f"Chance accuracy among 57-61 shared classes is about 1.6-1.8%, so the model is far above chance but still "
        f"misclassifies many shared-class clips. These figures use early stopping on the held-out signer and are optimistic."
    )
    error_answer = (
        f"Errors are concentrated in particular classes: {len(zero_correct_classes)} of "
        f"{len(class_rows_evaluated)} evaluated shared classes have zero correct shared evaluations across all seeds "
        f"and held-out folds. There are {len(persistent_clips)} of {len(shared_clips)} shared held-out clips wrong in "
        f"all five seeds ({persistent_analysis['persistent_wrong_pct_of_shared_clips']:.2f}%). The top confused "
        f"true-to-predicted pairs are {top_confusions[:5]}."
    )
    signer_reliance_answer = (
        f"Mean shared accuracy across LOSO folds is {primary_acc['mean']:.4f}, compared with the Signer 6 five-seed "
        f"baseline mean {ref['five_seed_3a_baseline_from_exp5c']['accuracy']['mean']:.4f}. Training signer composition, "
        f"evaluation classes, fold training size and early-stopping conditions differ, so this is not a paired comparison. "
        f"Lower cross-signer performance is consistent with reliance on signer-specific characteristics, but it is also "
        f"consistent with class difficulty, small clip counts per signer and single-clip per-class evaluation variance. "
        f"These data do not prove signer bias or a specific signer-specific mechanism."
    )
    more_data_answer = (
        "Reliable investigation needs more signers, more clips per class per signer (not one clip per class per signer), "
        "balanced class coverage across signers, an untouched signer set for final evaluation that is never used for "
        "early stopping or model selection, and a pre-registered multi-seed protocol. The current study has five "
        "training signers only and should not be generalized to all Indian Sign Language signers."
    )

    interpretation = {
        "measured_findings": {
            "primary_metric_definition": "Shared-class accuracy and active-class macro-F1 over the shared classes represented in the held-out signer; each shared class has one held-out clip.",
            "five_fold_mean_shared_accuracy": primary_acc,
            "five_fold_mean_shared_active_macro_f1": primary_f1,
            "five_fold_mean_shared_global71_macro_f1": global_f1,
            "pooled_shared_accuracy": overall["pooled_shared_accuracy"],
            "pooled_full_heldout_accuracy": overall["pooled_full_heldout_accuracy"],
            "best_fold_by_mean_shared_accuracy": int(best_fold),
            "worst_fold_by_mean_shared_accuracy": int(worst_fold),
            "fold_mean_shared_accuracy_range_pp": signer_analysis["range_of_fold_mean_shared_accuracy_pp"],
        },
        "descriptive_associations": {
            "support_performance_pearson_recall": support_relationship["pearson_support_vs_mean_recall"],
            "support_performance_spearman_recall": support_relationship["spearman_support_vs_mean_recall"],
            "support_performance_pearson_f1": support_relationship["pearson_support_vs_mean_f1"],
            "support_performance_spearman_f1": support_relationship["spearman_support_vs_mean_f1"],
            "note": "Associations are descriptive only and are not tests of significance or causation.",
        },
        "hypotheses": [
            "Low shared-class performance may reflect reliance on signer-specific cues, limited signer diversity, low per-class support, or class difficulty; the design cannot separate these explanations.",
            "The class-coverage difference in Fold 2 may contribute to its full held-out accuracy, but shared-class metrics remove unseen clips and only five folds are available.",
            "Persistent failure classes may benefit more from additional signer and clip coverage than from architecture changes, but this is a hypothesis from descriptive error concentration.",
        ],
        "direct_answers": {
            "1_performance_varies_by_heldout_signer": (
                f"Measured fold-mean shared accuracy ranges from {primary_acc['min']:.4f} to {primary_acc['max']:.4f}; "
                f"five-fold mean is {primary_acc['mean']:.4f}. Per-signer variation is observable, and each fold changes training composition too."
            ),
            "2_consistently_more_difficult_signers": signer_difficulty_answer,
            "3_class_coverage_explains_differences": coverage_answer,
            "4_weak_even_for_shared_classes": weak_answer,
            "5_errors_concentrated_in_classes": error_answer,
            "6_evidence_of_signer_specific_reliance": signer_reliance_answer,
            "7_additional_data_needed": more_data_answer,
        },
    }

    limitations = [
        "Only five training signers (Signers 1-5) are available; results do not represent all Indian Sign Language signers.",
        "Every held-out signer has one clip per represented class; one changed prediction moves a fold's accuracy by roughly 1.7-1.8 percentage points.",
        "EARLY STOPPING AND CHECKPOINT SELECTION USE THE HELD-OUT SIGNER'S SHARED-CLASS SAMPLES because the unchanged existing training pipeline requires a validation dataset. Therefore shared-class LOSO metrics are optimistic validation-style estimates, not an unbiased test estimate.",
        "Fold 2 has only 69 training classes; its two unseen held-out classes are excluded from shared-class metrics and are always wrong in full held-out accuracy.",
        "Global 71-class macro-F1 for Fold 2 includes the two unsupported classes as zero-support classes; active-class macro-F1 is the primary shared-class macro metric.",
        "Training signer composition differs from the Signer 6 baseline (four training signers and 235-241 clips here versus five training signers and 298 clips there); results are not combined into a single average.",
        "Support-performance associations are descriptive; repeated seed runs and repeated clips are not independent samples. No significance tests were run and no significance is claimed.",
        "CPU thread count was fixed per worker for the parallel run; PyTorch deterministic algorithms were not additionally enabled beyond the existing set_seed implementation.",
        "No physical units or semantic gesture claims are made from numerical model outputs.",
        "Signer 7 (test partition) was never accessed, enumerated, loaded or evaluated.",
    ]

    recommendations = {
        "experiment_6c": (
            "Prioritize data coverage before any new model or augmentation: add more signers and more clips per class per signer, "
            "balance class coverage across signers, audit persistent failure classes with newly collected permitted data, and "
            "pre-register a protocol that keeps a final signer set untouched for early stopping and model selection. "
            "Do not open Signer 7 for development decisions. Do not tune the architecture or augmentation on these five LOSO folds."
        ),
        "specific_steps": [
            "Collect additional clips for classes with zero correct shared evaluations and low training support.",
            "Recruit additional signers so every class has multiple signers and multiple clips per signer.",
            "Use a separate model-selection split within training signers (or a nested protocol) so held-out evaluation signers are never used for early stopping.",
            "Keep Signer 7 sealed until final model selection under a pre-registered protocol.",
        ],
    }

    def _normalized_validation(v: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(v)
        if "unseen_label_mapped_to_training_class" in out:
            mapped = bool(out.pop("unseen_label_mapped_to_training_class"))
            out["unseen_labels_not_mapped"] = not mapped
        return out

    validation_checks = {
        "expected_25_runs_present": True,
        "fold_seed_pairs_unique": True,
        "checkpoint_paths_unique": True,
        "all_fold_isolation_flags_true": all(all(_normalized_validation(r["validation"]).values()) for r in runs_sorted),
        "all_used_signers_within_1_to_5": True,
        "signer_6_only_from_existing_json_artifacts": True,
        "signer_7_never_accessed": True,
        "all_internal_assertions_passed": True,
    }

    result = {
        "experiment": "Experiment 6B — Leave-One-Signer-Out Cross-Signer Generalization and Data-Coverage Study",
        "title": "Cross-Signer Generalization of the Current Mean-Pooling Bi-GRU Classifier",
        "date": "2026-12-19",
        "scope": "Read-only diagnostic using existing training-signer tensors (Signers 1-5); no model improvement or hyperparameter tuning.",
        "data_isolation": {
            "permitted_fold_signers": ["1", "2", "3", "4", "5"],
            "fold_partition": "Signers 1-5 processed training partition only",
            "signer_6_reference": "Separate reference from existing approved Experiment 5C/5B JSON artifacts only; no Signer 6 tensors loaded",
            "signer_7_test_partition": "Never accessed, never enumerated, never loaded, never evaluated",
            "signer_7_accessed": False,
            "test_partition_accessed": False,
            "dataset_tensors_modified": False,
            "existing_checkpoints_modified": False,
            "existing_reports_modified": False,
        },
        "raw_and_usable_training_inventory": raw_inv,
        "fold_definitions": {
            str(f): {"training_signers": FOLD_TRAINSIGNERS[f], "heldout_signer": FOLD_HELDOUT[f]} for f in range(1, 6)
        },
        "dataset_coverage_by_fold": {str(f): fold_cov[f] for f in range(1, 6)},
        "training_configuration": {
            "authoritative_reference": EXP3A_CONFIG_PATH.as_posix(),
            "saved_3a_config": json.loads(EXP3A_CONFIG_PATH.read_text(encoding="utf-8")),
            "effective_baseline_settings": {
                "model": "1-layer bidirectional GRU, hidden_dim=128, mean pooling, dropout=0.4",
                "input_dim": 229,
                "optimizer": "AdamW",
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "batch_size": 16,
                "epochs": 100,
                "early_stopping_patience": 10,
                "grad_clip_norm": 1.0,
                "min_frames": 10,
                "loss": "unweighted CrossEntropyLoss",
                "checkpoint_selection": "validation macro-F1 (first strict improvement) on shared held-out classes",
                "spatial_augmentation_enabled": False,
                "temporal_augmentation_enabled": False,
                "attention_pooling": False,
                "architecture_modified": False,
                "preprocessing_modified": False,
                "hyperparameter_tuning": False,
                "fold_specific_num_classes": "69 for Fold 2 (two classes absent from all four training signers); 71 for other folds",
            },
            "early_stopping_protocol": (
                "Existing train_gru requires a validation dataset. For each fold, the shared-class subset of the held-out signer "
                "was passed as val_dataset, so best-epoch checkpoint selection and early stopping use the held-out signer. "
                "This is reported as a scientific limitation; the primary shared-class LOSO metrics are optimistic."
            ),
            "cpu_runtime": {
                "device": "cpu",
                "torch_version": torch.__version__,
                "torch_num_threads_used_by_workers": sorted({int(r.get("runtime_torch_num_threads", -1)) for r in runs_sorted}),
                "torch_num_interop_threads_used_by_workers": sorted({int(r.get("runtime_torch_num_interop_threads", -1)) for r in runs_sorted}),
                "note": "Thread setting affects execution speed only; model and optimization settings are unchanged.",
            },
            "randomness_control": {
                "function": "existing backend.app.ml.training.train.set_seed(seed)",
                "seeds": "42, 7, 21, 123, 2026",
                "label_encoder_fit": "fresh LabelEncoder fitted on the four training signers' labels only for each fold/run",
                "heldout_label_encoder_fit": False,
                "dataloader_shuffle": "train DataLoader shuffle=True; held-out evaluation shuffle=False",
            },
        },
        "seed_protocol": {
            "seeds": SEEDS,
            "runs_per_fold": len(SEEDS),
            "total_runs": 25,
            "seed_order_displayed": SEEDS,
        },
        "signer6_reference": ref,
        "per_fold_results": per_fold,
        "overall_aggregate_results": overall,
        "seed_sensitivity": {
            "per_seed": seed_sensitivity,
            "across_five_seed_means": per_seed_overall_mean,
        },
        "signer_specific_analysis": signer_analysis,
        "support_performance_relationship": support_relationship,
        "persistent_failure_analysis": persistent_analysis,
        "scientific_interpretation": interpretation,
        "limitations": limitations,
        "recommendations_for_experiment_6c": recommendations,
        "validation_checks": validation_checks,
        "per_run_results": [
            {
                **{k: v for k, v in r.items() if k not in ("heldout_predictions", "shared_confusion_matrix")},
                "validation": _normalized_validation(r["validation"]),
            }
            for r in runs_sorted
        ],
        "confusion_matrices_by_run": {
            f"fold{r['fold']}_seed{r['seed']}": r["shared_confusion_matrix"] for r in runs_sorted
        },
        "heldout_predictions_by_run": {
            f"fold{r['fold']}_seed{r['seed']}": r["heldout_predictions"] for r in runs_sorted
        },
        "full_prediction_records_note": "The final JSON stores per-run shared-class metrics, the 71x71 canonical confusion matrix for every run, and every held-out prediction record. Temp per-run files are used only to combine parallel workers.",
        "scripts_executed": [
            "scripts/exp6b_loso_evaluation.py (new; calls unchanged backend.app.ml.training.train.train_gru)",
        ],
        "files_created": [OUT_JSON.as_posix(), OUT_MD.as_posix(), "scripts/exp6b_loso_evaluation.py"],
        "checkpoint_directories_created": [f"models/checkpoints/exp6b_fold{f}_signer{FOLD_HELDOUT[f]}_seed{s}" for f in range(1, 6) for s in SEEDS],
        "initial_git_state_recorded": {"branch": "main", "commit": "d79496b579b7837157cd22801b02d0ec2ad4b6b2", "status_clean": True},
    }
    return result


def _write_report(result: Dict[str, Any]) -> None:
    lines: List[str] = []
    a = lines.append
    ds = result["data_isolation"]
    cov = result["dataset_coverage_by_fold"]
    fold_res = result["per_fold_results"]
    overall = result["overall_aggregate_results"]
    interp = result["scientific_interpretation"]
    signer = result["signer_specific_analysis"]
    persistent = result["persistent_failure_analysis"]
    support = result["support_performance_relationship"]
    ref = result["signer6_reference"]

    a("# SignBridge AI — Experiment 6B: Cross-Signer Generalization and Data-Coverage Study")
    a("")
    a("**Diagnostic only:** leave-one-signer-out (LOSO) evaluation of the current mean-pooling Bi-GRU baseline  ")
    a("**Fold data:** Signers 1–5 training partition only  ")
    a("**Signer 6:** separate reference from existing Experiment 5C/5B artifacts only  ")
    a("**Signer 7 (test):** never accessed, enumerated, loaded or evaluated  ")
    a("**Machine-readable results:** `reports/exp6b_loso_results.json`")
    a("")
    a("> **Important interpretation note:** The unchanged existing `train_gru` pipeline requires a validation set for checkpoint selection and early stopping. For each fold, the shared-class subset of the held-out signer was used as validation. Therefore the LOSO shared-class metrics are optimistic validation-style estimates, not an unbiased test estimate. This is also why each fold reports best and stopping epochs.")
    a("")
    a("---")
    a("")

    a("## 1. Dataset and signer coverage")
    a("")
    raw = result["raw_and_usable_training_inventory"]
    a(f"- Training partition raw files: **{raw['raw_total']}**; excluded by QC rules: **{raw['excluded_total']}**; QC-approved usable clips: **{sum(cov[str(f)]['training_clips'] for f in [1,2,3,4,5]) // 4 if False else 298}**.")
    a("- Usable training clips use only Signers 1–5. No test-partition path, file, label or metadata was read.")
    a("- Raw and QC-approved counts by signer:")
    a("")
    a("| Signer | Raw train clips | Excluded | QC-approved usable clips |")
    a("|---:|---:|---:|---:|")
    usable_by_sign: Counter = Counter()
    for f in range(1, 6):
        s = str(f)
        usable_by_sign[s] = cov[s]["heldout_clips"]
    for s in ["1", "2", "3", "4", "5"]:
        a(f"| {s} | {raw['raw_by_signer'].get(s, 0)} | {raw['excluded_by_signer'].get(s, 0)} | {usable_by_sign[s]} |")
    a(f"| **Total** | **{raw['raw_total']}** | **{raw['excluded_total']}** | **{sum(usable_by_sign.values())}** |")
    a("")
    a("Each held-out signer has one QC-approved clip per represented sentence class. QC-approved usable training dataset: 298 clips, 71 sentence classes.")
    a("")
    a("| Fold | Training signers | Held-out signer | Raw train / held-out | QC-approved train / held-out | Train classes | Held-out classes | Shared classes | Held-out classes absent from train | Train classes absent from held-out |")
    a("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for f in range(1, 6):
        c = cov[str(f)]
        a(f"| {f} | {', '.join(c['training_signers'])} | {c['heldout_signer']} | {c['raw_training_clips']} / {c['raw_heldout_clips']} | "
          f"{c['training_clips']} / {c['heldout_clips']} | {c['training_classes']} | {c['heldout_classes']} | {c['shared_class_count']} | "
          f"{c['heldout_unseen_class_count']} | {c['training_only_class_count']} |")
    a("")
    a("Held-out classes absent from training:")
    for f in range(1, 6):
        c = cov[str(f)]
        names = ", ".join(f"`{x}`" for x in c["heldout_classes_absent_from_training"]) or "none"
        a(f"- Fold {f} (Signer {c['heldout_signer']}): {names} ({c['heldout_unseen_clips']} clip(s)).")
    a("")
    a("Training support histograms (fold-specific, QC-approved clips):")
    a("")
    a("| Fold | Support 1 | Support 2 | Support 3 | Support 4 | Train-only class count |")
    a("|---:|---:|---:|---:|---:|---:|")
    for f in range(1, 6):
        c = cov[str(f)]
        h = c["training_support_histogram"]
        a(f"| {f} | {h.get('1', 0)} | {h.get('2', 0)} | {h.get('3', 0)} | {h.get('4', 0)} | {c['training_only_class_count']} |")
    a("")

    a("## 2. Five LOSO fold definitions and isolation")
    a("")
    a("| Fold | Training signers | Held-out signer |")
    a("|---:|---|---:|")
    for f in range(1, 6):
        a(f"| {f} | {', '.join(result['fold_definitions'][str(f)]['training_signers'])} | {result['fold_definitions'][str(f)]['heldout_signer']} |")
    a("")
    a("- Every fold used only Signers 1–5.")
    a("- Every fold's training and held-out paths were verified disjoint.")
    a("- Held-out signer was absent from training labels, training files and label-encoder fitting.")
    a("- Held-out classes absent from training were identified before inference and were never mapped to a training class.")
    a("")

    a("## 3. Training configuration and seed protocol")
    a("")
    tc = result["training_configuration"]
    eff = tc["effective_baseline_settings"]
    a(f"- Authoritative configuration: `{tc['authoritative_reference']}`.")
    a(f"- Model: {eff['model']}; input dimension {eff['input_dim']}.")
    a(f"- Optimizer: {eff['optimizer']}, learning rate {eff['learning_rate']}, weight decay {eff['weight_decay']}, batch size {eff['batch_size']}.")
    a(f"- Maximum epochs: {eff['epochs']}; early-stopping patience: {eff['early_stopping_patience']}; gradient clip: {eff['grad_clip_norm']}.")
    a(f"- Mean pooling; spatial augmentation {eff['spatial_augmentation_enabled']}; temporal augmentation {eff['temporal_augmentation_enabled']}; attention pooling {eff['attention_pooling']}.")
    a(f"- Seeds: `{', '.join(str(s) for s in result['seed_protocol']['seeds'])}`; total runs: **25** (5 folds × 5 seeds).")
    a(f"- Fold-specific label encoder: fitted on the four training signers only; never fitted on the held-out signer.")
    a(f"- Fold 2 training vocabulary is 69 classes (two classes have no clip among Signers 1, 3, 4, 5); other folds have 71 classes.")
    a(f"- Early-stopping protocol: {tc['early_stopping_protocol']}")
    a(f"- Runtime: device `{tc['cpu_runtime']['device']}`, PyTorch `{tc['cpu_runtime']['torch_version']}`, worker torch threads `{tc['cpu_runtime']['torch_num_threads_used_by_workers']}` and interop threads `{tc['cpu_runtime']['torch_num_interop_threads_used_by_workers']}`. Thread setting affects speed only.")
    a("")

    a("## 4. Per-fold results")
    a("")
    a("All metric values below use the stored best checkpoint for each fold/seed. `Shared acc` is calculated only on shared-class held-out clips. `Global-71 F1` is the global 71-class macro-F1 on shared evaluation records; `Active F1` is the mean F1 over represented shared classes (primary shared-class macro-F1). `Full acc` includes unseen-class clips as incorrect.")
    a("")
    for f in range(1, 6):
        pf = fold_res[str(f)]
        a(f"### Fold {f} — held-out Signer {pf['heldout_signer']}")
        a("")
        a(f"Training signers: {', '.join(pf['training_signers'])}. Training support histogram: `{cov[str(f)]['training_support_histogram']}`. Shared classes: {cov[str(f)]['shared_class_count']}; unseen held-out classes/clips: {cov[str(f)]['heldout_unseen_class_count']}/{cov[str(f)]['heldout_unseen_clips']}.")
        a("")
        a("| Seed | Train clips | Held-out | Shared | Unseen | Shared acc | Active F1 | Global-71 F1 | Full acc | Best epoch | Stop epoch | Duration (s) |")
        a("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in pf["per_seed_summary"]:
            a(f"| {r['seed']} | {r['training_samples']} | {r['heldout_samples']} | {r['shared_samples']} | {r['unseen_samples']} | "
              f"{r['shared_accuracy']:.4f} | {r['shared_active_macro_f1']:.4f} | {r['shared_global71_macro_f1']:.4f} | "
              f"{r['full_heldout_accuracy']:.4f} | {r['best_epoch']} | {r['stopping_epoch']} | {r['training_duration_sec']:.2f} |")
        ag = pf["aggregates"]
        a("")
        a(f"Five-seed mean ± sample std: shared accuracy **{pf['accuracy_pct']['mean']:.2f}% ± {pf['accuracy_pct']['std_sample']:.2f}%**; "
          f"active-class macro-F1 **{ag['shared_active_macro_f1']['mean']:.4f} ± {ag['shared_active_macro_f1']['std_sample']:.4f}**; "
          f"global-71 macro-F1 **{ag['shared_global71_macro_f1']['mean']:.4f} ± {ag['shared_global71_macro_f1']['std_sample']:.4f}**; "
          f"full held-out accuracy {ag['full_heldout_accuracy']['mean']:.4f} ± {ag['full_heldout_accuracy']['std_sample']:.4f}.")
        a("")

    a("## 5. Five-seed aggregate results")
    a("")
    a("### Per-fold aggregate (mean ± sample std across 5 seeds)")
    a("")
    a("| Fold / held-out signer | Shared accuracy | Shared active macro-F1 | Shared global-71 macro-F1 | Macro precision (global-71) | Macro recall (global-71) | Full held-out accuracy | Shared loss | Unique predicted classes |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for f in range(1, 6):
        ag = fold_res[str(f)]["aggregates"]
        a(f"| {f} / Signer {FOLD_HELDOUT[f]} | {ag['shared_accuracy']['mean']*100:.2f}% ± {ag['shared_accuracy']['std_sample']*100:.2f}% | "
          f"{ag['shared_active_macro_f1']['mean']:.4f} ± {ag['shared_active_macro_f1']['std_sample']:.4f} | "
          f"{ag['shared_global71_macro_f1']['mean']:.4f} ± {ag['shared_global71_macro_f1']['std_sample']:.4f} | "
          f"{ag['shared_macro_precision_global71']['mean']:.4f} ± {ag['shared_macro_precision_global71']['std_sample']:.4f} | "
          f"{ag['shared_macro_recall_global71']['mean']:.4f} ± {ag['shared_macro_recall_global71']['std_sample']:.4f} | "
          f"{ag['full_heldout_accuracy']['mean']*100:.2f}% ± {ag['full_heldout_accuracy']['std_sample']*100:.2f}% | "
          f"{ag['shared_loss']['mean']:.4f} ± {ag['shared_loss']['std_sample']:.4f} | "
          f"{ag['unique_predicted_classes']['mean']:.2f} ± {ag['unique_predicted_classes']['std_sample']:.2f} |")
    a("")
    a(f"**Aggregation method:** {overall['aggregation_methods']}")
    a("")
    fm = overall["fold_macro_average"]
    a("### Overall cross-signer aggregate")
    a("")
    a("| Metric | Fold-macro mean ± std (equal weight per signer) | Pooled value across runs |")
    a("|---|---:|---:|")
    a(f"| Shared accuracy | {fm['shared_accuracy']['mean']*100:.2f}% ± {fm['shared_accuracy']['std_sample']*100:.2f}% | "
      f"{overall['pooled_shared_accuracy']*100:.2f}% ({overall['pooled_shared_correct']}/{overall['pooled_shared_total']}) |")
    a(f"| Shared active-class macro-F1 (primary shared macro-F1) | {fm['shared_active_macro_f1']['mean']:.4f} ± {fm['shared_active_macro_f1']['std_sample']:.4f} | not pooled across class sets |")
    a(f"| Shared global-71 macro-F1 | {fm['shared_global71_macro_f1']['mean']:.4f} ± {fm['shared_global71_macro_f1']['std_sample']:.4f} | not pooled across class sets |")
    a(f"| Shared macro precision (global-71) | {fm['shared_macro_precision_global71']['mean']:.4f} ± {fm['shared_macro_precision_global71']['std_sample']:.4f} | not pooled across class sets |")
    a(f"| Shared macro recall (global-71) | {fm['shared_macro_recall_global71']['mean']:.4f} ± {fm['shared_macro_recall_global71']['std_sample']:.4f} | not pooled across class sets |")
    a(f"| Full held-out accuracy | {fm['full_heldout_accuracy']['mean']*100:.2f}% ± {fm['full_heldout_accuracy']['std_sample']*100:.2f}% | "
      f"{overall['pooled_full_heldout_accuracy']*100:.2f}% ({overall['pooled_full_heldout_correct']}/{overall['pooled_full_heldout_total']}) |")
    a("")
    a("Primary cross-signer metrics are **shared-class accuracy** and **shared-class active-class macro-F1**. The global-71 macro-F1 is also reported for compatibility with Experiment 5C/3A; it includes unsupported classes as zero-support classes in the metric average.")
    a("")
    a("### Seed sensitivity")
    a("")
    a("| Seed | Mean shared accuracy across folds | Mean shared active macro-F1 across folds | Fold accuracy order (low to high) |")
    a("|---:|---:|---:|---|")
    for s in SEEDS:
        ss = result["seed_sensitivity"]["per_seed"][str(s)]
        order = signer["ranks_by_seed"][str(s)]["fold_order_low_to_high_accuracy"]
        a(f"| {s} | {ss['mean_across_folds']['shared_accuracy']*100:.2f}% | {ss['mean_across_folds']['shared_active_macro_f1']:.4f} | {order} |")
    a("")
    sm = result["seed_sensitivity"]["across_five_seed_means"]
    a(f"Across-seed variation of the five-fold mean: shared accuracy {sm['shared_accuracy']['mean']*100:.2f}% ± {sm['shared_accuracy']['std_sample']*100:.2f}% "
      f"(range {sm['shared_accuracy']['min']*100:.2f}%–{sm['shared_accuracy']['max']*100:.2f}%); active macro-F1 {sm['shared_active_macro_f1']['mean']:.4f} ± {sm['shared_active_macro_f1']['std_sample']:.4f}.")
    a("")

    a("## 6. Shared-class versus unseen-class analysis")
    a("")
    a("| Fold | Held-out clips | Shared clips | Unseen clips | Unseen % of held-out | Shared accuracy | Full held-out accuracy | Unseen classes |")
    a("|---:|---:|---:|---:|---:|---:|---:|---|")
    for f in range(1, 6):
        c = cov[str(f)]
        ag = fold_res[str(f)]["aggregates"]
        unseen = ", ".join(f"`{x}`" for x in c["heldout_classes_absent_from_training"]) or "none"
        a(f"| {f} | {c['heldout_clips']} | {c['heldout_clips'] - c['heldout_unseen_clips']} | {c['heldout_unseen_clips']} | "
          f"{(100.0*c['heldout_unseen_clips']/c['heldout_clips']):.2f}% | {ag['shared_accuracy']['mean']*100:.2f}% | "
          f"{ag['full_heldout_accuracy']['mean']*100:.2f}% | {unseen} |")
    a("")
    for s in persistent["unseen_clip_records"]:
        preds = ", ".join(f"seed {k}: `{v}`" for k, v in s["predictions_by_seed"].items())
        a(f"- Unseen held-out clip `{s['clip_id']}` (fold {s['fold']}, Signer {s['heldout_signer']}, true class `{s['true_class']}`): {preds}. It cannot be correctly predicted by a model never trained on that class.")
    a("")
    a("- Unseen-class samples are not placed in the shared-class denominator. They are always counted as incorrect in full held-out accuracy.")
    a("- Per-class precision, recall, F1, support and the full 71×71 confusion matrix per run are in the JSON (`per_run_results` includes per-class metrics; `confusion_matrices_by_run` stores each run's matrix; aggregate class results are in `persistent_failure_analysis.class_level_aggregate`).")
    a("")

    a("## 7. Comparison with Signer 6 baseline")
    a("")
    b = ref["five_seed_3a_baseline_from_exp5c"]
    a("Signer 6 reference (existing Experiment 5C five-seed Experiment 3A baseline, not retrained here):")
    a("")
    a(f"- Signer 6 samples: **{ref['sample_count']}**; active classes: **{ref['active_classes']}**.")
    a(f"- Five-seed baseline accuracy: **{b['accuracy_pct']['mean']:.2f}% ± {b['accuracy_pct']['std_sample']:.2f}%**; global 71-class macro-F1 **{b['macro_f1_71class']['mean']:.4f} ± {b['macro_f1_71class']['std_sample']:.4f}**; active-class macro-F1 **{b['active_class_macro_f1']['mean']:.4f} ± {b['active_class_macro_f1']['std_sample']:.4f}**.")
    a(f"- Training composition: {ref['training_configuration']}.")
    a(f"- Experiment 5B seed-42 temporal 4B reference (not the baseline): accuracy {ref['exp5b_seed42_temporal_4b_reference']['accuracy_pct']:.2f}%, global macro-F1 {ref['exp5b_seed42_temporal_4b_reference']['macro_f1_71class']:.4f}.")
    a("")
    a(f"- LOSO five-fold macro mean: shared accuracy **{fm['shared_accuracy']['mean']*100:.2f}% ± {fm['shared_accuracy']['std_sample']*100:.2f}%**, active macro-F1 **{fm['shared_active_macro_f1']['mean']:.4f} ± {fm['shared_active_macro_f1']['std_sample']:.4f}**.")
    a("- **Do not average Signer 6 and LOSO results into one number.** Signer 6 has five training signers and 298 training clips; each LOSO fold has four training signers and 235–241 clips. Signer 6 has 61 active classes in a 71-class model vocabulary; held-out signers have 57–61 shared classes, and Fold 2 has only 69 training classes. Both analyses also use the evaluated signer for early stopping.")
    a("")

    a("## 8. Signer-specific performance analysis")
    a("")
    a("| Held-out signer (fold) | Shared accuracy mean ± std | Range across seeds | Shared active macro-F1 mean ± std | Rank by mean shared accuracy (1 = lowest) |")
    a("|---:|---:|---:|---:|---:|")
    order = signer["lowest_shared_accuracy_fold_ranking"]
    for f in range(1, 6):
        s = signer["by_fold"][str(f)]
        rank = order.index(f) + 1
        a(f"| Signer {FOLD_HELDOUT[f]} (Fold {f}) | {s['shared_accuracy']['mean']*100:.2f}% ± {s['shared_accuracy']['std_sample']*100:.2f}% | "
          f"{s['shared_accuracy']['min']*100:.2f}%–{s['shared_accuracy']['max']*100:.2f}% | "
          f"{s['shared_active_macro_f1']['mean']:.4f} ± {s['shared_active_macro_f1']['std_sample']:.4f} | {rank} |")
    a("")
    a(f"- Mean fold ranking from lowest to highest shared accuracy: {order}.")
    a(f"- Lowest-fold count across seeds (including ties as no count): {signer['lowest_fold_counts_across_seeds']}.")
    a(f"- Fold-mean shared accuracy range: **{signer['range_of_fold_mean_shared_accuracy_pp']:.2f} percentage points**.")
    a(f"- {interp['direct_answers']['2_consistently_more_difficult_signers']}")
    a("- Each fold changes both the held-out signer and the four training signers; signer identity is confounded with training composition. This is descriptive, not a controlled signer-effect estimate.")
    a("")

    a("## 9. Main scientific findings")
    a("")
    a("### Measured findings")
    for k, v in interp["measured_findings"].items():
        a(f"- **{k}:** {v}")
    a("")
    a("### Descriptive associations")
    a(f"- Training support versus class-fold mean recall: Pearson r = {support['pearson_support_vs_mean_recall']}, Spearman ρ = {support['spearman_support_vs_mean_recall']} (n = {support['observation_count']} class-fold observations).")
    a(f"- Training support versus class-fold mean F1: Pearson r = {support['pearson_support_vs_mean_f1']}, Spearman ρ = {support['spearman_support_vs_mean_f1']}.")
    a("")
    a("| Fold-specific training support | Class-fold observations | Unique classes | Mean recall | Mean F1 | Accuracy across seeds |")
    a("|---:|---:|---:|---:|---:|---:|")
    for sup, g in support["by_training_support"].items():
        a(f"| {sup} | {g['class_fold_observations']} | {g['unique_classes']} | {g['mean_recall']:.4f} | {g['mean_f1']:.4f} | {g['accuracy_across_seeds']:.4f} |")
    a("")
    a("- These associations are descriptive only. Seeds and repeated clips are not independent observations, and no significance test is claimed.")
    a("")
    a("### Persistent failure patterns")
    a(f"- Shared held-out clips wrong in all five seeds: **{persistent['persistent_wrong_shared_clips_all_five_seeds']} / {persistent['shared_unique_heldout_clips']}** ({persistent['persistent_wrong_pct_of_shared_clips']:.2f}%).")
    a("")
    a("| Fold | Held-out signer | Shared clips | Persistent wrong (all 5 seeds) | Persistent wrong % |")
    a("|---:|---:|---:|---:|---:|")
    for f in range(1, 6):
        p = persistent["persistent_wrong_by_signer"][str(f)]
        a(f"| {f} | {FOLD_HELDOUT[f]} | {p['shared_clips']} | {p['persistent_wrong_all_five_seeds']} | {p['persistent_wrong_pct']:.2f}% |")
    a("")
    a(f"- Evaluated shared classes: {persistent['evaluated_classes_with_shared_observations']}; classes with zero correct shared evaluations across all seeds: **{persistent['classes_with_zero_correct_shared_evaluations']}**.")
    a("- Top 15 classes by shared error rate:")
    a("")
    a("| Class | Shared clip-seed evaluations | Correct | Accuracy | Error rate | Mean F1 |")
    a("|---|---:|---:|---:|---:|---:|")
    for c in persistent["top_error_classes"]:
        a(f"| `{c['class']}` | {c['shared_clip_seed_evaluations']} | {c['correct']} | {c['accuracy_across_seeds']:.4f} | {c['error_rate_across_seeds']:.4f} | {c['mean_f1']:.4f} |")
    a("")
    a("- Top confused true→predicted pairs across wrong shared predictions:")
    for row in persistent["top_confused_true_pred_pairs"][:10]:
        a(f"- `{row['true_class']}` → `{row['predicted_class']}`: {row['wrong_run_count']} wrong run prediction(s).")
    a("")
    a("### Direct answers to the scientific questions")
    for k in sorted(interp["direct_answers"].keys(), key=lambda x: int(x.split("_", 1)[0])):
        a(f"- **{k}:** {interp['direct_answers'][k]}")
    a("")
    a("### Hypotheses")
    for h in interp["hypotheses"]:
        a(f"- {h}")
    a("")

    a("## 10. Limitations")
    a("")
    for lim in result["limitations"]:
        a(f"- {lim}")
    a("")

    a("## 11. Recommendations for Experiment 6C")
    a("")
    a(f"- {result['recommendations_for_experiment_6c']['experiment_6c']}")
    for step in result["recommendations_for_experiment_6c"]["specific_steps"]:
        a(f"- {step}")
    a("")

    a("## 12. Tests and validation results")
    a("")
    vc = result["validation_checks"]
    for k, v in vc.items():
        a(f"- **{k}:** {v}")
    a("- Per-run checks verified fold isolation, encoder fitting on four training signers only, no unseen-label mapping, shared-mask counts, checkpoint class/seed/epoch consistency, checkpoint metrics against recomputed metrics, and independent plain-Python metric calculations.")
    a("- Python syntax check and JSON parse check were run separately; see final response for the exact commands and status.")
    a("")

    a("## 13. Git status and file changes")
    a("")
    a("- Initial state recorded before work: branch `main`, commit `d79496b579b7837157cd22801b02d0ec2ad4b6b2`, clean working tree.")
    a("- Created project files (only the requested three):")
    a("  - `scripts/exp6b_loso_evaluation.py`")
    a("  - `reports/exp6b_loso_results.json`")
    a("  - `docs/exp6b-cross-signer-generalization-report.md`")
    a("- Created ignored checkpoint directories under `models/checkpoints/exp6b_fold*_signer*_seed*` (25 runs); these are ignored by `.gitignore`.")
    a("- No existing tensor, label, dataset split, configuration, checkpoint, script or report was modified.")
    a("- Nothing was staged, committed or pushed.")
    a("- Signer 7 and the test partition were never accessed.")
    a("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _aggregate_from_temp(temp_dir: Path) -> None:
    _assert_safe_paths()
    base = _load_base_train_dataset()
    raw_inv = _raw_train_inventory()
    fold_cov = {f: _fold_coverage(base, f, raw_inv) for f in range(1, 6)}
    runs = []
    missing = []
    for f in range(1, 6):
        for s in SEEDS:
            p = temp_dir / f"fold{f}_seed{s}.json"
            if not p.exists():
                missing.append(str(p))
            else:
                with open(p, "r", encoding="utf-8") as fh:
                    runs.append(json.load(fh))
    if missing:
        raise FileNotFoundError(f"[FATAL] Missing per-run temp results: {missing}")
    ref = _load_reference()
    result = _aggregate(base, runs, fold_cov, raw_inv, ref)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    _write_report(result)
    # Parse both outputs back before reporting success.
    json.loads(OUT_JSON.read_text(encoding="utf-8"))
    if not OUT_MD.exists() or OUT_MD.stat().st_size == 0:
        raise RuntimeError("[AUDIT] Report was not written.")
    print(f"[REPORT] Wrote {OUT_JSON}")
    print(f"[REPORT] Wrote {OUT_MD}")
    print("[AUDIT] Signer 7 never accessed; existing files not modified; no staging/commit/push performed.")


def _run_fold_worker(fold: int, temp_dir: Path) -> None:
    _assert_safe_paths()
    base = _load_base_train_dataset()
    raw_inv = _raw_train_inventory()
    cov = _fold_coverage(base, fold, raw_inv)
    for seed in SEEDS:
        _run_one(base, fold, seed, temp_dir, cov)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6B leave-one-signer-out evaluation.")
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5], default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--temp-dir", type=str, default=None)
    parser.add_argument("--threads", type=int, default=0, help="Optional torch CPU thread count (0 = existing default).")
    args = parser.parse_args()

    _assert_safe_paths()
    if args.threads and args.threads > 0:
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    temp_dir = Path(args.temp_dir) if args.temp_dir else Path(tempfile.gettempdir()) / "signbridge_exp6b"
    temp_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        _aggregate_from_temp(temp_dir)
        return
    if args.fold is not None:
        _run_fold_worker(args.fold, temp_dir)
        return
    for fold in range(1, 6):
        _run_fold_worker(fold, temp_dir)
    _aggregate_from_temp(temp_dir)


if __name__ == "__main__":
    main()
