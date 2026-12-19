"""SignBridge AI — Experiment 6B corrected nested signer-aware evaluation.

This script keeps the original Experiment 6B outputs unchanged. It creates a
separate corrected analysis under new file names:

  reports/exp6b_corrected_loso_results.json
  docs/exp6b-corrected-cross-signer-report.md

Protocol:
- Outer LOSO fold: one of Signers 1-5 is held out for final evaluation.
- Development signers: the other four signers.
- Inner validation: for each development signer, hold that signer out,
  train on the other three development signers, and select the best epoch
  using only that inner validation signer.
- Final training duration is the median of the four inner best epochs,
  rounded to the nearest integer with half epochs rounded up.
- Final outer-fold model: trained on all four development signers for the
  predetermined number of epochs, with no validation loader. Thus the outer
  held-out signer cannot influence epoch selection, early stopping,
  checkpoint selection, training duration, or thresholds.

Signer 7 and the test partition are never accessed.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.labels import LabelEncoder
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
from backend.app.ml.training.config import TrainingConfig
from backend.app.ml.training.train import set_seed, train_gru

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp6b_loso_evaluation as e

SEEDS = e.SEEDS
FOLD_HELDOUT = e.FOLD_HELDOUT
FOLD_TRAINSIGNERS = e.FOLD_TRAINSIGNERS
BATCH_SIZE = e.BATCH_SIZE
FEATURE_DIM = e.FEATURE_DIM
PERMITTED_SIGNERS = e.PERMITTED_SIGNERS
EXP3A_CONFIG_PATH = e.EXP3A_CONFIG_PATH

OUT_JSON = Path("reports/exp6b_corrected_loso_results.json")
OUT_MD = Path("docs/exp6b-corrected-cross-signer-report.md")
CHECKPOINT_ROOT = Path("models/checkpoints")


def _assert_safe_paths() -> None:
    e._assert_safe_paths()


def _samples_for_signers(base: Any, signers: Sequence[str]) -> List[Dict[str, Any]]:
    allowed = set(signers)
    return [s for s in base.samples if e._signer_of(s) in allowed]


def _samples_for_signer(base: Any, signer: str) -> List[Dict[str, Any]]:
    return [s for s in base.samples if e._signer_of(s) == signer]


def _base_config(seed: int, checkpoint_dir: Path, model_name: str = "best_gru_model.pt") -> TrainingConfig:
    saved = json.loads(EXP3A_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg_data = dict(saved)
    cfg_data["seed"] = seed
    cfg_data["checkpoint_dir"] = str(checkpoint_dir)
    cfg_data["model_name"] = model_name
    return TrainingConfig.from_dict(cfg_data)


def _corrected_ckpt_dir(
    fold: int,
    seed: int,
    inner_signer: Optional[str] = None,
    attempt: int = 1,
) -> Path:
    if inner_signer is not None:
        name = f"exp6b_corrected_fold{fold}_seed{seed}_inner{inner_signer}"
    else:
        name = f"exp6b_corrected_fold{fold}_seed{seed}"
    if attempt > 1:
        name += f"_attempt{attempt}"
    return CHECKPOINT_ROOT / name


def _checkpoint_candidates(
    fold: int,
    seed: int,
    inner_signer: Optional[str] = None,
) -> Tuple[List[Path], Path]:
    base = _corrected_ckpt_dir(fold, seed, inner_signer)
    existing = [base] if base.exists() else []
    prefix = f"{base.name}_attempt"
    for path in CHECKPOINT_ROOT.glob(f"{prefix}*"):
        suffix = path.name[len(prefix):]
        if suffix.isdigit():
            existing.append(path)
    existing.sort(key=lambda path: 1 if path == base else int(path.name[len(prefix):]))
    next_attempt = 1 if not existing else (
        1 + max(1 if path == base else int(path.name[len(prefix):]) for path in existing)
    )
    return existing, _corrected_ckpt_dir(fold, seed, inner_signer, next_attempt)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temporary, path)


def _inner_data(
    base: Any,
    fold: int,
    seed: int,
    inner_signer: str,
) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]], LabelEncoder, List[Dict[str, Any]]]:
    outer_signer = FOLD_HELDOUT[fold]
    dev_signers = FOLD_TRAINSIGNERS[fold]
    if inner_signer not in dev_signers or outer_signer in dev_signers:
        raise RuntimeError(f"[AUDIT] Invalid signer split for fold {fold}, seed {seed}.")

    train_signers = [signer for signer in dev_signers if signer != inner_signer]
    train_samples = _samples_for_signers(base, train_signers)
    all_val_samples = _samples_for_signer(base, inner_signer)
    train_paths = {Path(sample["path"]).resolve() for sample in train_samples}
    val_paths = {Path(sample["path"]).resolve() for sample in all_val_samples}
    if train_paths & val_paths:
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed} inner {inner_signer}: train and validation share files.")
    if outer_signer in {e._signer_of(sample) for sample in train_samples + all_val_samples}:
        raise RuntimeError(f"[AUDIT] Outer signer {outer_signer} entered an inner split.")
    if sorted({e._signer_of(sample) for sample in train_samples}) != sorted(train_signers):
        raise RuntimeError(f"[AUDIT] Inner training signer mismatch at fold {fold}, seed {seed}, signer {inner_signer}.")
    if {e._signer_of(sample) for sample in all_val_samples} != {inner_signer}:
        raise RuntimeError(f"[AUDIT] Inner validation signer mismatch at fold {fold}, seed {seed}, signer {inner_signer}.")

    encoder = LabelEncoder().fit([e._sample_label(sample) for sample in train_samples])
    val_samples = [sample for sample in all_val_samples if e._sample_label(sample) in encoder.label_to_id]
    if not train_samples or not val_samples:
        raise RuntimeError(f"[AUDIT] Empty inner training or closed-set validation split at fold {fold}, seed {seed}.")
    return train_signers, train_samples, all_val_samples, encoder, val_samples


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _validate_inner_checkpoint(
    ckpt_dir: Path,
    fold: int,
    seed: int,
    inner_signer: str,
    train_signers: List[str],
    train_samples: List[Dict[str, Any]],
    all_val_samples: List[Dict[str, Any]],
    encoder: LabelEncoder,
    val_samples: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    required = ("best_gru_model.pt", "training_config.json", "training_history.json", "label_mapping.json")
    missing = [name for name in required if not (ckpt_dir / name).is_file()]
    if missing:
        return None, [f"missing {', '.join(missing)}"]
    try:
        config_data = json.loads((ckpt_dir / "training_config.json").read_text(encoding="utf-8"))
        history = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))
        label_data = json.loads((ckpt_dir / "label_mapping.json").read_text(encoding="utf-8"))
        checkpoint = _load_checkpoint(ckpt_dir / "best_gru_model.pt")
    except (OSError, EOFError, json.JSONDecodeError, pickle.UnpicklingError, RuntimeError, TypeError, ValueError) as exc:
        return None, [f"unreadable or partial artifact ({type(exc).__name__}: {exc})"]

    expected_config = _base_config(seed, ckpt_dir)
    expected_config.num_classes = encoder.num_classes
    expected_config_data = expected_config.to_dict()
    errors = []
    if config_data != expected_config_data:
        errors.append("training config does not match the split, seed, checkpoint path, or baseline settings")
    if not isinstance(history, list) or not history:
        errors.append("training history is empty or not a list")
        return None, errors
    epochs = [entry.get("epoch") for entry in history if isinstance(entry, dict)]
    if len(epochs) != len(history) or epochs != list(range(1, len(history) + 1)):
        errors.append("training history epochs are not complete and contiguous")
    scores = [entry.get("val_macro_f1") for entry in history if isinstance(entry, dict)]
    if len(scores) != len(history) or any(not isinstance(score, (int, float)) or not math.isfinite(score) for score in scores):
        errors.append("validation scores are missing or invalid")
    if errors:
        return None, errors

    best = max(history, key=lambda row: (float(row["val_macro_f1"]), -int(row["epoch"])))
    best_epoch = int(best["epoch"])
    best_score = float(best["val_macro_f1"])
    if checkpoint.get("epoch") != best_epoch:
        errors.append("checkpoint epoch does not match the best inner validation epoch")
    saved_best = checkpoint.get("best_val_metrics", {}).get("macro_f1")
    if not isinstance(saved_best, (int, float)) or not math.isclose(float(saved_best), best_score, abs_tol=1e-8):
        errors.append("checkpoint score does not match the best inner validation score")
    if label_data.get("classes") != encoder.classes_:
        errors.append("saved label encoder contains classes outside the inner training subset")
    if checkpoint.get("classes") != encoder.classes_:
        errors.append("checkpoint classes do not match the inner training subset")
    if checkpoint.get("config") != expected_config_data:
        errors.append("checkpoint configuration does not match its training config")
    if checkpoint.get("num_classes") != encoder.num_classes:
        errors.append("checkpoint class count does not match the inner training vocabulary")
    if errors:
        return None, errors

    labels = sorted({e._sample_label(sample) for sample in all_val_samples})
    excluded = sorted(set(labels) - set(encoder.classes_))
    result = {
        "fold": fold,
        "seed": seed,
        "outer_signer": FOLD_HELDOUT[fold],
        "inner_signer": inner_signer,
        "training_signers": train_signers,
        "training_samples": len(train_samples),
        "training_classes": encoder.num_classes,
        "validation_samples_before_closed_set_filter": len(all_val_samples),
        "validation_samples_used": len(val_samples),
        "validation_samples_excluded_unseen": len(all_val_samples) - len(val_samples),
        "validation_classes_excluded_unseen": excluded,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "checkpoint_path": str(ckpt_dir / "best_gru_model.pt"),
        "training_config_path": str(ckpt_dir / "training_config.json"),
        "training_history_path": str(ckpt_dir / "training_history.json"),
        "label_mapping_path": str(ckpt_dir / "label_mapping.json"),
    }
    return result, []


def _run_inner(base: Any, fold: int, seed: int, inner_signer: str) -> Dict[str, Any]:
    train_signers, train_samples, all_val_samples, encoder, val_samples = _inner_data(
        base, fold, seed, inner_signer
    )
    train_ds = e._subset_dataset(base, train_samples, encoder)
    val_ds = e._subset_dataset(base, val_samples, encoder)

    existing, next_dir = _checkpoint_candidates(fold, seed, inner_signer)
    for ckpt_dir in existing:
        result, errors = _validate_inner_checkpoint(
            ckpt_dir, fold, seed, inner_signer, train_signers, train_samples,
            all_val_samples, encoder, val_samples,
        )
        if result is not None:
            result_path = ckpt_dir / "inner_result.json"
            result["result_path"] = str(result_path)
            _write_json_atomic(result_path, result)
            print(f"[RESUME] Verified inner fold {fold} seed {seed} signer {inner_signer}: {ckpt_dir}")
            return result
        print(f"[RESUME] Rejecting incomplete inner artifacts at {ckpt_dir}: {'; '.join(errors)}")

    ckpt_dir = next_dir
    cfg = _base_config(seed, ckpt_dir)
    cfg.num_classes = encoder.num_classes
    summary = train_gru(
        config=cfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        label_encoder=encoder,
    )
    result, errors = _validate_inner_checkpoint(
        ckpt_dir, fold, seed, inner_signer, train_signers, train_samples,
        all_val_samples, encoder, val_samples,
    )
    if result is None:
        raise RuntimeError(
            f"[AUDIT] Newly trained inner run failed artifact validation at {ckpt_dir}: {'; '.join(errors)}"
        )
    if result["best_epoch"] != int(summary["best_epoch"]) or not math.isclose(
        result["best_val_macro_f1"], float(summary["best_val_macro_f1"]), abs_tol=1e-8
    ):
        raise RuntimeError(f"[AUDIT] Training summary disagrees with saved inner run at {ckpt_dir}.")
    result_path = ckpt_dir / "inner_result.json"
    result["result_path"] = str(result_path)
    _write_json_atomic(result_path, result)
    return result


def _derive_selection_rule(inner_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(inner_results) != 4 or len({result["inner_signer"] for result in inner_results}) != 4:
        raise RuntimeError("[AUDIT] Each outer run requires four unique inner validation runs.")
    median_best = statistics.median([r["best_epoch"] for r in inner_results])
    chosen_epoch = math.floor(median_best + 0.5)
    return {
        "median_best_epoch": median_best,
        "training_epochs": chosen_epoch,
        "rounding_rule": "Nearest integer; exact half epochs round up.",
        "rule_description": "Train the final outer model for the median of the four independently selected inner best epochs, rounded to the nearest whole epoch.",
    }


def _load_final_model(checkpoint_path: Path) -> SignBridgeGRUClassifier:
    payload = _load_checkpoint(checkpoint_path)
    model = SignBridgeGRUClassifier.from_config(payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


def _validate_final_checkpoint(
    ckpt_dir: Path,
    fold: int,
    seed: int,
    epochs: int,
    encoder: LabelEncoder,
) -> Tuple[Optional[List[Dict[str, Any]]], List[str]]:
    required = ("best_gru_model.pt", "training_config.json", "training_history.json")
    missing = [name for name in required if not (ckpt_dir / name).is_file()]
    if missing:
        return None, [f"missing {', '.join(missing)}"]
    try:
        config_data = json.loads((ckpt_dir / "training_config.json").read_text(encoding="utf-8"))
        history = json.loads((ckpt_dir / "training_history.json").read_text(encoding="utf-8"))
        checkpoint = _load_checkpoint(ckpt_dir / "best_gru_model.pt")
    except (OSError, EOFError, json.JSONDecodeError, pickle.UnpicklingError, RuntimeError, TypeError, ValueError) as exc:
        return None, [f"unreadable or partial artifact ({type(exc).__name__}: {exc})"]

    expected_config = _base_config(seed, ckpt_dir)
    expected_config.epochs = epochs
    expected_config.num_classes = encoder.num_classes
    expected_config_data = expected_config.to_dict()
    errors = []
    if config_data != expected_config_data:
        errors.append("training config does not match the outer fold, seed, epoch count, checkpoint path, or baseline settings")
    if not isinstance(history, list) or len(history) != epochs:
        errors.append("fixed-epoch training history does not contain the predetermined number of epochs")
    elif [entry.get("epoch") for entry in history if isinstance(entry, dict)] != list(range(1, epochs + 1)):
        errors.append("fixed-epoch training history is not contiguous")
    elif any(not isinstance(entry, dict) or set(entry) != {"epoch", "train_loss", "train_accuracy"} for entry in history):
        errors.append("outer training history contains validation-derived fields or malformed entries")
    if checkpoint.get("epoch") != epochs:
        errors.append("outer checkpoint epoch differs from the predetermined training duration")
    if checkpoint.get("config") != expected_config_data:
        errors.append("outer checkpoint configuration does not match its training config")
    if checkpoint.get("classes") != encoder.classes_:
        errors.append("outer checkpoint classes do not match the four-signer training vocabulary")
    if checkpoint.get("num_classes") != encoder.num_classes:
        errors.append("outer checkpoint class count does not match the four-signer training vocabulary")
    if "best_val_metrics" in checkpoint:
        errors.append("outer checkpoint contains validation-selected metrics")
    if errors:
        return None, errors
    return history, []


def _train_fixed_epochs(config: TrainingConfig, train_dataset: Any) -> tuple[Any, List[Dict[str, Any]]]:
    set_seed(config.seed)
    device = torch.device(config.device if config.device != "auto" else "cpu")
    collator = SequenceBatchCollator(feature_dim=config.input_dim)
    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        drop_last=False,
    )
    model = SignBridgeGRUClassifier(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        num_classes=config.num_classes,
        bidirectional=config.bidirectional,
        dropout=config.dropout,
        pooling_strategy=config.pooling_strategy,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history: List[Dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        train_samples = 0
        train_correct = 0
        for batch in loader:
            features = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            logits = model(features, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            if config.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_norm)
            optimizer.step()
            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            train_samples += bs
            preds = torch.argmax(logits, dim=-1)
            train_correct += int((preds == labels).sum().item())
        epoch_train_loss = round(running_loss / max(train_samples, 1), 4)
        epoch_train_acc = round(train_correct / max(train_samples, 1), 4)
        history.append({"epoch": epoch, "train_loss": epoch_train_loss, "train_accuracy": epoch_train_acc})

    ckpt_dir = Path(config.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / config.model_name
    temporary_checkpoint = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.tmp")
    payload = {
        "epoch": config.epochs,
        "model_state_dict": model.state_dict(),
        "config": config.to_dict(),
        "model_config": model.get_config(),
        "num_classes": config.num_classes,
        "classes": list(train_dataset.label_encoder.classes_),
    }
    with temporary_checkpoint.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temporary_checkpoint, ckpt_path)
    _write_json_atomic(ckpt_dir / "training_config.json", config.to_dict())
    _write_json_atomic(ckpt_dir / "training_history.json", history)
    return model, history


def _evaluate_outer(base: Any, encoder: LabelEncoder, model: Any, outer_signer: str) -> Dict[str, Any]:
    held_samples = _samples_for_signer(base, outer_signer)
    if not held_samples or {e._signer_of(sample) for sample in held_samples} != {outer_signer}:
        raise RuntimeError(f"[AUDIT] Outer evaluation does not contain exactly signer {outer_signer}.")
    device = torch.device("cpu")
    predictions = e._predict_heldout(model, base, held_samples, encoder, device)

    all_labels = sorted({e._sample_label(s) for s in base.samples})
    full_metrics = e._independent_metrics(
        [p["true_class"] for p in predictions],
        [p["predicted_class"] for p in predictions],
        all_labels,
    )

    shared_true = [p["true_class"] for p in predictions if p["shared_class"]]
    shared_pred = [p["predicted_class"] for p in predictions if p["shared_class"]]
    unseen_true = [p["true_class"] for p in predictions if not p["shared_class"]]
    unseen_pred = [p["predicted_class"] for p in predictions if not p["shared_class"]]

    shared_labels = sorted(set(shared_true) | set(shared_pred))
    unseen_labels = sorted(set(unseen_true) | set(unseen_pred))

    shared_metrics = e._independent_metrics(shared_true, shared_pred, shared_labels)
    unseen_metrics = (
        e._independent_metrics(unseen_true, unseen_pred, unseen_labels)
        if unseen_true
        else _undefined_metrics()
    )

    return {
        "outer_signer": outer_signer,
        "heldout_samples": len(predictions),
        "shared_samples": len(shared_true),
        "unseen_samples": len(unseen_true),
        "shared_correct": sum(true == pred for true, pred in zip(shared_true, shared_pred)),
        "unseen_correct": sum(true == pred for true, pred in zip(unseen_true, unseen_pred)),
        "full_correct": sum(prediction["correct"] for prediction in predictions),
        "shared_classes": sorted(set(shared_true)),
        "unseen_classes": sorted(set(unseen_true)),
        "full_metrics": full_metrics,
        "shared_metrics": shared_metrics,
        "unseen_metrics": unseen_metrics,
        "predictions": predictions,
    }


def _run_corrected_fold(
    base: Any,
    fold: int,
    seed: int,
    inner_results: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    outer_signer = FOLD_HELDOUT[fold]
    dev_signers = FOLD_TRAINSIGNERS[fold]

    if inner_results is None:
        inner_results = [_run_inner(base, fold, seed, inner_signer) for inner_signer in dev_signers]
    if [result["inner_signer"] for result in inner_results] != dev_signers:
        raise RuntimeError(f"[AUDIT] Inner runs do not exactly cover the development signers for fold {fold}.")
    if any(result.get("outer_signer") != outer_signer for result in inner_results):
        raise RuntimeError(f"[AUDIT] Outer signer entered inner checkpoint metadata for fold {fold}.")

    rule = _derive_selection_rule(inner_results)
    chosen_epoch = rule["training_epochs"]

    train_samples = _samples_for_signers(base, dev_signers)
    if {e._signer_of(sample) for sample in train_samples} != set(dev_signers):
        raise RuntimeError(f"[AUDIT] Outer training signer set mismatch for fold {fold}.")
    if outer_signer in {e._signer_of(sample) for sample in train_samples}:
        raise RuntimeError(f"[AUDIT] Outer signer {outer_signer} appears in final training.")
    train_labels = [e._sample_label(s) for s in train_samples]
    encoder = LabelEncoder().fit(train_labels)
    train_ds = e._subset_dataset(base, train_samples, encoder)

    existing, next_dir = _checkpoint_candidates(fold, seed)
    ckpt_dir = next_dir
    ckpt_path = ckpt_dir / "best_gru_model.pt"
    final_history = None
    for candidate in existing:
        history, errors = _validate_final_checkpoint(candidate, fold, seed, chosen_epoch, encoder)
        if history is not None:
            ckpt_dir = candidate
            ckpt_path = ckpt_dir / "best_gru_model.pt"
            final_history = history
            print(f"[RESUME] Verified fixed-epoch outer model fold {fold} seed {seed}: {ckpt_dir}")
            break
        print(f"[RESUME] Rejecting outer artifacts at {candidate}: {'; '.join(errors)}")
    if final_history is None:
        cfg = _base_config(seed, ckpt_dir)
        cfg.epochs = chosen_epoch
        cfg.num_classes = encoder.num_classes
        model, final_history = _train_fixed_epochs(cfg, train_ds)
        verified_history, errors = _validate_final_checkpoint(ckpt_dir, fold, seed, chosen_epoch, encoder)
        if verified_history is None:
            raise RuntimeError(
                f"[AUDIT] Newly trained outer model failed validation at {ckpt_dir}: {'; '.join(errors)}"
            )
        final_history = verified_history
    else:
        model = _load_final_model(ckpt_path)

    outer_eval = _evaluate_outer(base, encoder, model, outer_signer)

    final_record = {
        "training_signers": dev_signers,
        "training_samples": len(train_samples),
        "training_classes": encoder.num_classes,
        "epochs": chosen_epoch,
        "checkpoint_path": str(ckpt_path),
        "training_config_path": str(ckpt_dir / "training_config.json"),
        "training_history_path": str(ckpt_dir / "training_history.json"),
        "training_history": final_history,
    }
    run = {
        "fold": fold,
        "seed": seed,
        "outer_signer": outer_signer,
        "inner_runs": inner_results,
        "selection_rule": rule,
        "final_training": final_record,
        "outer_evaluation": outer_eval,
    }
    result_path = ckpt_dir / "outer_result.json"
    run["result_path"] = str(result_path)
    _write_json_atomic(result_path, run)
    return run


def _run_all(base: Optional[Any] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    _assert_safe_paths()
    if base is None:
        base = e._load_base_train_dataset()
    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for fold in sorted(FOLD_HELDOUT):
        results[str(fold)] = {}
        for seed in SEEDS:
            inner_results = [
                _run_inner(base, fold, seed, inner_signer)
                for inner_signer in FOLD_TRAINSIGNERS[fold]
            ]
            run = _run_corrected_fold(base, fold, seed, inner_results=inner_results)
            results[str(fold)][str(seed)] = run
    return results


def _load_original() -> Dict[str, Any]:
    return json.loads(Path("reports/exp6b_loso_results.json").read_text(encoding="utf-8"))


def _metric_summary(values: List[float]) -> Dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 4) if values else 0.0,
        "std_sample": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "min": round(min(values), 4) if values else 0.0,
        "max": round(max(values), 4) if values else 0.0,
    }


def _optional_metric_summary(values: List[Optional[float]]) -> Dict[str, Any]:
    observed = [float(value) for value in values if value is not None]
    return {
        "valid_observations": len(observed),
        "mean": round(statistics.mean(observed), 4) if observed else None,
        "std_sample": round(statistics.stdev(observed), 4) if len(observed) > 1 else None,
        "min": round(min(observed), 4) if observed else None,
        "max": round(max(observed), 4) if observed else None,
    }


def _undefined_metrics() -> Dict[str, Any]:
    return {
        "accuracy": None,
        "macro_precision": None,
        "macro_recall": None,
        "macro_f1": None,
        "active_macro_precision": None,
        "active_macro_recall": None,
        "active_macro_f1": None,
        "per_class": {},
    }


def _format_metric(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _format_optional_summary(summary: Dict[str, Any]) -> str:
    if summary["mean"] is None:
        return "N/A"
    if summary["std_sample"] is None:
        return f"{summary['mean']:.4f} (sample SD N/A)"
    return f"{summary['mean']:.4f} ± {summary['std_sample']:.4f}"


def _aggregate_group(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    output: Dict[str, Any] = {
        "run_count": len(runs),
        "heldout_samples": sum(run["outer_evaluation"]["heldout_samples"] for run in runs),
        "shared_samples": sum(run["outer_evaluation"]["shared_samples"] for run in runs),
        "unseen_samples": sum(run["outer_evaluation"]["unseen_samples"] for run in runs),
        "full_correct": sum(run["outer_evaluation"]["full_correct"] for run in runs),
        "shared_correct": sum(run["outer_evaluation"]["shared_correct"] for run in runs),
        "unseen_correct": sum(run["outer_evaluation"]["unseen_correct"] for run in runs),
        "training_epochs": _metric_summary([float(run["final_training"]["epochs"]) for run in runs]),
        "mean_inner_best_validation_macro_f1": round(
            statistics.mean(
                inner["best_val_macro_f1"]
                for run in runs
                for inner in run["inner_runs"]
            ),
            4,
        ) if runs else 0.0,
        "metrics": {},
    }
    output["full_accuracy_pooled"] = round(
        output["full_correct"] / output["heldout_samples"], 4
    ) if output["heldout_samples"] else 0.0
    output["shared_accuracy_pooled"] = round(
        output["shared_correct"] / output["shared_samples"], 4
    ) if output["shared_samples"] else 0.0
    output["unseen_accuracy_pooled"] = round(
        output["unseen_correct"] / output["unseen_samples"], 4
    ) if output["unseen_samples"] else None
    output["unseen_accuracy_pooled_valid_samples"] = output["unseen_samples"]

    metric_fields = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "active_macro_precision",
        "active_macro_recall",
        "active_macro_f1",
    )
    for group_name, result_key in (
        ("full", "full_metrics"),
        ("shared", "shared_metrics"),
        ("unseen", "unseen_metrics"),
    ):
        output["metrics"][group_name] = {}
        for field in metric_fields:
            values = [run["outer_evaluation"][result_key][field] for run in runs]
            if group_name == "unseen":
                output["metrics"][group_name][field] = _optional_metric_summary(values)
            else:
                output["metrics"][group_name][field] = _metric_summary(
                    [float(value) for value in values]
                )
    return output


def _compute_aggregates(corrected: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    runs_by_fold = {
        fold: [corrected[fold][str(seed)] for seed in SEEDS]
        for fold in sorted(corrected, key=int)
    }
    runs_by_seed = {
        str(seed): [
            corrected[fold][str(seed)]
            for fold in sorted(corrected, key=int)
        ]
        for seed in SEEDS
    }
    all_runs = [run for fold_runs in runs_by_fold.values() for run in fold_runs]
    per_fold = {
        fold: _aggregate_group(runs)
        for fold, runs in runs_by_fold.items()
    }
    per_seed = {
        seed: _aggregate_group(runs)
        for seed, runs in runs_by_seed.items()
    }
    macro_fields = (
        ("shared_accuracy", "shared", "accuracy"),
        ("shared_active_macro_f1", "shared", "active_macro_f1"),
        ("full_heldout_accuracy", "full", "accuracy"),
        ("unseen_accuracy", "unseen", "accuracy"),
    )
    fold_macro_average = {}
    for name, group, metric in macro_fields:
        values = [
            per_fold[fold]["metrics"][group][metric]["mean"]
            for fold in sorted(per_fold, key=int)
        ]
        if group == "unseen":
            fold_macro_average[name] = _optional_metric_summary(values)
        else:
            fold_macro_average[name] = _metric_summary([float(value) for value in values])
    return {
        "aggregation_note": (
            "Run-level means and sample standard deviations weight each seed/fold run equally. "
            "Pooled accuracies weight each held-out clip equally. Fold macro averages weight "
            "the five outer signers equally."
        ),
        "per_fold": per_fold,
        "per_seed": per_seed,
        "overall_25_runs": _aggregate_group(all_runs),
        "fold_macro_average": fold_macro_average,
    }


def _comparison_with_original(
    original: Dict[str, Any],
    aggregates: Dict[str, Any],
) -> Dict[str, Any]:
    original_fold = original["overall_aggregate_results"]["fold_macro_average"]
    corrected_fold = aggregates["per_fold"]
    comparisons: Dict[str, Any] = {}
    metric_map = {
        "shared_accuracy": ("shared", "accuracy"),
        "shared_active_macro_f1": ("shared", "active_macro_f1"),
        "full_heldout_accuracy": ("full", "accuracy"),
    }
    for name, (group, metric) in metric_map.items():
        corrected_values = [
            corrected_fold[str(fold)]["metrics"][group][metric]["mean"]
            for fold in sorted(FOLD_HELDOUT)
        ]
        corrected_summary = _metric_summary(corrected_values)
        original_summary = original_fold[name]
        comparisons[name] = {
            "original_validation_contaminated": original_summary,
            "corrected_nested": corrected_summary,
            "corrected_minus_original_mean": round(
                corrected_summary["mean"] - float(original_summary["mean"]), 4
            ),
        }
    return {
        "note": (
            "Descriptive paired-design comparison only. Original Experiment 6B used each outer "
            "signer's shared-class clips for checkpoint selection/early stopping; corrected "
            "runs use inner signer validation and a median-epoch final fit."
        ),
        "metrics": comparisons,
    }


def _verify_outer_metrics(base: Any, run: Dict[str, Any]) -> None:
    evaluation = run["outer_evaluation"]
    predictions = evaluation["predictions"]
    outer_signer = run["outer_signer"]
    training_samples = _samples_for_signers(base, run["final_training"]["training_signers"])
    encoder = LabelEncoder().fit([e._sample_label(sample) for sample in training_samples])
    if len(predictions) != evaluation["heldout_samples"]:
        raise RuntimeError(f"[VERIFY] Prediction count mismatch for fold {run['fold']} seed {run['seed']}.")
    if {prediction["signer_id"] for prediction in predictions} != {outer_signer}:
        raise RuntimeError(f"[VERIFY] Outer predictions include a signer other than {outer_signer}.")
    if any(
        prediction["shared_class"] != (prediction["true_class"] in encoder.label_to_id)
        or prediction["predicted_class"] not in encoder.label_to_id
        for prediction in predictions
    ):
        raise RuntimeError(f"[VERIFY] Shared/unseen labels are inconsistent for fold {run['fold']} seed {run['seed']}.")
    y_true = [prediction["true_class"] for prediction in predictions]
    y_pred = [prediction["predicted_class"] for prediction in predictions]
    all_labels = sorted({e._sample_label(sample) for sample in base.samples})
    expected_full = e._independent_metrics(y_true, y_pred, all_labels)
    shared = [prediction for prediction in predictions if prediction["shared_class"]]
    unseen = [prediction for prediction in predictions if not prediction["shared_class"]]
    expected_shared = e._independent_metrics(
        [prediction["true_class"] for prediction in shared],
        [prediction["predicted_class"] for prediction in shared],
        sorted(
            {prediction["true_class"] for prediction in shared}
            | {prediction["predicted_class"] for prediction in shared}
        ),
    )
    expected_unseen = (
        e._independent_metrics(
            [prediction["true_class"] for prediction in unseen],
            [prediction["predicted_class"] for prediction in unseen],
            sorted(
                {prediction["true_class"] for prediction in unseen}
                | {prediction["predicted_class"] for prediction in unseen}
            ),
        )
        if unseen
        else _undefined_metrics()
    )
    if evaluation["full_metrics"] != expected_full:
        raise RuntimeError(f"[VERIFY] Full metrics do not reproduce for fold {run['fold']} seed {run['seed']}.")
    if evaluation["shared_metrics"] != expected_shared:
        raise RuntimeError(f"[VERIFY] Shared metrics do not reproduce for fold {run['fold']} seed {run['seed']}.")
    if evaluation["unseen_metrics"] != expected_unseen:
        raise RuntimeError(f"[VERIFY] Unseen metrics do not reproduce for fold {run['fold']} seed {run['seed']}.")
    if (
        evaluation["shared_samples"] != len(shared)
        or evaluation["unseen_samples"] != len(unseen)
        or evaluation["full_correct"] != sum(prediction["correct"] for prediction in predictions)
        or evaluation["shared_correct"] != sum(prediction["correct"] for prediction in shared)
        or evaluation["unseen_correct"] != sum(prediction["correct"] for prediction in unseen)
    ):
        raise RuntimeError(f"[VERIFY] Shared/unseen sample totals do not reproduce for fold {run['fold']} seed {run['seed']}.")


def _verify_completed_results(
    base: Any,
    corrected: Dict[str, Dict[str, Dict[str, Any]]],
    aggregates: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    if sorted(corrected, key=int) != sorted(str(fold) for fold in FOLD_HELDOUT):
        raise RuntimeError("[VERIFY] Corrected results do not contain exactly the five outer folds.")
    if sorted({e._signer_of(sample) for sample in base.samples}) != sorted(PERMITTED_SIGNERS):
        raise RuntimeError("[VERIFY] Loaded training samples include a disallowed signer or omit a permitted signer.")

    inner_paths = set()
    outer_paths = set()
    config_paths = set()
    result_paths = set()
    run_count = 0
    inner_count = 0
    for fold in sorted(FOLD_HELDOUT):
        fold_key = str(fold)
        if set(corrected[fold_key]) != {str(seed) for seed in SEEDS}:
            raise RuntimeError(f"[VERIFY] Fold {fold} does not contain every configured seed.")
        for seed in SEEDS:
            run = corrected[fold_key][str(seed)]
            run_count += 1
            outer_signer = FOLD_HELDOUT[fold]
            dev_signers = FOLD_TRAINSIGNERS[fold]
            if run["fold"] != fold or run["seed"] != seed or run["outer_signer"] != outer_signer:
                raise RuntimeError(f"[VERIFY] Fold/seed identity mismatch for fold {fold} seed {seed}.")
            inner_runs = run["inner_runs"]
            if [entry["inner_signer"] for entry in inner_runs] != dev_signers:
                raise RuntimeError(f"[VERIFY] Inner validation does not exactly cover development signers for fold {fold} seed {seed}.")
            if any(entry["outer_signer"] != outer_signer for entry in inner_runs):
                raise RuntimeError(f"[VERIFY] Outer signer entered inner validation metadata for fold {fold} seed {seed}.")
            for inner in inner_runs:
                inner_count += 1
                expected_train_signers = [signer for signer in dev_signers if signer != inner["inner_signer"]]
                if inner["training_signers"] != expected_train_signers or outer_signer in inner["training_signers"]:
                    raise RuntimeError(f"[VERIFY] Inner training signer isolation failed for fold {fold} seed {seed}.")
                ckpt_path = Path(inner["checkpoint_path"])
                config_path = Path(inner["training_config_path"])
                result_path = Path(inner["result_path"])
                _, train_samples, all_val_samples, encoder, val_samples = _inner_data(
                    base, fold, seed, inner["inner_signer"]
                )
                verified, errors = _validate_inner_checkpoint(
                    ckpt_path.parent, fold, seed, inner["inner_signer"], expected_train_signers,
                    train_samples, all_val_samples, encoder, val_samples,
                )
                if verified is None:
                    raise RuntimeError(
                        f"[VERIFY] Inner checkpoint failed for fold {fold}, seed {seed}, "
                        f"signer {inner['inner_signer']}: {'; '.join(errors)}"
                    )
                if (
                    config_path != ckpt_path.parent / "training_config.json"
                    or result_path != ckpt_path.parent / "inner_result.json"
                ):
                    raise RuntimeError(
                        f"[VERIFY] Inner artifact paths mismatch for fold {fold}, "
                        f"seed {seed}, signer {inner['inner_signer']}."
                    )
                if (
                    verified["best_epoch"] != inner["best_epoch"]
                    or verified["best_val_macro_f1"] != inner["best_val_macro_f1"]
                    or verified["training_signers"] != inner["training_signers"]
                ):
                    raise RuntimeError(
                        f"[VERIFY] Inner result does not match checkpoint for fold {fold}, "
                        f"seed {seed}, signer {inner['inner_signer']}."
                    )
                inner_manifest = json.loads(result_path.read_text(encoding="utf-8"))
                if inner_manifest != inner:
                    raise RuntimeError(
                        f"[VERIFY] Per-run inner manifest disagrees for fold {fold}, "
                        f"seed {seed}, signer {inner['inner_signer']}."
                    )
                inner_paths.add(str(ckpt_path.resolve()))
                config_paths.add(str(config_path.resolve()))
                result_paths.add(str(result_path.resolve()))

            expected_rule = _derive_selection_rule(inner_runs)
            if run["selection_rule"] != expected_rule:
                raise RuntimeError(f"[VERIFY] Median epoch rule mismatch for fold {fold} seed {seed}.")
            final = run["final_training"]
            train_samples = _samples_for_signers(base, dev_signers)
            encoder = LabelEncoder().fit([e._sample_label(sample) for sample in train_samples])
            if final["training_signers"] != dev_signers or outer_signer in final["training_signers"]:
                raise RuntimeError(f"[VERIFY] Outer signer entered final training for fold {fold} seed {seed}.")
            if final["epochs"] != expected_rule["training_epochs"]:
                raise RuntimeError(f"[VERIFY] Final training duration is not the inner median for fold {fold} seed {seed}.")
            outer_checkpoint = Path(final["checkpoint_path"])
            history, errors = _validate_final_checkpoint(
                outer_checkpoint.parent, fold, seed, final["epochs"], encoder
            )
            if history is None or history != final["training_history"]:
                raise RuntimeError(f"[VERIFY] Outer checkpoint failed for fold {fold} seed {seed}: {'; '.join(errors)}")
            if final["training_config_path"] != str(outer_checkpoint.parent / "training_config.json"):
                raise RuntimeError(f"[VERIFY] Outer config path mismatch for fold {fold} seed {seed}.")
            if str(outer_checkpoint.resolve()) in inner_paths:
                raise RuntimeError(f"[VERIFY] An inner checkpoint was reused as the outer model for fold {fold} seed {seed}.")
            outer_paths.add(str(outer_checkpoint.resolve()))
            config_paths.add(str(Path(final["training_config_path"]).resolve()))
            result_path = Path(run["result_path"])
            result_paths.add(str(result_path.resolve()))
            manifest = json.loads(result_path.read_text(encoding="utf-8"))
            if run["outer_evaluation"]["unseen_samples"] == 0:
                legacy_empty_metrics = {
                    "accuracy": 0.0,
                    "macro_precision": 0.0,
                    "macro_recall": 0.0,
                    "macro_f1": 0.0,
                    "active_macro_precision": 0.0,
                    "active_macro_recall": 0.0,
                    "active_macro_f1": 0.0,
                    "per_class": {},
                }
                if manifest["outer_evaluation"]["unseen_metrics"] != legacy_empty_metrics:
                    raise RuntimeError(
                        f"[VERIFY] Empty unseen metrics in the preserved manifest changed for fold {fold} seed {seed}."
                    )
                manifest["outer_evaluation"]["unseen_metrics"] = run["outer_evaluation"]["unseen_metrics"]
            if manifest != run:
                raise RuntimeError(f"[VERIFY] Per-run result manifest disagrees for fold {fold} seed {seed}.")
            _verify_outer_metrics(base, run)

    if run_count != 25 or inner_count != 100:
        raise RuntimeError(f"[VERIFY] Expected 25 outer and 100 inner runs; found {run_count} and {inner_count}.")
    if len(inner_paths) != inner_count or len(outer_paths) != run_count:
        raise RuntimeError("[VERIFY] Checkpoint paths are not unique.")
    if inner_paths & outer_paths:
        raise RuntimeError("[VERIFY] Inner and outer checkpoint paths overlap.")
    if len(config_paths) != inner_count + run_count:
        raise RuntimeError("[VERIFY] Training config paths are not unique.")
    if len(result_paths) != inner_count + run_count:
        raise RuntimeError("[VERIFY] Per-run result paths are not unique.")
    recomputed_aggregates = _compute_aggregates(corrected)
    if aggregates is not None and aggregates != recomputed_aggregates:
        raise RuntimeError("[VERIFY] Per-fold/per-seed aggregates do not reproduce.")
    return {
        "completed_outer_runs": run_count,
        "completed_inner_runs": inner_count,
        "unique_checkpoint_paths": len(inner_paths) + len(outer_paths),
        "unique_training_config_paths": len(config_paths),
        "unique_result_paths": len(result_paths),
    }


def _write_report(result: Dict[str, Any]) -> None:
    lines: List[str] = []
    a = lines.append
    corrected = result["corrected_results"]
    aggregates = result["aggregates"]
    original_comparison = result["comparison_with_original"]
    a("# SignBridge AI — Experiment 6B corrected nested LOSO report")
    a("")
    a("This report is separate from the original Experiment 6B outputs, which remain unchanged. The original validation procedure used each outer signer for checkpoint selection and early stopping; the results below use nested signer validation.")
    a("")
    a("## Protocol and data isolation")
    a("- Outer LOSO folds hold out one signer from Signers 1–5; the other four are development signers.")
    a("- Each run has four inner signer-validation splits. Each inner run trains on three development signers and validates on the fourth; the outer signer is excluded from all inner work.")
    a("- Each inner LabelEncoder is fitted only on its three training signers. Inner validation clips with labels absent from that vocabulary are excluded from closed-set validation checkpoint selection.")
    a("- The best epoch is selected independently per inner split using validation macro-F1. Final training duration is the median of those four epochs; half-epoch medians are rounded to the nearest integer, ties upward.")
    a("- A fresh final model is initialized and trained on all four development signers for that duration. It has no validation loader or outer-signer-dependent checkpoint selection. The outer signer is evaluated only after final training.")
    a("- Only the training partition and Signers 1–5 were read. Signer 7 and the test partition were not opened, enumerated, or used.")
    a("- Execution was sequential (one training process at a time; CPU configuration), avoiding concurrent model-training memory pressure.")
    a("")
    a(f"Completed: {result['validation_checks']['completed_inner_runs']} / 100 inner runs and {result['validation_checks']['completed_outer_runs']} / 25 outer runs.")
    a("")
    a("## Inner selected epochs and validation scores")
    for fold in sorted(corrected, key=int):
        for seed in SEEDS:
            run = corrected[fold][str(seed)]
            selection = run["selection_rule"]
            a(f"### Fold {fold}, seed {seed} (outer signer {run['outer_signer']})")
            for inner in run["inner_runs"]:
                a(
                    f"- Inner signer {inner['inner_signer']}: best epoch {inner['best_epoch']}, "
                    f"closed-set validation macro-F1 {inner['best_val_macro_f1']:.4f} "
                    f"({inner['validation_samples_used']}/{inner['validation_samples_before_closed_set_filter']} "
                    f"validation clips used; excluded labels: {len(inner['validation_classes_excluded_unseen'])})."
                )
            a(
                f"- Median selected epoch: {selection['median_best_epoch']}; "
                f"final fixed training duration: {selection['training_epochs']} epochs."
            )
            a("")
    a("## Outer results by fold and seed")
    a("| Fold | Seed | Median / final epochs | Full clips | Full accuracy | Shared clips | Shared accuracy | Shared active macro-F1 | Unseen clips | Unseen accuracy |")
    a("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fold in sorted(corrected, key=int):
        for seed in SEEDS:
            run = corrected[fold][str(seed)]
            ev = run["outer_evaluation"]
            a(
                f"| {fold} | {seed} | {run['selection_rule']['median_best_epoch']} / "
                f"{run['final_training']['epochs']} | {ev['heldout_samples']} | "
                f"{ev['full_metrics']['accuracy']:.4f} | {ev['shared_samples']} | "
                f"{ev['shared_metrics']['accuracy']:.4f} | "
                f"{ev['shared_metrics']['active_macro_f1']:.4f} | {ev['unseen_samples']} | "
                f"{_format_metric(ev['unseen_metrics']['accuracy'])} |"
            )
    a("")
    a("Full, shared-class, and unseen-class metrics include accuracy, macro precision/recall/F1, active macro precision/recall/F1, and per-class counts in the JSON file. Unseen true classes are not added to a model vocabulary; they are always incorrect and are reported separately from the closed-set shared-class scores.")
    a("")
    a("## Per-fold aggregates (five seeds each)")
    a("| Fold | Shared accuracy (mean ± sample SD) | Shared active macro-F1 | Full accuracy | Shared clips | Unseen clips |")
    a("|---:|---:|---:|---:|---:|---:|")
    for fold, summary in aggregates["per_fold"].items():
        shared_acc = summary["metrics"]["shared"]["accuracy"]
        shared_f1 = summary["metrics"]["shared"]["active_macro_f1"]
        full_acc = summary["metrics"]["full"]["accuracy"]
        a(
            f"| {fold} | {shared_acc['mean']:.4f} ± {shared_acc['std_sample']:.4f} | "
            f"{shared_f1['mean']:.4f} ± {shared_f1['std_sample']:.4f} | "
            f"{full_acc['mean']:.4f} ± {full_acc['std_sample']:.4f} | "
            f"{summary['shared_samples']} | {summary['unseen_samples']} |"
        )
    a("")
    a("## Per-seed aggregates (five outer folds each)")
    a("| Seed | Shared accuracy (mean ± sample SD) | Shared active macro-F1 | Full accuracy | Shared clips | Unseen clips |")
    a("|---:|---:|---:|---:|---:|---:|")
    for seed, summary in aggregates["per_seed"].items():
        shared_acc = summary["metrics"]["shared"]["accuracy"]
        shared_f1 = summary["metrics"]["shared"]["active_macro_f1"]
        full_acc = summary["metrics"]["full"]["accuracy"]
        a(
            f"| {seed} | {shared_acc['mean']:.4f} ± {shared_acc['std_sample']:.4f} | "
            f"{shared_f1['mean']:.4f} ± {shared_f1['std_sample']:.4f} | "
            f"{full_acc['mean']:.4f} ± {full_acc['std_sample']:.4f} | "
            f"{summary['shared_samples']} | {summary['unseen_samples']} |"
        )
    a("")
    a("## Unseen-class metrics and valid observations")
    a("- N/A means there were no unseen-class samples for that run or aggregate; the metric is undefined. A displayed 0.0000 means samples were evaluated and none were correct. Run-level means and sample SDs exclude undefined runs.")
    a("- Each valid-observation count below applies separately to accuracy, macro precision/recall/F1, and active macro precision/recall/F1. Pooled unseen accuracy uses clips as its denominator.")
    unseen_metric_fields = (
        ("accuracy", "accuracy"),
        ("macro precision", "macro_precision"),
        ("macro recall", "macro_recall"),
        ("macro F1", "macro_f1"),
        ("active macro precision", "active_macro_precision"),
        ("active macro recall", "active_macro_recall"),
        ("active macro F1", "active_macro_f1"),
    )
    unseen_groups = [
        (f"Fold {fold}", summary)
        for fold, summary in aggregates["per_fold"].items()
    ] + [
        (f"Seed {seed}", summary)
        for seed, summary in aggregates["per_seed"].items()
    ] + [("All 25 runs", aggregates["overall_25_runs"])]
    for group_name, summary in unseen_groups:
        pooled = summary["unseen_accuracy_pooled"]
        pooled_text = (
            f"{pooled:.4f} ({summary['unseen_correct']}/{summary['unseen_accuracy_pooled_valid_samples']})"
            if pooled is not None
            else "N/A (0/0)"
        )
        a(
            f"- {group_name}: unseen samples = {summary['unseen_samples']}; "
            f"pooled unseen accuracy = {pooled_text}."
        )
        for label, field in unseen_metric_fields:
            metric_summary = summary["metrics"]["unseen"][field]
            a(
                f"  - {label}: {_format_optional_summary(metric_summary)}; "
                f"valid run observations = {metric_summary['valid_observations']}."
            )
    fold_macro_unseen = aggregates["fold_macro_average"]["unseen_accuracy"]
    a(
        f"- Equal-weight fold-macro unseen accuracy: "
        f"{_format_optional_summary(fold_macro_unseen)}; "
        f"valid fold observations = {fold_macro_unseen['valid_observations']}."
    )
    a("")
    a("## Overall and comparison with original Experiment 6B")
    overall = aggregates["overall_25_runs"]
    a(
        f"- Corrected 25-run shared accuracy pooled across clips: "
        f"{overall['shared_accuracy_pooled']:.4f} ({overall['shared_correct']}/{overall['shared_samples']})."
    )
    a(
        f"- Corrected full held-out accuracy pooled across clips: "
        f"{overall['full_accuracy_pooled']:.4f} ({overall['full_correct']}/{overall['heldout_samples']})."
    )
    a("- Fold-macro comparisons (original values are from the unchanged `reports/exp6b_loso_results.json`):")
    for name, comparison in original_comparison["metrics"].items():
        orig = comparison["original_validation_contaminated"]
        corr = comparison["corrected_nested"]
        a(
            f"  - {name}: original {orig['mean']:.4f} (sample SD {orig['std_sample']:.4f}); "
            f"corrected {corr['mean']:.4f} (sample SD {corr['std_sample']:.4f}); "
            f"corrected minus original {comparison['corrected_minus_original_mean']:+.4f}."
        )
    a("- The original and corrected means are descriptive comparisons, not independent test estimates or significance tests.")
    a("")
    a("## Methodological limitations")
    a("- Only five permitted signers contribute to this analysis. Each outer fold has four development signers and only four inner validation choices.")
    a("- Inner best epochs are noisy estimates from small validation sets; their median is a predeclared training-duration convention, not a statistically optimal duration.")
    a("- The half-epoch rounding convention is necessary because training epochs are integers.")
    a("- Inner validation excludes out-of-vocabulary clips for closed-set checkpoint selection. Unseen outer classes cannot be predicted by a closed-set classifier and remain incorrect in full accuracy.")
    a("- Each signer contributes very few clips per class (often one), so scores are sensitive to individual predictions; seed runs do not create independent signers.")
    a("- No confidence intervals, hypothesis tests, or causal claims about signer identity are made. Signer effects remain confounded with class coverage and training-set composition.")
    a("- The comparison changes the validation protocol and selection rule; score differences should not be interpreted as a pure model improvement.")
    a("- Signer 6 is not part of this corrected analysis. Signer 7 and test data were not accessed.")
    a("")
    a("## Reproducibility and verification")
    a(f"- Inner run manifests: {result['validation_checks']['completed_inner_runs']}; outer run manifests: {result['validation_checks']['completed_outer_runs']}.")
    a(f"- Unique checkpoint paths: {result['validation_checks']['unique_checkpoint_paths']}; unique training-config paths: {result['validation_checks']['unique_training_config_paths']}.")
    a("- Every run has its own atomic result manifest in its checkpoint directory; partially written or inconsistent artifacts are rejected and preserved while a new attempt path is used.")
    a("- Existing shared/full metrics and predictions are preserved. Undefined unseen metrics were normalized to null, and unseen aggregates were regenerated with null observations excluded.")
    a("- Existing per-run checkpoint manifests were preserved; the verifier accepts their legacy zero placeholders only when the corresponding unseen sample count is zero.")
    a("- No inner checkpoint is reused for outer training; final models are initialized fresh and use no outer validation data.")
    a("")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT_MD.with_name(f".{OUT_MD.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, OUT_MD)


def _make_output(base: Any, corrected: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    original = _load_original()
    aggregates = _compute_aggregates(corrected)
    checks = _verify_completed_results(base, corrected, aggregates)
    return {
        "experiment": "exp6b_corrected_nested_loso",
        "protocol": {
            "outer_signers": FOLD_HELDOUT,
            "development_signers_by_fold": FOLD_TRAINSIGNERS,
            "seeds": SEEDS,
            "inner_splits_per_outer_run": 4,
            "inner_training_signers_per_split": 3,
            "outer_validation_used": False,
            "final_epoch_rule": "median of four inner best epochs, nearest integer with halves rounded up",
            "inner_closed_set_validation": "exclude validation samples whose labels are absent from that inner training encoder",
            "final_model": "fresh initialization; trained on all four development signers for the median-derived fixed epoch count",
            "undefined_unseen_metrics": "null when the unseen sample count is zero; aggregate means and standard deviations omit null observations",
        },
        "execution": {
            "training_processes_at_a_time": 1,
            "torch_cpu_threads": torch.get_num_threads(),
            "signer_7_accessed": False,
            "test_partition_accessed": False,
        },
        "validation_checks": checks,
        "corrected_results": corrected,
        "aggregates": aggregates,
        "comparison_with_original": _comparison_with_original(original, aggregates),
        "original_experiment_6b_reference": original,
    }


def main() -> None:
    _assert_safe_paths()
    torch.set_num_threads(3)
    base = e._load_base_train_dataset()
    if "--verify-only" in sys.argv[1:]:
        existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        verified = _verify_completed_results(
            base,
            existing["corrected_results"],
            existing["aggregates"],
        )
        if existing["validation_checks"] != verified:
            raise RuntimeError("[VERIFY] Saved completion counts do not match independently verified runs.")
        print(f"[VERIFY] Passed: {json.dumps(verified, sort_keys=True)}")
        return

    corrected = _run_all(base)
    result = _make_output(base, corrected)
    _write_json_atomic(OUT_JSON, result)
    _write_report(result)
    saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    verified = _verify_completed_results(base, saved["corrected_results"], saved["aggregates"])
    if saved["validation_checks"] != verified or not OUT_MD.is_file() or OUT_MD.stat().st_size == 0:
        raise RuntimeError("[VERIFY] Final corrected outputs failed persistence verification.")
    print(f"[REPORT] Wrote {OUT_JSON}")
    print(f"[REPORT] Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
