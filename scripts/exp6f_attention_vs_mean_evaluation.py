"""Matched nested-LOSO comparison of masked mean and attention pooling.

This runner deliberately reads only the training dataset for Signers 1-5. It
does not accept a dataset path, and every run is saved under a new Experiment
6F checkpoint root so Experiment 6B artifacts remain untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp6b_loso_evaluation as data_ref
import exp6b_corrected_loso_evaluation as nested_ref
from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.labels import LabelEncoder
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
from backend.app.ml.training.config import TrainingConfig
from backend.app.ml.training.evaluate import evaluate_model
from backend.app.ml.training.train import set_seed


SEEDS = (42, 7, 21, 123, 2026)
ARMS = ("mean", "attention")
CHECKPOINT_ROOT = Path("models") / "checkpoints"
ARM_ROOTS = {
    "mean": CHECKPOINT_ROOT / "exp6f_mean",
    "attention": CHECKPOINT_ROOT / "exp6f_attention",
}
PROGRESS_PATH = CHECKPOINT_ROOT / "exp6f_run_manifest.json"
RESULTS_PATH = Path("reports") / "exp6f_attention_vs_mean_results.json"
REPORT_PATH = Path("docs") / "exp6f-attention-vs-mean-pooling.md"
EXPECTED_SIGNERS = {"1", "2", "3", "4", "5"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint is not a dictionary: {path}")
    return payload


def _assert_data_isolation(base: Any) -> None:
    data_ref._assert_safe_paths()
    samples = list(base.samples)
    signers = {data_ref._signer_of(sample) for sample in samples}
    if signers != EXPECTED_SIGNERS:
        raise RuntimeError(f"Expected training signers 1-5 only; found {sorted(signers)}.")
    if len(samples) != 298:
        raise RuntimeError(f"Expected 298 training recordings from the 6B reference; found {len(samples)}.")
    train_root = Path(data_ref.TRAIN_DIR).resolve()
    if "test" in {part.lower() for part in train_root.parts}:
        raise RuntimeError("Training data root unexpectedly resolves inside a test partition.")
    if any("signer7" in part.lower() or "signer_7" in part.lower() for part in train_root.parts):
        raise RuntimeError("Training data root unexpectedly resolves to Signer 7.")


def _base_config(seed: int, checkpoint_dir: Path, num_classes: int, arm: str) -> TrainingConfig:
    if arm not in ARMS:
        raise ValueError(f"Unsupported pooling arm: {arm}")
    config = nested_ref._base_config(seed, checkpoint_dir)
    config.num_classes = num_classes
    config.pooling_strategy = arm
    if config.device != "cpu":
        raise RuntimeError(f"6B reference config must remain CPU-only; got {config.device!r}.")
    if bool(getattr(config, "augmentation_enabled", False)):
        raise RuntimeError("The saved 6B reference unexpectedly enables spatial augmentation.")
    if bool(getattr(config, "temporal_augmentation_enabled", False)):
        raise RuntimeError("The saved 6B reference unexpectedly enables temporal augmentation.")
    return config


def _configuration_for_pair(
    seed: int,
    checkpoint_dir: Path,
    num_classes: int,
    arm: str,
    epochs: Optional[int] = None,
) -> TrainingConfig:
    config = _base_config(seed, checkpoint_dir, num_classes, arm)
    if epochs is not None:
        config.epochs = epochs
    return config


def _common_state_hash(state: Dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _build_paired_model(config: TrainingConfig) -> Tuple[SignBridgeGRUClassifier, str]:
    """Build the selected model while pairing all shared initial parameters."""
    set_seed(config.seed)
    initial_rng_state = torch.get_rng_state().clone()
    common_config = config.to_dict()
    common_config["pooling_strategy"] = "mean"
    mean_model = SignBridgeGRUClassifier.from_config(common_config)
    mean_state = mean_model.state_dict()
    rng_after_mean = torch.get_rng_state().clone()
    initial_hash = _common_state_hash(mean_state)
    if config.pooling_strategy == "mean":
        return mean_model, initial_hash

    attention_config = config.to_dict()
    attention_config["pooling_strategy"] = "attention"
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(initial_rng_state)
        attention_model = SignBridgeGRUClassifier.from_config(attention_config)
    attention_state = attention_model.state_dict()
    expected_extra = {"attention_scorer.weight", "attention_scorer.bias"}
    if set(attention_state) - set(mean_state) != expected_extra:
        raise RuntimeError("Attention model parameters differ from the mean model beyond its scorer.")
    if set(mean_state) - set(attention_state):
        raise RuntimeError("Mean model has parameters missing from the attention model.")
    for key, tensor in mean_state.items():
        attention_state[key] = tensor.detach().clone()
    attention_model.load_state_dict(attention_state, strict=True)
    for key, tensor in mean_model.state_dict().items():
        if not torch.equal(tensor, attention_model.state_dict()[key]):
            raise RuntimeError(f"Shared initial parameter mismatch: {key}")
    if not torch.equal(torch.get_rng_state(), rng_after_mean):
        raise RuntimeError("Attention model construction changed the paired training RNG stream.")
    return attention_model, initial_hash


def _expected_initial_hash(config: TrainingConfig) -> str:
    return _build_paired_model(config)[1]


def _attempt_parent(arm: str, fold: int, seed: int, stage: str, inner_signer: Optional[str] = None) -> Path:
    parent = ARM_ROOTS[arm] / f"fold_{fold}" / f"seed_{seed}"
    if stage == "inner":
        if inner_signer is None:
            raise ValueError("Inner attempt path requires an inner signer.")
        return parent / f"inner_{inner_signer}"
    if stage == "outer":
        return parent / "outer"
    raise ValueError(f"Unknown run stage: {stage}")


def _assert_run_directory(
    run_dir: Path,
    arm: str,
    fold: int,
    seed: int,
    stage: str,
    inner_signer: Optional[str] = None,
) -> None:
    expected_parent = _attempt_parent(arm, fold, seed, stage, inner_signer).resolve()
    if run_dir.resolve().parent != expected_parent:
        raise RuntimeError(f"Run directory does not match its fold/seed/stage identity: {run_dir}")


def _attempt_dirs(parent: Path) -> List[Path]:
    if not parent.exists():
        return []
    return sorted(
        (path for path in parent.iterdir() if path.is_dir() and path.name.startswith("attempt_")),
        key=lambda path: int(path.name.removeprefix("attempt_")),
    )


def _next_attempt(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    attempts = _attempt_dirs(parent)
    numbers = [int(path.name.removeprefix("attempt_")) for path in attempts]
    return parent / f"attempt_{max(numbers, default=0) + 1}"


def _training_loaders(
    train_dataset: Any,
    val_dataset: Optional[Any],
    config: TrainingConfig,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    collator = SequenceBatchCollator(feature_dim=config.input_dim)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        drop_last=False,
        num_workers=0,
    )
    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )
    return train_loader, val_loader


def _train_with_validation(
    config: TrainingConfig,
    train_dataset: Any,
    val_dataset: Any,
    encoder: LabelEncoder,
    run_dir: Path,
) -> Dict[str, Any]:
    if not len(train_dataset) or not len(val_dataset):
        raise RuntimeError("Inner training and closed-set validation data must both be nonempty.")
    config.checkpoint_dir = str(run_dir)
    config.model_name = "best_gru_model.pt"
    config.save(run_dir / "training_config.json")
    encoder.save(run_dir / "label_mapping.json")
    train_loader, val_loader = _training_loaders(train_dataset, val_dataset, config)
    if val_loader is None:
        raise RuntimeError("Inner validation loader was not constructed.")

    model, init_hash = _build_paired_model(config)
    model = model.to(config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history: List[Dict[str, Any]] = []
    started = time.perf_counter()
    checkpoint_path = run_dir / config.model_name

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for batch in train_loader:
            features = batch["features"].to(config.device)
            lengths = batch["lengths"].to(config.device)
            labels = batch["labels"].to(config.device)
            optimizer.zero_grad()
            logits = model(features, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            if config.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            count = int(labels.size(0))
            total_loss += float(loss.item()) * count
            total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
            total_samples += count

        validation = evaluate_model(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=config.device,
            num_classes=encoder.num_classes,
            class_names=encoder.classes_,
        )
        val_f1 = float(validation["macro_f1"])
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(total_samples, 1), 4),
            "train_accuracy": round(total_correct / max(total_samples, 1), 4),
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "val_macro_f1": val_f1,
        }
        history.append(row)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            _atomic_torch_save(
                checkpoint_path,
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config.to_dict(),
                    "model_config": model.get_config(),
                    "best_val_metrics": validation,
                    "num_classes": encoder.num_classes,
                    "classes": encoder.classes_,
                    "initial_shared_state_sha256": init_hash,
                    "pooling_arm": config.pooling_strategy,
                    "run_type": "inner_validation",
                },
            )
        else:
            patience_counter += 1
        if patience_counter >= config.early_stopping_patience:
            break

    elapsed = time.perf_counter() - started
    _atomic_json(run_dir / "training_history.json", history)
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "total_epochs_trained": len(history),
        "training_duration_sec": elapsed,
        "checkpoint_path": str(checkpoint_path),
        "initial_shared_state_sha256": init_hash,
    }


def _train_fixed_epochs(
    config: TrainingConfig,
    train_dataset: Any,
    encoder: LabelEncoder,
    run_dir: Path,
) -> Dict[str, Any]:
    if not len(train_dataset):
        raise RuntimeError("Final outer training dataset is empty.")
    config.checkpoint_dir = str(run_dir)
    config.model_name = "best_gru_model.pt"
    config.save(run_dir / "training_config.json")
    encoder.save(run_dir / "label_mapping.json")
    train_loader, _ = _training_loaders(train_dataset, None, config)
    model, init_hash = _build_paired_model(config)
    model = model.to(config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history: List[Dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for batch in train_loader:
            features = batch["features"].to(config.device)
            lengths = batch["lengths"].to(config.device)
            labels = batch["labels"].to(config.device)
            optimizer.zero_grad()
            logits = model(features, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            if config.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            count = int(labels.size(0))
            total_loss += float(loss.item()) * count
            total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
            total_samples += count
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(total_samples, 1), 4),
                "train_accuracy": round(total_correct / max(total_samples, 1), 4),
            }
        )

    checkpoint_path = run_dir / config.model_name
    _atomic_torch_save(
        checkpoint_path,
        {
            "epoch": config.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config.to_dict(),
            "model_config": model.get_config(),
            "num_classes": encoder.num_classes,
            "classes": encoder.classes_,
            "initial_shared_state_sha256": init_hash,
            "pooling_arm": config.pooling_strategy,
            "run_type": "outer_fixed_epoch",
        },
    )
    elapsed = time.perf_counter() - started
    _atomic_json(run_dir / "training_history.json", history)
    return {
        "training_epochs": config.epochs,
        "training_duration_sec": elapsed,
        "checkpoint_path": str(checkpoint_path),
        "initial_shared_state_sha256": init_hash,
    }


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _validate_shared_checkpoint(
    checkpoint: Dict[str, Any],
    config: TrainingConfig,
    encoder: LabelEncoder,
    expected_hash: str,
    arm: str,
    run_type: str,
) -> List[str]:
    errors: List[str] = []
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict) or model_config.get("pooling_strategy") != arm:
        errors.append("checkpoint model pooling does not match the arm")
    expected_model_config = {
        "input_dim": config.input_dim,
        "hidden_dim": config.hidden_dim,
        "num_layers": config.num_layers,
        "num_classes": config.num_classes,
        "bidirectional": config.bidirectional,
        "dropout": config.dropout,
        "pooling_strategy": arm,
    }
    if model_config != expected_model_config:
        errors.append("checkpoint model architecture differs from the matched 6B configuration")
    if checkpoint.get("pooling_arm") != arm:
        errors.append("checkpoint pooling_arm does not match the arm")
    if checkpoint.get("run_type") != run_type:
        errors.append("checkpoint run_type is invalid")
    if checkpoint.get("classes") != encoder.classes_:
        errors.append("checkpoint classes do not match the training-fitted encoder")
    if checkpoint.get("num_classes") != encoder.num_classes:
        errors.append("checkpoint num_classes do not match the training-fitted encoder")
    if checkpoint.get("config") != config.to_dict():
        errors.append("checkpoint config differs from the expected run config")
    if checkpoint.get("initial_shared_state_sha256") != expected_hash:
        errors.append("shared initialization fingerprint is invalid")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        errors.append("checkpoint model_state_dict is missing")
    else:
        expected_model, _ = _build_paired_model(config)
        expected_state = expected_model.state_dict()
        if set(state) != set(expected_state):
            errors.append("checkpoint parameter set differs from the expected pooling arm")
        else:
            for key, tensor in expected_state.items():
                if tuple(state[key].shape) != tuple(tensor.shape):
                    errors.append(f"checkpoint parameter shape mismatch: {key}")
                    break
    return errors


def _validate_inner_artifacts(
    run_dir: Path,
    config: TrainingConfig,
    encoder: LabelEncoder,
    arm: str,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    required = ("best_gru_model.pt", "training_config.json", "training_history.json", "label_mapping.json")
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        return None, [f"missing {', '.join(missing)}"]
    try:
        saved_config = _read_json(run_dir / "training_config.json")
        history = _read_json(run_dir / "training_history.json")
        label_data = _read_json(run_dir / "label_mapping.json")
        checkpoint = _load_checkpoint(run_dir / "best_gru_model.pt")
    except (OSError, EOFError, json.JSONDecodeError, RuntimeError, TypeError, ValueError) as exc:
        return None, [f"unreadable or partial artifact ({type(exc).__name__}: {exc})"]

    errors: List[str] = []
    if saved_config != config.to_dict():
        errors.append("training config differs from the expected config")
    if label_data.get("classes") != encoder.classes_:
        errors.append("label mapping contains classes outside the training subset")
    if not isinstance(history, list) or not history:
        errors.append("training history is empty or invalid")
        return None, errors
    epochs = [row.get("epoch") for row in history if isinstance(row, dict)]
    if len(epochs) != len(history) or epochs != list(range(1, len(history) + 1)):
        errors.append("training history epochs are not contiguous")
    scores = [row.get("val_macro_f1") for row in history if isinstance(row, dict)]
    if len(scores) != len(history) or any(
        not isinstance(score, (int, float)) or not math.isfinite(float(score)) for score in scores
    ):
        errors.append("validation scores are missing or non-finite")
        return None, errors
    best_row = max(history, key=lambda row: (float(row["val_macro_f1"]), -int(row["epoch"])))
    best_epoch = int(best_row["epoch"])
    best_score = float(best_row["val_macro_f1"])
    expected_hash = _expected_initial_hash(config)
    errors.extend(_validate_shared_checkpoint(checkpoint, config, encoder, expected_hash, arm, "inner_validation"))
    if checkpoint.get("epoch") != best_epoch:
        errors.append("checkpoint epoch does not match best inner validation epoch")
    saved_score = checkpoint.get("best_val_metrics", {}).get("macro_f1")
    if not isinstance(saved_score, (int, float)) or not math.isclose(float(saved_score), best_score, abs_tol=1e-8):
        errors.append("checkpoint score does not match the best history score")
    if errors:
        return None, errors
    result = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "total_epochs_trained": len(history),
        "training_duration_sec": None,
        "checkpoint_path": str(run_dir / "best_gru_model.pt"),
        "initial_shared_state_sha256": expected_hash,
    }
    manifest_path = run_dir / "inner_result.json"
    if manifest_path.is_file():
        try:
            manifest = _read_json(manifest_path)
        except (OSError, json.JSONDecodeError) as exc:
            return None, [f"invalid inner result manifest ({type(exc).__name__}: {exc})"]
        for key in ("best_epoch", "best_val_macro_f1", "total_epochs_trained", "checkpoint_path"):
            if manifest.get(key) != result[key]:
                return None, [f"inner result manifest disagrees on {key}"]
        duration = manifest.get("training_duration_sec")
        if not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or duration < 0:
            return None, ["inner result manifest has invalid training duration"]
        result.update(manifest)
    return result, []


def _inner_result(
    arm: str,
    fold: int,
    seed: int,
    inner_signer: str,
    run_dir: Path,
    train_signers: List[str],
    train_samples: List[Dict[str, Any]],
    all_val_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    encoder: LabelEncoder,
    trained: Dict[str, Any],
) -> Dict[str, Any]:
    excluded = sorted({data_ref._sample_label(sample) for sample in all_val_samples} - set(encoder.classes_))
    result = {
        **trained,
        "run_id": f"{arm}:fold{fold}:seed{seed}:inner{inner_signer}",
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "outer_signer": nested_ref.FOLD_HELDOUT[fold],
        "inner_signer": inner_signer,
        "training_signers": train_signers,
        "training_samples": len(train_samples),
        "training_classes": encoder.num_classes,
        "validation_samples_before_closed_set_filter": len(all_val_samples),
        "validation_samples_used": len(val_samples),
        "validation_samples_excluded_unseen": len(all_val_samples) - len(val_samples),
        "validation_classes_excluded_unseen": excluded,
        "checkpoint_path": str(run_dir / "best_gru_model.pt"),
        "training_config_path": str(run_dir / "training_config.json"),
        "training_history_path": str(run_dir / "training_history.json"),
        "label_mapping_path": str(run_dir / "label_mapping.json"),
        "result_path": str(run_dir / "inner_result.json"),
    }
    return result


def _run_inner(base: Any, arm: str, fold: int, seed: int, inner_signer: str) -> Dict[str, Any]:
    train_signers, train_samples, all_val_samples, encoder, val_samples = nested_ref._inner_data(
        base, fold, seed, inner_signer
    )
    train_dataset = data_ref._subset_dataset(base, train_samples, encoder)
    val_dataset = data_ref._subset_dataset(base, val_samples, encoder)
    parent = _attempt_parent(arm, fold, seed, "inner", inner_signer)

    for run_dir in _attempt_dirs(parent):
        config = _configuration_for_pair(seed, run_dir, encoder.num_classes, arm)
        result, errors = _validate_inner_artifacts(run_dir, config, encoder, arm)
        if result is not None:
            complete = _inner_result(
                arm, fold, seed, inner_signer, run_dir, train_signers, train_samples,
                all_val_samples, val_samples, encoder, result,
            )
            manifest_path = run_dir / "inner_result.json"
            if manifest_path.is_file() and _read_json(manifest_path) != complete:
                print(f"[RESUME] Rejecting inner manifest identity mismatch at {run_dir}")
                continue
            _atomic_json(run_dir / "inner_result.json", complete)
            print(f"[RESUME] Verified {complete['run_id']} at {run_dir}")
            return complete
        print(f"[RESUME] Rejecting incomplete inner run {run_dir}: {'; '.join(errors)}")

    run_dir = _next_attempt(parent)
    config = _configuration_for_pair(seed, run_dir, encoder.num_classes, arm)
    trained = _train_with_validation(config, train_dataset, val_dataset, encoder, run_dir)
    result, errors = _validate_inner_artifacts(run_dir, config, encoder, arm)
    if result is None:
        raise RuntimeError(f"New inner run failed artifact validation at {run_dir}: {'; '.join(errors)}")
    if trained["best_epoch"] != result["best_epoch"] or not math.isclose(
        trained["best_val_macro_f1"], result["best_val_macro_f1"], abs_tol=1e-8
    ):
        raise RuntimeError(f"Training summary disagrees with saved inner run at {run_dir}.")
    result = _inner_result(
        arm, fold, seed, inner_signer, run_dir, train_signers, train_samples,
        all_val_samples, val_samples, encoder, trained,
    )
    _atomic_json(run_dir / "inner_result.json", result)
    return result


def _mean(values: Sequence[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def _std(values: Sequence[float]) -> float:
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _metric_summary(values: Sequence[float]) -> Dict[str, float]:
    return {"mean": _mean(values), "std": _std(values), "count": len(values)}


def _attention_sample_diagnostic(weights: torch.Tensor, length: int, padded_length: int) -> Dict[str, float]:
    valid = weights[:length].detach().cpu().numpy().astype(np.float64, copy=False)
    padded = weights[length:padded_length].detach().cpu()
    if not np.isfinite(valid).all():
        raise RuntimeError("Attention weights contain a non-finite valid-frame value.")
    if padded.numel() and torch.count_nonzero(padded).item() != 0:
        raise RuntimeError("Padded frames received nonzero attention weight.")
    if not math.isclose(float(valid.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-6):
        raise RuntimeError("Valid-frame attention weights do not sum to one.")
    positive = valid[valid > 0]
    entropy = float(-(positive * np.log(positive)).sum())
    sorted_weights = np.sort(valid)[::-1]
    normalized = entropy / math.log(length) if length > 1 else 0.0
    return {
        "entropy_nats": entropy,
        "normalized_entropy": normalized,
        "effective_frames": float(math.exp(entropy)),
        "max_weight": float(sorted_weights[0]),
        "top5_weight_mass": float(sorted_weights[: min(5, length)].sum()),
    }


def _evaluate_outer(
    model: SignBridgeGRUClassifier,
    dataset: Any,
    encoder: LabelEncoder,
    all_class_names: Sequence[str],
    label_key: str,
    arm: str,
    fold: int,
) -> Dict[str, Any]:
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        collate_fn=SequenceBatchCollator(feature_dim=229),
        num_workers=0,
    )
    model.eval()
    predictions: List[Dict[str, Any]] = []
    forward_seconds = 0.0
    with torch.no_grad():
        for batch in loader:
            features = batch["features"]
            lengths = batch["lengths"]
            started = time.perf_counter()
            if arm == "attention":
                logits, attention_weights = model(features, lengths, return_attention=True)
                if attention_weights is None:
                    raise RuntimeError("Attention model did not return attention weights.")
            else:
                logits = model(features, lengths)
                attention_weights = None
            forward_seconds += time.perf_counter() - started
            probabilities = torch.softmax(logits, dim=-1)
            confidence, predicted_ids = probabilities.max(dim=-1)
            for index, predicted_id in enumerate(predicted_ids.tolist()):
                metadata = batch["metadata"][index]
                true_label = str(metadata.get(label_key, "")).strip()
                if not true_label:
                    raise RuntimeError(f"Outer sample lacks the configured label field {label_key!r}.")
                predicted_label = encoder.inverse_transform([int(predicted_id)])[0]
                row: Dict[str, Any] = {
                    "sample_id": str(
                        metadata.get("clip_id")
                        or metadata.get("sample_id")
                        or metadata.get("id")
                        or f"fold{fold}-sample{len(predictions) + index}"
                    ),
                    "signer": str(metadata.get("signer_id", "")).strip(),
                    "true_class": true_label,
                    "predicted_class": predicted_label,
                    "confidence": float(confidence[index].item()),
                }
                if attention_weights is not None:
                    length = int(lengths[index].item())
                    diagnostics = _attention_sample_diagnostic(
                        attention_weights[index, :, 0], length, int(attention_weights.shape[1])
                    )
                    row["attention_diagnostics"] = diagnostics
                predictions.append(row)
    if not predictions:
        raise RuntimeError(f"Outer fold {fold} has no evaluation samples.")
    true_labels = [row["true_class"] for row in predictions]
    predicted_labels = [row["predicted_class"] for row in predictions]
    full_metrics = data_ref._independent_metrics(true_labels, predicted_labels, all_class_names)
    shared_names = sorted(set(true_labels) | set(predicted_labels))
    shared_metrics = data_ref._independent_metrics(
        true_labels, predicted_labels, shared_names, active_names=shared_names
    )
    shared_samples = [row for row in predictions if row["true_class"] in encoder.label_to_id]
    unseen_samples = [row for row in predictions if row["true_class"] not in encoder.label_to_id]
    unseen_names = sorted({row["true_class"] for row in unseen_samples})
    unseen_metrics = data_ref._independent_metrics(
        [row["true_class"] for row in unseen_samples],
        [row["predicted_class"] for row in unseen_samples],
        unseen_names,
        active_names=unseen_names,
    )
    return {
        "sample_count": len(predictions),
        "all_class_names": list(all_class_names),
        "shared_class_sample_count": len(shared_samples),
        "unseen_class_sample_count": len(unseen_samples),
        "shared_class_correct": sum(row["true_class"] == row["predicted_class"] for row in shared_samples),
        "full_class_correct": sum(row["true_class"] == row["predicted_class"] for row in predictions),
        "unseen_class_correct": sum(row["true_class"] == row["predicted_class"] for row in unseen_samples),
        "shared_class_accuracy": shared_metrics["accuracy"],
        "full_class_accuracy": full_metrics["accuracy"],
        "unseen_class_accuracy": unseen_metrics["accuracy"],
        "shared_active_macro_f1": shared_metrics["active_macro_f1"],
        "full_active_macro_f1": full_metrics["active_macro_f1"],
        "full_metrics": full_metrics,
        "shared_metrics": shared_metrics,
        "unseen_metrics": unseen_metrics,
        "forward_inference_seconds": forward_seconds,
        "predictions": predictions,
    }


def _outer_manifest_is_valid(
    run_dir: Path,
    config: TrainingConfig,
    encoder: LabelEncoder,
    arm: str,
    fold: int,
    seed: int,
    epochs: int,
    inner_results: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    required = (
        "best_gru_model.pt",
        "training_config.json",
        "training_history.json",
        "label_mapping.json",
        "outer_result.json",
    )
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        return None, [f"missing {', '.join(missing)}"]
    try:
        saved_config = _read_json(run_dir / "training_config.json")
        history = _read_json(run_dir / "training_history.json")
        label_data = _read_json(run_dir / "label_mapping.json")
        result = _read_json(run_dir / "outer_result.json")
        checkpoint = _load_checkpoint(run_dir / "best_gru_model.pt")
    except (OSError, EOFError, json.JSONDecodeError, RuntimeError, TypeError, ValueError) as exc:
        return None, [f"unreadable or partial outer artifact ({type(exc).__name__}: {exc})"]
    errors: List[str] = []
    if saved_config != config.to_dict():
        errors.append("outer training config does not match")
    if label_data.get("classes") != encoder.classes_:
        errors.append("outer label mapping differs from the development-only encoder")
    if not isinstance(history, list) or [row.get("epoch") for row in history] != list(range(1, epochs + 1)):
        errors.append("outer training history does not contain exactly the predetermined epochs")
    expected_hash = _expected_initial_hash(config)
    errors.extend(_validate_shared_checkpoint(checkpoint, config, encoder, expected_hash, arm, "outer_fixed_epoch"))
    if checkpoint.get("epoch") != epochs:
        errors.append("final checkpoint epoch differs from the predetermined duration")
    if result.get("arm") != arm or result.get("fold") != fold or result.get("seed") != seed:
        errors.append("outer result identity does not match its directory")
    if result.get("training_epochs") != epochs:
        errors.append("outer result duration does not match the selected epoch count")
    if result.get("outer_signer") != nested_ref.FOLD_HELDOUT[fold]:
        errors.append("outer result signer does not match its fold")
    if set(result.get("development_signers", [])) != set(nested_ref.FOLD_TRAINSIGNERS[fold]):
        errors.append("outer result development signers do not match its fold")
    if result.get("development_classes") != encoder.classes_:
        errors.append("outer result development vocabulary differs from its encoder")
    duration = result.get("training_duration_sec")
    if not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or duration < 0:
        errors.append("outer result training duration is invalid")
    expected_inner = [
        {
            "inner_signer": row["inner_signer"],
            "best_epoch": row["best_epoch"],
            "best_val_macro_f1": row["best_val_macro_f1"],
            "validation_samples_used": row["validation_samples_used"],
            "validation_samples_excluded_unseen": row["validation_samples_excluded_unseen"],
            "training_signers": row["training_signers"],
            "checkpoint_path": row["checkpoint_path"],
        }
        for row in inner_results
    ]
    if result.get("selected_inner_epochs") != expected_inner:
        errors.append("outer result inner selection records differ from verified inner runs")
    if result.get("inner_runs") != inner_results:
        errors.append("outer result does not embed the verified complete inner run manifests")
    if result.get("initial_shared_state_sha256") != expected_hash:
        errors.append("outer result initialization fingerprint is invalid")
    expected_paths = {
        "checkpoint_path": str(run_dir / "best_gru_model.pt"),
        "training_config_path": str(run_dir / "training_config.json"),
        "training_history_path": str(run_dir / "training_history.json"),
        "label_mapping_path": str(run_dir / "label_mapping.json"),
        "result_path": str(run_dir / "outer_result.json"),
    }
    if any(result.get(key) != value for key, value in expected_paths.items()):
        errors.append("outer result artifact paths do not match its unique run directory")
    evaluation = result.get("outer_evaluation")
    if not isinstance(evaluation, dict):
        errors.append("outer evaluation metrics are missing")
    elif not _verify_saved_evaluation(evaluation, encoder, result.get("outer_signer")):
        errors.append("outer evaluation predictions or metrics fail independent recomputation")
    if errors:
        return None, errors
    return result, []


def _verify_saved_evaluation(
    evaluation: Dict[str, Any],
    encoder: LabelEncoder,
    outer_signer: Any,
) -> bool:
    predictions = evaluation.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        return False
    if any(row.get("signer") != outer_signer for row in predictions):
        return False
    class_names = evaluation.get("all_class_names")
    if not isinstance(class_names, list) or not class_names:
        return False
    if any(row.get("true_class") not in class_names or row.get("predicted_class") not in class_names for row in predictions):
        return False
    true_labels = [row["true_class"] for row in predictions]
    predicted_labels = [row["predicted_class"] for row in predictions]
    full = data_ref._independent_metrics(true_labels, predicted_labels, class_names)
    shared_names = sorted(set(true_labels) | set(predicted_labels))
    shared = data_ref._independent_metrics(true_labels, predicted_labels, shared_names, active_names=shared_names)
    unseen_indices = [i for i, label in enumerate(true_labels) if label not in encoder.label_to_id]
    unseen_names = sorted({true_labels[i] for i in unseen_indices})
    unseen = data_ref._independent_metrics(
        [true_labels[i] for i in unseen_indices],
        [predicted_labels[i] for i in unseen_indices],
        unseen_names,
        active_names=unseen_names,
    )
    if len(predictions) != evaluation.get("sample_count"):
        return False
    if sum(label in encoder.label_to_id for label in true_labels) != evaluation.get("shared_class_sample_count"):
        return False
    if len(unseen_indices) != evaluation.get("unseen_class_sample_count"):
        return False
    if full["accuracy"] != evaluation.get("full_class_accuracy"):
        return False
    if shared["accuracy"] != evaluation.get("shared_class_accuracy"):
        return False
    if full != evaluation.get("full_metrics"):
        return False
    if shared != evaluation.get("shared_metrics"):
        return False
    if unseen != evaluation.get("unseen_metrics"):
        return False
    if full["accuracy"] != evaluation.get("full_class_accuracy"):
        return False
    if shared["accuracy"] != evaluation.get("shared_class_accuracy"):
        return False
    if unseen["accuracy"] != evaluation.get("unseen_class_accuracy"):
        return False
    if full["active_macro_f1"] != evaluation.get("full_active_macro_f1"):
        return False
    if shared["active_macro_f1"] != evaluation.get("shared_active_macro_f1"):
        return False
    if sum(a == b for a, b in zip(true_labels, predicted_labels)) != evaluation.get("full_class_correct"):
        return False
    if sum(
        row["true_class"] == row["predicted_class"] and row["true_class"] in encoder.label_to_id
        for row in predictions
    ) != evaluation.get("shared_class_correct"):
        return False
    if sum(
        row["true_class"] == row["predicted_class"] and row["true_class"] not in encoder.label_to_id
        for row in predictions
    ) != evaluation.get("unseen_class_correct"):
        return False
    return True


def _run_outer(
    base: Any,
    arm: str,
    fold: int,
    seed: int,
    inner_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    outer_signer = nested_ref.FOLD_HELDOUT[fold]
    dev_signers = nested_ref.FOLD_TRAINSIGNERS[fold]
    if outer_signer in dev_signers or set(dev_signers) != EXPECTED_SIGNERS - {outer_signer}:
        raise RuntimeError(f"Invalid outer development signers for fold {fold}.")
    selection = nested_ref._derive_selection_rule(inner_results)
    train_samples = nested_ref._samples_for_signers(base, dev_signers)
    heldout_samples = nested_ref._samples_for_signer(base, outer_signer)
    if {data_ref._signer_of(sample) for sample in train_samples} != set(dev_signers):
        raise RuntimeError("Final outer training includes unexpected signers.")
    if {data_ref._signer_of(sample) for sample in heldout_samples} != {outer_signer}:
        raise RuntimeError("Outer evaluation data includes unexpected signers.")
    if {data_ref._signer_of(sample) for sample in train_samples} & {outer_signer}:
        raise RuntimeError("Outer signer entered final training.")
    encoder = LabelEncoder().fit([data_ref._sample_label(sample) for sample in train_samples])
    train_dataset = data_ref._subset_dataset(base, train_samples, encoder)
    heldout_dataset = data_ref._subset_dataset(base, heldout_samples, None)
    parent = _attempt_parent(arm, fold, seed, "outer")
    for run_dir in _attempt_dirs(parent):
        config = _configuration_for_pair(seed, run_dir, encoder.num_classes, arm, selection["training_epochs"])
        result, errors = _outer_manifest_is_valid(
            run_dir, config, encoder, arm, fold, seed, selection["training_epochs"], inner_results
        )
        if result is not None:
            print(f"[RESUME] Verified {arm}:fold{fold}:seed{seed}:outer at {run_dir}")
            return result
        print(f"[RESUME] Rejecting incomplete outer run {run_dir}: {'; '.join(errors)}")

    run_dir = _next_attempt(parent)
    config = _configuration_for_pair(seed, run_dir, encoder.num_classes, arm, selection["training_epochs"])
    trained = _train_fixed_epochs(config, train_dataset, encoder, run_dir)
    checkpoint = _load_checkpoint(Path(trained["checkpoint_path"]))
    model = SignBridgeGRUClassifier.from_config(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    all_class_names = sorted({data_ref._sample_label(sample) for sample in base.samples})
    evaluation = _evaluate_outer(
        model, heldout_dataset, encoder, all_class_names, base.label_key, arm, fold
    )
    result = {
        "run_id": f"{arm}:fold{fold}:seed{seed}:outer",
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "outer_signer": outer_signer,
        "development_signers": dev_signers,
        "development_samples": len(train_samples),
        "development_classes": encoder.classes_,
        "selected_inner_epochs": [
            {
                "inner_signer": row["inner_signer"],
                "best_epoch": row["best_epoch"],
                "best_val_macro_f1": row["best_val_macro_f1"],
                "validation_samples_used": row["validation_samples_used"],
                "validation_samples_excluded_unseen": row["validation_samples_excluded_unseen"],
                "training_signers": row["training_signers"],
                "checkpoint_path": row["checkpoint_path"],
            }
            for row in inner_results
        ],
        "inner_runs": inner_results,
        "median_best_epoch": selection["median_best_epoch"],
        "training_epochs": selection["training_epochs"],
        "epoch_rounding_rule": selection["rounding_rule"],
        "training_duration_sec": trained["training_duration_sec"],
        "initial_shared_state_sha256": trained["initial_shared_state_sha256"],
        "checkpoint_path": trained["checkpoint_path"],
        "training_config_path": str(run_dir / "training_config.json"),
        "training_history_path": str(run_dir / "training_history.json"),
        "label_mapping_path": str(run_dir / "label_mapping.json"),
        "result_path": str(run_dir / "outer_result.json"),
        "outer_evaluation": evaluation,
    }
    _atomic_json(run_dir / "outer_result.json", result)
    validated, errors = _outer_manifest_is_valid(
        run_dir, config, encoder, arm, fold, seed, selection["training_epochs"], inner_results
    )
    if validated is None:
        raise RuntimeError(f"New outer run failed validation at {run_dir}: {'; '.join(errors)}")
    return result


def _write_progress(status: str, completed: Dict[str, Any], started_at: str) -> None:
    payload = {
        "experiment": "6F",
        "status": status,
        "started_at": started_at,
        "updated_at": _utc_now(),
        "training_processes_at_a_time": 1,
        "torch_cpu_threads": torch.get_num_threads(),
        "seeds": list(SEEDS),
        "outer_folds": 5,
        "inner_runs_per_outer": 4,
        "expected_fits_per_arm": 125,
        "signer_7_accessed": False,
        "test_partition_accessed": False,
        "completed": completed,
        "arm_roots": {arm: str(path) for arm, path in ARM_ROOTS.items()},
    }
    _atomic_json(PROGRESS_PATH, payload)


def _run_counts(runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]]) -> Dict[str, Any]:
    counts: Dict[str, Any] = {}
    for arm in ARMS:
        arm_runs = runs.get(arm, {})
        inner = sum(len(run.get("selected_inner_epochs", [])) for seeds in arm_runs.values() for run in seeds.values())
        outer = sum(1 for seeds in arm_runs.values() for run in seeds.values() if run)
        counts[arm] = {"outer_runs": outer, "inner_runs": inner, "total_fits": outer + inner}
    return counts


def _metric_value(run: Dict[str, Any], name: str) -> float:
    evaluation = run["outer_evaluation"]
    if name == "shared_accuracy":
        return float(evaluation["shared_class_accuracy"])
    if name == "full_accuracy":
        return float(evaluation["full_class_accuracy"])
    if name == "shared_active_macro_f1":
        return float(evaluation["shared_active_macro_f1"])
    if name == "full_active_macro_f1":
        return float(evaluation["full_active_macro_f1"])
    raise KeyError(name)


def _aggregate_arm(arm_runs: Dict[int, Dict[int, Dict[str, Any]]]) -> Dict[str, Any]:
    outer_runs = [run for fold_runs in arm_runs.values() for run in fold_runs.values()]
    shared_correct = sum(run["outer_evaluation"]["shared_class_correct"] for run in outer_runs)
    shared_count = sum(run["outer_evaluation"]["shared_class_sample_count"] for run in outer_runs)
    full_correct = sum(run["outer_evaluation"]["full_class_correct"] for run in outer_runs)
    full_count = sum(run["outer_evaluation"]["sample_count"] for run in outer_runs)
    unseen_correct = sum(run["outer_evaluation"]["unseen_class_correct"] for run in outer_runs)
    unseen_count = sum(run["outer_evaluation"]["unseen_class_sample_count"] for run in outer_runs)
    metrics = ("shared_accuracy", "full_accuracy", "shared_active_macro_f1", "full_active_macro_f1")
    by_fold: Dict[str, Any] = {}
    by_signer: Dict[str, Any] = {}
    for fold, fold_runs in sorted(arm_runs.items()):
        values = {metric: [_metric_value(run, metric) for run in fold_runs.values()] for metric in metrics}
        outer = next(iter(fold_runs.values()))["outer_signer"]
        by_fold[str(fold)] = {
            "outer_signer": outer,
            "runs": len(fold_runs),
            "metrics": {metric: _metric_summary(rows) for metric, rows in values.items()},
        }
        by_signer[outer] = by_fold[str(fold)]
    by_seed: Dict[str, Any] = {}
    for seed in SEEDS:
        seed_runs = [fold_runs[seed] for fold_runs in arm_runs.values() if seed in fold_runs]
        by_seed[str(seed)] = {
            "runs": len(seed_runs),
            "metrics": {
                metric: _metric_summary([_metric_value(run, metric) for run in seed_runs])
                for metric in metrics
            },
        }
    per_class_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"support": 0, "correct": 0})
    for run in outer_runs:
        for row in run["outer_evaluation"]["predictions"]:
            entry = per_class_counts[row["true_class"]]
            entry["support"] += 1
            entry["correct"] += int(row["true_class"] == row["predicted_class"])
    per_class = {
        label: {
            **counts,
            "accuracy": counts["correct"] / counts["support"] if counts["support"] else 0.0,
        }
        for label, counts in sorted(per_class_counts.items())
    }
    durations: List[float] = []
    timing_available = True
    for run in outer_runs:
        run_duration_values = [run.get("training_duration_sec")]
        run_duration_values.extend(row.get("training_duration_sec") for row in run.get("inner_runs", []))
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < 0
            for value in run_duration_values
        ):
            timing_available = False
            break
        durations.append(sum(float(value) for value in run_duration_values))
    total_training_seconds = sum(durations) if timing_available else None
    mean_training_seconds = _mean(durations) if timing_available and durations else None
    inference_seconds = sum(
        float(run["outer_evaluation"]["forward_inference_seconds"]) for run in outer_runs
    )
    return {
        "outer_runs": len(outer_runs),
        "inner_runs": sum(len(run["selected_inner_epochs"]) for run in outer_runs),
        "total_fits": len(outer_runs) + sum(len(run["selected_inner_epochs"]) for run in outer_runs),
        "pooled": {
            "shared_class_correct": shared_correct,
            "shared_class_support": shared_count,
            "shared_class_accuracy": shared_correct / shared_count if shared_count else 0.0,
            "full_class_correct": full_correct,
            "full_class_support": full_count,
            "full_class_accuracy": full_correct / full_count if full_count else 0.0,
            "unseen_class_correct": unseen_correct,
            "unseen_class_support": unseen_count,
            "unseen_class_accuracy": unseen_correct / unseen_count if unseen_count else 0.0,
        },
        "run_level_metrics": {
            metric: _metric_summary([_metric_value(run, metric) for run in outer_runs])
            for metric in metrics
        },
        "per_fold": by_fold,
        "per_signer": by_signer,
        "per_seed": by_seed,
        "seed_aggregate": {
            metric: _metric_summary([by_seed[str(seed)]["metrics"][metric]["mean"] for seed in SEEDS])
            for metric in metrics
        },
        "per_class_full": per_class,
        "timing": {
            "total_training_seconds_all_fits": total_training_seconds,
            "mean_training_seconds_per_outer_run_including_its_inner_fits": mean_training_seconds,
            "total_outer_forward_inference_seconds": inference_seconds,
            "mean_outer_forward_inference_seconds_per_run": inference_seconds / len(outer_runs)
            if outer_runs
            else 0.0,
        },
    }


def _paired_comparison(
    runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]],
) -> Dict[str, Any]:
    mean_runs = runs["mean"]
    attention_runs = runs["attention"]
    metrics = ("shared_accuracy", "full_accuracy", "shared_active_macro_f1", "full_active_macro_f1")
    differences: Dict[str, List[float]] = {metric: [] for metric in metrics}
    by_fold: Dict[str, Any] = {}
    by_seed: Dict[str, Any] = {}
    signer_differences: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for fold in sorted(mean_runs):
        by_fold[str(fold)] = {}
        for seed in SEEDS:
            control = mean_runs[fold][seed]
            experimental = attention_runs[fold][seed]
            control_eval = control["outer_evaluation"]
            experimental_eval = experimental["outer_evaluation"]
            control_keys = [
                (r["sample_id"], r["signer"], r["true_class"])
                for r in control_eval["predictions"]
            ]
            experimental_keys = [
                (r["sample_id"], r["signer"], r["true_class"])
                for r in experimental_eval["predictions"]
            ]
            if control_keys != experimental_keys:
                raise RuntimeError(f"Unmatched outer sample order for fold {fold}, seed {seed}.")
            for key, control_value, attention_value in (
                ("shared_class_sample_count", control_eval["shared_class_sample_count"], experimental_eval["shared_class_sample_count"]),
                ("sample_count", control_eval["sample_count"], experimental_eval["sample_count"]),
            ):
                if control_value != attention_value:
                    raise RuntimeError(f"Matched arms disagree on {key} at fold {fold}, seed {seed}.")
            metrics_for_run = {}
            for metric in metrics:
                difference = _metric_value(experimental, metric) - _metric_value(control, metric)
                differences[metric].append(difference)
                metrics_for_run[metric] = difference
                signer_differences[control["outer_signer"]][metric].append(difference)
            by_fold[str(fold)][str(seed)] = metrics_for_run
    for seed in SEEDS:
        by_seed[str(seed)] = {
            metric: _mean([by_fold[str(fold)][str(seed)][metric] for fold in sorted(mean_runs)])
            for metric in metrics
        }

    shared_correct = {
        arm: sum(
            run["outer_evaluation"]["shared_class_correct"]
            for fold_runs in runs[arm].values()
            for run in fold_runs.values()
        )
        for arm in ARMS
    }
    shared_support = {
        arm: sum(
            run["outer_evaluation"]["shared_class_sample_count"]
            for fold_runs in runs[arm].values()
            for run in fold_runs.values()
        )
        for arm in ARMS
    }
    full_accuracy = {
        arm: _aggregate_arm(runs[arm])["pooled"]["full_class_accuracy"] for arm in ARMS
    }
    per_signer = {
        signer: {
            metric: _metric_summary(values)
            for metric, values in metric_values.items()
        }
        for signer, metric_values in signer_differences.items()
    }
    return {
        "direction": "attention_minus_mean",
        "primary_pooled_shared_accuracy_difference": (
            shared_correct["attention"] / shared_support["attention"]
            - shared_correct["mean"] / shared_support["mean"]
        ),
        "pooled_shared_accuracy_arm_values": {
            arm: shared_correct[arm] / shared_support[arm] if shared_support[arm] else 0.0
            for arm in ARMS
        },
        "pooled_full_accuracy_difference": full_accuracy["attention"] - full_accuracy["mean"],
        "mean_paired_run_difference": {
            metric: _metric_summary(values) for metric, values in differences.items()
        },
        "mean_paired_seed_difference": {
            metric: _metric_summary([by_seed[str(seed)][metric] for seed in SEEDS])
            for metric in metrics
        },
        "per_fold_seed_differences": by_fold,
        "per_seed_mean_differences": by_seed,
        "per_signer_differences": per_signer,
        "mean_across_signer_shared_accuracy_difference": _mean(
            [per_signer[signer]["shared_accuracy"]["mean"] for signer in sorted(per_signer)]
        ),
        "signer_level_shared_accuracy_difference_std": _std(
            [per_signer[signer]["shared_accuracy"]["mean"] for signer in sorted(per_signer)]
        ),
        "statistical_significance_claimed": False,
    }


def _verify_pair_initializations(runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]]) -> None:
    if set(runs) != set(ARMS):
        raise RuntimeError("Both model arms are required.")
    for fold in range(1, 6):
        for seed in SEEDS:
            control = runs["mean"][fold][seed]
            experimental = runs["attention"][fold][seed]
            if control["initial_shared_state_sha256"] != experimental["initial_shared_state_sha256"]:
                raise RuntimeError(f"Shared initial parameters mismatch at fold {fold}, seed {seed}.")
            if control["outer_signer"] != experimental["outer_signer"]:
                raise RuntimeError("Matched arms have different outer signers.")


def _collect_runs(base: Any, started_at: str) -> Dict[str, Dict[int, Dict[int, Dict[str, Any]]]]:
    runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]] = {arm: {} for arm in ARMS}
    completed: Dict[str, Dict[str, int]] = {
        arm: {"outer_runs": 0, "inner_runs": 0, "total_fits": 0} for arm in ARMS
    }
    _write_progress("in_progress", completed, started_at)
    for arm in ARMS:
        for fold in range(1, 6):
            runs[arm][fold] = {}
            for seed in SEEDS:
                inner_results = []
                for inner_signer in nested_ref.FOLD_TRAINSIGNERS[fold]:
                    inner_result = _run_inner(base, arm, fold, seed, inner_signer)
                    inner_results.append(inner_result)
                    completed[arm]["inner_runs"] += 1
                    completed[arm]["total_fits"] += 1
                    print(
                        f"[INNER COMPLETE] {inner_result['run_id']}: "
                        f"epoch={inner_result['best_epoch']}, "
                        f"val_macro_f1={inner_result['best_val_macro_f1']:.4f}"
                    )
                    _write_progress("in_progress", completed, started_at)
                outer_result = _run_outer(base, arm, fold, seed, inner_results)
                runs[arm][fold][seed] = outer_result
                completed[arm]["outer_runs"] += 1
                completed[arm]["total_fits"] += 1
                _write_progress("in_progress", completed, started_at)
                print(
                    f"[COMPLETE] {arm} fold={fold} seed={seed}: "
                    f"inner epochs={[row['best_epoch'] for row in inner_results]}, "
                    f"outer epoch={outer_result['training_epochs']}"
                )
    return runs


def _format_pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def _build_report(payload: Dict[str, Any]) -> str:
    arms = payload["arms"]
    comparisons = payload["paired_comparison"]
    lines = [
        "# Experiment 6F — Attention vs. Mean Pooling",
        "",
        "## Research question and conclusion",
        "",
        "This controlled comparison asks whether replacing masked mean pooling with masked temporal attention pooling changes cross-signer generalization under the corrected nested signer-held-out protocol. No performance gain was assumed.",
        "",
        payload["conclusion"],
        "",
        "The primary comparison is the paired difference in pooled shared-class accuracy (attention minus mean). It is descriptive: the five signer folds, not the individual clips, are the independent generalization units. No significance claim is made.",
        "",
        "## Protocol and controlled model difference",
        "",
        "- Both arms use the saved Experiment 3A configuration used by corrected Experiment 6B, the same 229-dimensional inputs, one-layer bidirectional GRU, hidden size 128 per direction, classifier, optimizer, loss, batch size, regularization, and CPU execution.",
        "- The only intended architecture change is temporal pooling: masked mean versus masked learned attention. Both produce a 256-dimensional pooled vector.",
        "- Shared projection, GRU, and classifier parameters are copied from the same-seed canonical mean model into the attention model. Only the attention scorer is additional. The runner records a SHA-256 fingerprint and verifies paired fingerprints.",
        "- Five outer folds (Signers 1–5), five seeds (42, 7, 21, 123, 2026), and four inner signer validations per outer run are used independently for each arm.",
        "- The outer signer is excluded from all inner training and validation and from final training. Each inner encoder is fit only on its training subset; inner validation samples with unseen labels are excluded from closed-set selection.",
        "- Each arm selects its own duration by the median of four inner best epochs, rounded to the nearest integer with exact halves rounded up. A fresh model is trained on all four development signers for that duration; outer evaluation occurs only afterward.",
        "- Runs are sequential, resumable, and saved independently. A completed run is reused only after checkpoint, config, history, label mapping, identity, and metric validation.",
        "",
        "### Pooling equations",
        "",
        "For valid frame representations `h_t` and sequence length `L`, masked mean pooling is `z = (1/L) Σ[t=1..L] h_t`. The existing linear scorer computes `e_t = wᵀ h_t + b`, `α_t = softmax(e_t)` over valid frames only, and `z = Σ[t=1..L] α_t h_t`. Padded logits are masked to negative infinity before softmax, giving padded frames zero weight; the implementation checks valid weights sum to one.",
        "",
        "## Data isolation and completion",
        "",
        f"- Training metadata and tensors were restricted to Signers 1–5. Signer 6, Signer 7, and all test partitions were not used.",
        f"- Completion: mean {arms['mean']['total_fits']}/125 fits ({arms['mean']['outer_runs']}/25 outer, {arms['mean']['inner_runs']}/100 inner); attention {arms['attention']['total_fits']}/125 fits ({arms['attention']['outer_runs']}/25 outer, {arms['attention']['inner_runs']}/100 inner).",
        "- Per-run configuration, histories, label mappings, checkpoints, and result manifests are retained under the separate `models/checkpoints/exp6f_mean/` and `models/checkpoints/exp6f_attention/` roots.",
        "",
        "## Primary and secondary metrics",
        "",
        "| Metric | Mean pooling | Attention pooling | Attention − mean |",
        "|---|---:|---:|---:|",
        f"| Pooled shared-class accuracy | {arms['mean']['pooled']['shared_class_correct']}/{arms['mean']['pooled']['shared_class_support']} ({_format_pct(arms['mean']['pooled']['shared_class_accuracy'])}) | {arms['attention']['pooled']['shared_class_correct']}/{arms['attention']['pooled']['shared_class_support']} ({_format_pct(arms['attention']['pooled']['shared_class_accuracy'])}) | {100 * comparisons['primary_pooled_shared_accuracy_difference']:+.2f} pp |",
        f"| Pooled full-class accuracy | {arms['mean']['pooled']['full_class_correct']}/{arms['mean']['pooled']['full_class_support']} ({_format_pct(arms['mean']['pooled']['full_class_accuracy'])}) | {arms['attention']['pooled']['full_class_correct']}/{arms['attention']['pooled']['full_class_support']} ({_format_pct(arms['attention']['pooled']['full_class_accuracy'])}) | {100 * comparisons['pooled_full_accuracy_difference']:+.2f} pp |",
        f"| Pooled unseen-class accuracy | {arms['mean']['pooled']['unseen_class_correct']}/{arms['mean']['pooled']['unseen_class_support']} ({_format_pct(arms['mean']['pooled']['unseen_class_accuracy'])}) | {arms['attention']['pooled']['unseen_class_correct']}/{arms['attention']['pooled']['unseen_class_support']} ({_format_pct(arms['attention']['pooled']['unseen_class_accuracy'])}) | — |",
        f"| Mean run-level shared active macro-F1 | {arms['mean']['run_level_metrics']['shared_active_macro_f1']['mean']:.4f} ± {arms['mean']['run_level_metrics']['shared_active_macro_f1']['std']:.4f} | {arms['attention']['run_level_metrics']['shared_active_macro_f1']['mean']:.4f} ± {arms['attention']['run_level_metrics']['shared_active_macro_f1']['std']:.4f} | {comparisons['mean_paired_run_difference']['shared_active_macro_f1']['mean']:+.4f} |",
        f"| Mean run-level full active macro-F1 | {arms['mean']['run_level_metrics']['full_active_macro_f1']['mean']:.4f} ± {arms['mean']['run_level_metrics']['full_active_macro_f1']['std']:.4f} | {arms['attention']['run_level_metrics']['full_active_macro_f1']['mean']:.4f} ± {arms['attention']['run_level_metrics']['full_active_macro_f1']['std']:.4f} | {comparisons['mean_paired_run_difference']['full_active_macro_f1']['mean']:+.4f} |",
        "",
        "### Reference against corrected Experiment 6B",
        "",
        f"The saved corrected 6B aggregate is {payload['corrected_6b_reference']['shared_class_correct']}/{payload['corrected_6b_reference']['shared_class_support']} ({_format_pct(payload['corrected_6b_reference']['pooled_shared_class_accuracy'])}) shared-class accuracy and {payload['corrected_6b_reference']['full_class_correct']}/{payload['corrected_6b_reference']['full_class_support']} ({_format_pct(payload['corrected_6b_reference']['pooled_full_class_accuracy'])}) full-class accuracy. The 6F mean control differs by {100 * payload['mean_control_vs_corrected_6b']['shared_accuracy_difference_from_corrected_6b']:+.2f} pp shared and {100 * payload['mean_control_vs_corrected_6b']['full_accuracy_difference_from_corrected_6b']:+.2f} pp full. This is a descriptive consistency check, not an additional model comparison.",
        "",
        "",
        "The pooled accuracy denominators count each held-out recording once per seed. They are repeated predictions of the same signer recordings, not independent samples. Macro-F1 summaries are means and sample standard deviations across run-level metrics.",
        "",
        "## Per-signer outer-fold results",
        "",
        "| Held-out signer | Mean shared accuracy (mean ± SD across seeds) | Attention shared accuracy (mean ± SD across seeds) | Paired difference | Mean shared active macro-F1 | Attention shared active macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fold in sorted(arms["mean"]["per_fold"], key=int):
        mean_fold = arms["mean"]["per_fold"][fold]
        attn_fold = arms["attention"]["per_fold"][fold]
        mean_m = mean_fold["metrics"]["shared_accuracy"]
        attn_m = attn_fold["metrics"]["shared_accuracy"]
        paired = comparisons["per_fold_seed_differences"][fold]
        delta = _mean([row["shared_accuracy"] for row in paired.values()])
        lines.append(
            f"| Signer {mean_fold['outer_signer']} | {mean_m['mean']:.4f} ± {mean_m['std']:.4f} | "
            f"{attn_m['mean']:.4f} ± {attn_m['std']:.4f} | {delta:+.4f} | "
            f"{mean_fold['metrics']['shared_active_macro_f1']['mean']:.4f} | "
            f"{attn_fold['metrics']['shared_active_macro_f1']['mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Seed-level metrics",
            "",
            "| Seed | Mean shared accuracy across folds | Attention shared accuracy across folds | Paired difference | Mean shared active macro-F1 | Attention shared active macro-F1 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for seed in SEEDS:
        mean_seed = arms["mean"]["per_seed"][str(seed)]["metrics"]
        attn_seed = arms["attention"]["per_seed"][str(seed)]["metrics"]
        delta = comparisons["per_seed_mean_differences"][str(seed)]["shared_accuracy"]
        lines.append(
            f"| {seed} | {mean_seed['shared_accuracy']['mean']:.4f} | "
            f"{attn_seed['shared_accuracy']['mean']:.4f} | {delta:+.4f} | "
            f"{mean_seed['shared_active_macro_f1']['mean']:.4f} | "
            f"{attn_seed['shared_active_macro_f1']['mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Inner selection and outer training duration",
            "",
            "Each row lists the four inner best epochs and validation macro-F1 scores, the median, and the final fixed outer-training duration. These values are selected independently for each arm using only inner signer-validation data.",
            "",
            "| Arm | Fold | Seed | Inner signer: epoch / validation macro-F1 | Median epoch | Final epochs |",
            "|---|---:|---:|---|---:|---:|",
        ]
    )
    for arm in ARMS:
        for fold in sorted(payload["runs"][arm], key=int):
            for seed in SEEDS:
                run = payload["runs"][arm][fold][str(seed)]
                inner = ", ".join(
                    f"{row['inner_signer']}: {row['best_epoch']} / {row['best_val_macro_f1']:.4f}"
                    for row in run["selected_inner_epochs"]
                )
                lines.append(
                    f"| {arm} | {fold} | {seed} | {inner} | {run['median_best_epoch']} | {run['training_epochs']} |"
                )
    lines.extend(
        [
            "",
            "## Per-class results",
            "",
            "Support counts include the same held-out recordings repeated across the five seeds. These counts describe the evaluation runs and must not be interpreted as independent observations.",
            "",
            "| Class | Mean correct / support | Mean accuracy | Attention correct / support | Attention accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    class_names = sorted(set(arms["mean"]["per_class_full"]) | set(arms["attention"]["per_class_full"]))
    for label in class_names:
        mean_row = arms["mean"]["per_class_full"].get(label, {"correct": 0, "support": 0, "accuracy": 0.0})
        attn_row = arms["attention"]["per_class_full"].get(label, {"correct": 0, "support": 0, "accuracy": 0.0})
        lines.append(
            f"| {label} | {mean_row['correct']} / {mean_row['support']} | {mean_row['accuracy']:.4f} | "
            f"{attn_row['correct']} / {attn_row['support']} | {attn_row['accuracy']:.4f} |"
        )
    if arms["attention"].get("attention_diagnostics"):
        lines.extend(
            [
                "",
                "## Attention diagnostics",
                "",
                "Diagnostics are computed only over valid frames. Padded-frame weights were checked to be exactly zero and valid weights to sum to one. Entropy is in nats; normalized entropy is divided by `log(sequence_length)` (zero for a one-frame sequence); effective frames is `exp(entropy)`. Concentration metrics are descriptive and do not establish semantic attention.",
                "",
                "| Held-out signer | Mean entropy (nats) | Mean normalized entropy | Mean effective frames | Mean max weight | Mean top-5 mass |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for signer, stats in sorted(arms["attention"]["attention_diagnostics"]["per_signer"].items()):
            lines.append(
                f"| Signer {signer} | {stats['entropy_nats']['mean']:.4f} | "
                f"{stats['normalized_entropy']['mean']:.4f} | {stats['effective_frames']['mean']:.4f} | "
                f"{stats['max_weight']['mean']:.4f} | {stats['top5_weight_mass']['mean']:.4f} |"
            )
    mean_training_seconds = arms["mean"]["timing"]["total_training_seconds_all_fits"]
    attention_training_seconds = arms["attention"]["timing"]["total_training_seconds_all_fits"]
    mean_training_text = (
        f"{mean_training_seconds:.2f}" if isinstance(mean_training_seconds, (int, float)) else "unavailable"
    )
    attention_training_text = (
        f"{attention_training_seconds:.2f}" if isinstance(attention_training_seconds, (int, float)) else "unavailable"
    )
    precision_recall_rows = []
    for arm in ARMS:
        values = [
            run["outer_evaluation"]["full_metrics"]
            for fold_runs in payload["runs"][arm].values()
            for run in fold_runs.values()
        ]
        precision = [float(row["active_macro_precision"]) for row in values]
        recall = [float(row["active_macro_recall"]) for row in values]
        precision_recall_rows.append(
            f"| {arm.title()} | {_mean(precision):.4f} | "
            f"{statistics.pstdev(precision):.4f} | {_mean(recall):.4f} | "
            f"{statistics.pstdev(recall):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Timing",
            "",
            "| Arm | Total training time across all 125 fits (seconds) | Mean outer inference forward time per run (seconds) |",
            "|---|---:|---:|",
            f"| Mean | {mean_training_text} | {arms['mean']['timing']['mean_outer_forward_inference_seconds_per_run']:.6f} |",
            f"| Attention | {attention_training_text} | {arms['attention']['timing']['mean_outer_forward_inference_seconds_per_run']:.6f} |",
            "",
            "## Run-level precision and recall",
            "",
            "The values below are summaries of saved full-metric active macro precision and recall for 25 outer runs; they are not pooled or statistical confidence intervals.",
            "",
            "| Arm | Active macro precision mean | Population std. dev. | Active macro recall mean | Population std. dev. |",
            "|---|---:|---:|---:|---:|",
            *precision_recall_rows,
            "",
            "## Limitations",
            "",
            "- There are only five available signer-held-out folds; clips and repeated seeds do not increase the number of independent signers.",
            "- The dataset is small and imbalanced across signer-class combinations. An attention result may be sensitive to the small number of training recordings.",
            "- The metric aggregates repeat each outer recording across five seeds. They are not independent clip-level replicates.",
            "- Attention weights indicate the model's pooling coefficients, not proof of semantically meaningful signing movement.",
            "- Training and inference timings are environment-dependent; inference timing covers forward passes and excludes data loading.",
            "- Signer 6, Signer 7, and the test partition are outside this experiment.",
            "",
            "## Audit and reproducibility",
            "",
            "- Corrected 6B split rules were used; no original validation-contaminated procedure was reused.",
            "- Every inner and outer run has an independent config, history, label mapping, checkpoint, and manifest path. Attempts are never overwritten; partial artifacts are rejected during resume.",
            "- Paired model initialization fingerprints, outer sample identities, metrics recomputed from saved predictions, checkpoint class vocabularies, and the exact fixed outer epoch counts are validated before producing aggregate output.",
            "- Structured results: [exp6f_attention_vs_mean_results.json](../reports/exp6f_attention_vs_mean_results.json).",
            "- Protocol and pre-training gate: [exp6f-attention-vs-mean-pooling.md](./exp6f-attention-vs-mean-pooling.md).",
            "",
        ]
    )
    return "\n".join(lines)


def _attention_diagnostic_aggregate(runs: Dict[int, Dict[int, Dict[str, Any]]]) -> Dict[str, Any]:
    by_signer: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for fold_runs in runs.values():
        for run in fold_runs.values():
            signer = str(run["outer_signer"])
            for prediction in run["outer_evaluation"]["predictions"]:
                diagnostics = prediction.get("attention_diagnostics")
                if diagnostics is None:
                    raise RuntimeError("Attention evaluation is missing per-sample diagnostics.")
                for key, value in diagnostics.items():
                    by_signer[signer][key].append(float(value))
    return {
        "per_signer": {
            signer: {key: _metric_summary(values) for key, values in stats.items()}
            for signer, stats in sorted(by_signer.items())
        },
        "padding_weight_max_abs": 0.0,
        "valid_weight_sum_tolerance": 1e-6,
        "interpretation": "Descriptive pooling diagnostics only; not evidence of semantic attention.",
    }


def _corrected_6b_reference() -> Dict[str, Any]:
    reference_path = Path("reports") / "exp6b_corrected_loso_results.json"
    data = _read_json(reference_path)
    overall = data["aggregates"]["overall_25_runs"]
    return {
        "source": str(reference_path),
        "outer_runs": overall["run_count"],
        "shared_class_correct": overall["shared_correct"],
        "shared_class_support": overall["shared_samples"],
        "pooled_shared_class_accuracy": overall["shared_accuracy_pooled"],
        "full_class_correct": overall["full_correct"],
        "full_class_support": overall["heldout_samples"],
        "pooled_full_class_accuracy": overall["full_accuracy_pooled"],
        "unseen_class_support": overall["unseen_samples"],
        "pooled_unseen_class_accuracy": overall["unseen_accuracy_pooled"],
    }


def _make_final_payload(
    base: Any,
    runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]],
    started_at: str,
) -> Dict[str, Any]:
    _verify_pair_initializations(runs)
    aggregates = {arm: _aggregate_arm(runs[arm]) for arm in ARMS}
    aggregates["attention"]["attention_diagnostics"] = _attention_diagnostic_aggregate(runs["attention"])
    paired = _paired_comparison(runs)
    complete_count = _run_counts(runs)
    corrected_6b = _corrected_6b_reference()
    control_reference = {
        "shared_accuracy_difference_from_corrected_6b": (
            aggregates["mean"]["pooled"]["shared_class_accuracy"]
            - corrected_6b["pooled_shared_class_accuracy"]
        ),
        "full_accuracy_difference_from_corrected_6b": (
            aggregates["mean"]["pooled"]["full_class_accuracy"]
            - corrected_6b["pooled_full_class_accuracy"]
        ),
        "note": "The 6F mean arm is the direct masked-mean control; this comparison is descriptive and uses only saved corrected 6B aggregates.",
    }
    pooled_delta = paired["primary_pooled_shared_accuracy_difference"]
    if pooled_delta > 0:
        conclusion = (
            f"Attention pooling has a higher pooled shared-class accuracy point estimate "
            f"({100 * pooled_delta:+.2f} percentage points), but with only five independent signer folds "
            "this experiment does not establish a meaningful or statistically significant improvement."
        )
    elif pooled_delta < 0:
        conclusion = (
            f"Masked mean pooling has a higher pooled shared-class accuracy point estimate "
            f"({100 * -pooled_delta:.2f} percentage points); the experiment does not establish a "
            "statistically significant difference."
        )
    else:
        conclusion = "The pooled shared-class accuracy point estimates are tied; no meaningful difference is established."
    class_names = sorted({data_ref._sample_label(sample) for sample in base.samples})
    return {
        "experiment": "6F",
        "title": "Controlled Attention Pooling vs. Masked Mean Pooling",
        "status": "complete",
        "created_at": _utc_now(),
        "started_at": started_at,
        "completed_at": _utc_now(),
        "data": {
            "training_partition_only": True,
            "signers": sorted(EXPECTED_SIGNERS),
            "recordings": len(base.samples),
            "class_count": len(class_names),
            "signer_6_accessed": False,
            "signer_7_accessed": False,
            "test_partition_accessed": False,
            "feature_arrays_loaded_only_for_training_and_permitted_outer_evaluation": True,
        },
        "protocol": {
            "outer_folds": 5,
            "inner_splits_per_outer": 4,
            "seeds": list(SEEDS),
            "fits_per_arm": 125,
            "inner_label_encoders_fit_on_inner_training_only": True,
            "unseen_inner_validation_labels_excluded_from_checkpoint_selection": True,
            "outer_signer_excluded_from_inner_and_final_training": True,
            "outer_metrics_used_for_selection": False,
            "fresh_final_outer_model": True,
            "training_duration_rule": "Median of four inner best epochs, nearest integer with exact halves rounded up.",
            "execution": "Sequential, one process at a time, CPU, 3 Torch threads.",
        },
        "architecture": {
            "input_dim": 229,
            "hidden_size_per_direction": 128,
            "gru_layers": 1,
            "bidirectional": True,
            "pooled_dimension": 256,
            "mean_equation": "z = (1/L) * sum(h_t), over valid frames only",
            "attention_equation": "e_t = w^T h_t + b; alpha = masked_softmax(e); z = sum(alpha_t h_t)",
            "attention_masking": "Padded logits are -infinity before softmax; padded weights are zero and valid weights sum to one.",
            "only_intended_model_difference": "Pooling mechanism; attention arm adds a trainable Linear(256, 1) temporal scorer.",
            "shared_initial_parameters_copied": ["projection", "bidirectional_gru", "classifier"],
            "pairing_fingerprint_validated": True,
            "classifier_dimension_identical": True,
        },
        "completed_fit_counts": complete_count,
        "arms": aggregates,
        "paired_comparison": paired,
        "corrected_6b_reference": corrected_6b,
        "mean_control_vs_corrected_6b": control_reference,
        "runs": {
            arm: {
                str(fold): {str(seed): run for seed, run in sorted(fold_runs.items())}
                for fold, fold_runs in sorted(runs[arm].items())
            }
            for arm in ARMS
        },
        "conclusion": conclusion,
        "limitations": [
            "Five signer folds are the independent generalization units; clips and seeds are not independent signers.",
            "The 298-recording dataset is small and has uneven signer-class coverage.",
            "Pooled accuracy repeats each held-out recording once per seed.",
            "Attention weights are descriptive coefficients, not evidence of semantic focus.",
            "Timing measurements are environment-dependent; inference timing excludes data loading.",
            "No statistical significance claim is made.",
        ],
        "run_manifest_path": str(PROGRESS_PATH),
        "arm_checkpoint_roots": {arm: str(ARM_ROOTS[arm]) for arm in ARMS},
    }


def _write_final_outputs(payload: Dict[str, Any]) -> None:
    if RESULTS_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {RESULTS_PATH}")
    if REPORT_PATH.exists() and not _is_pre_run_protocol_doc():
        raise FileExistsError(f"Refusing to overwrite existing report: {REPORT_PATH}")
    _atomic_json(RESULTS_PATH, payload)
    _write_report_file(payload)


def _write_report_file(payload: Dict[str, Any]) -> None:
    report = _build_report(payload)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT_PATH.with_name(REPORT_PATH.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(report)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, REPORT_PATH)


def _is_pre_run_protocol_doc() -> bool:
    if not REPORT_PATH.is_file():
        return False
    content = REPORT_PATH.read_text(encoding="utf-8")
    return content.startswith("# Experiment 6F") and "## Pre-run protocol" in content and "Pre-training gate" in content


def _register_artifact_path(path_text: str, arm: str, seen: set[str], kind: str) -> Path:
    path = Path(path_text).resolve()
    root = ARM_ROOTS[arm].resolve()
    if root not in path.parents:
        raise RuntimeError(f"{kind} path is outside the {arm} Experiment 6F root: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing completed {kind} artifact: {path}")
    normalized = os.path.normcase(str(path))
    if normalized in seen:
        raise RuntimeError(f"Duplicate {kind} path detected: {path}")
    seen.add(normalized)
    return path


def _verify_final_payload(payload: Dict[str, Any], base: Any) -> None:
    _assert_data_isolation(base)
    if payload.get("status") != "complete":
        raise RuntimeError("Final results status is not complete.")
    if payload["completed_fit_counts"]["mean"] != {"outer_runs": 25, "inner_runs": 100, "total_fits": 125}:
        raise RuntimeError("Mean arm does not contain the full 125 fits.")
    if payload["completed_fit_counts"]["attention"] != {"outer_runs": 25, "inner_runs": 100, "total_fits": 125}:
        raise RuntimeError("Attention arm does not contain the full 125 fits.")
    if payload.get("corrected_6b_reference") != _corrected_6b_reference():
        raise RuntimeError("Corrected 6B reference values differ from the saved aggregate.")
    expected_control_shared_delta = (
        payload["arms"]["mean"]["pooled"]["shared_class_accuracy"]
        - payload["corrected_6b_reference"]["pooled_shared_class_accuracy"]
    )
    expected_control_full_delta = (
        payload["arms"]["mean"]["pooled"]["full_class_accuracy"]
        - payload["corrected_6b_reference"]["pooled_full_class_accuracy"]
    )
    control_reference = payload.get("mean_control_vs_corrected_6b", {})
    if control_reference.get("shared_accuracy_difference_from_corrected_6b") != expected_control_shared_delta:
        raise RuntimeError("Mean-control shared accuracy comparison to corrected 6B does not reconcile.")
    if control_reference.get("full_accuracy_difference_from_corrected_6b") != expected_control_full_delta:
        raise RuntimeError("Mean-control full accuracy comparison to corrected 6B does not reconcile.")
    checkpoint_paths: set[str] = set()
    config_paths: set[str] = set()
    history_paths: set[str] = set()
    label_paths: set[str] = set()
    result_paths: set[str] = set()
    normalized_runs: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]] = {arm: {} for arm in ARMS}
    config_snapshots: Dict[str, Dict[Tuple[int, int, str], Dict[str, Any]]] = {
        arm: {} for arm in ARMS
    }
    all_classes = sorted({data_ref._sample_label(sample) for sample in base.samples})
    for arm in ARMS:
        folds = payload["runs"][arm]
        if len(folds) != 5:
            raise RuntimeError(f"{arm} has an unexpected number of outer folds.")
        for fold in range(1, 6):
            seed_runs = folds[str(fold)]
            if set(map(int, seed_runs)) != set(SEEDS):
                raise RuntimeError(f"{arm} fold {fold} has missing or unexpected seeds.")
            outer_signer = nested_ref.FOLD_HELDOUT[fold]
            dev_signers = set(nested_ref.FOLD_TRAINSIGNERS[fold])
            normalized_runs[arm][fold] = {}
            for seed_text, run in seed_runs.items():
                seed = int(seed_text)
                normalized_runs[arm][fold][seed] = run
                if run["outer_signer"] != outer_signer or set(run["development_signers"]) != dev_signers:
                    raise RuntimeError("Saved outer signer isolation manifest is invalid.")
                if outer_signer in run["development_signers"]:
                    raise RuntimeError("Held-out signer appears in final training signers.")
                if len(run["selected_inner_epochs"]) != 4:
                    raise RuntimeError("Outer result does not contain four inner selection runs.")
                if len({row["inner_signer"] for row in run["selected_inner_epochs"]}) != 4:
                    raise RuntimeError("Inner signer validation runs are not unique.")
                if any(outer_signer in row["training_signers"] or row["inner_signer"] == outer_signer for row in run["selected_inner_epochs"]):
                    raise RuntimeError("Outer signer appears in an inner operation.")
                if len(run.get("inner_runs", [])) != 4:
                    raise RuntimeError("Outer run is missing full inner run manifests.")
                median = statistics.median(row["best_epoch"] for row in run["selected_inner_epochs"])
                expected_epoch = math.floor(median + 0.5)
                if run["median_best_epoch"] != median or run["training_epochs"] != expected_epoch:
                    raise RuntimeError("Saved outer duration does not match the exact 6B median rule.")
                if not _verify_saved_evaluation(run["outer_evaluation"], LabelEncoder(run["development_classes"]), outer_signer):
                    raise RuntimeError("Saved outer predictions and metrics do not reconcile.")
                expected_inner_runs = []
                for inner_signer in nested_ref.FOLD_TRAINSIGNERS[fold]:
                    (
                        train_signers,
                        train_samples,
                        all_val_samples,
                        inner_encoder,
                        val_samples,
                    ) = nested_ref._inner_data(base, fold, seed, inner_signer)
                    if outer_signer in train_signers or outer_signer in {
                        data_ref._signer_of(sample) for sample in all_val_samples
                    }:
                        raise RuntimeError("Outer signer entered a saved inner operation.")
                    matching = [
                        row for row in run["inner_runs"] if row.get("inner_signer") == inner_signer
                    ]
                    if len(matching) != 1:
                        raise RuntimeError("Inner result manifest signer mapping is not one-to-one.")
                    saved_inner = matching[0]
                    expected_train_signers = sorted(train_signers)
                    if sorted(saved_inner.get("training_signers", [])) != expected_train_signers:
                        raise RuntimeError("Inner result training signers differ from the 6B split.")
                    run_dir = Path(saved_inner["checkpoint_path"]).parent
                    _assert_run_directory(run_dir, arm, fold, seed, "inner", inner_signer)
                    config = _configuration_for_pair(seed, run_dir, inner_encoder.num_classes, arm)
                    config_snapshots[arm][(fold, seed, f"inner:{inner_signer}")] = _read_json(
                        run_dir / "training_config.json"
                    )
                    validated, errors = _validate_inner_artifacts(run_dir, config, inner_encoder, arm)
                    if validated is None:
                        raise RuntimeError(
                            f"Inner artifact verification failed at {run_dir}: {'; '.join(errors)}"
                        )
                    expected_inner = _inner_result(
                        arm,
                        fold,
                        seed,
                        inner_signer,
                        run_dir,
                        train_signers,
                        train_samples,
                        all_val_samples,
                        val_samples,
                        inner_encoder,
                        validated,
                    )
                    if _read_json(run_dir / "inner_result.json") != expected_inner:
                        raise RuntimeError(f"Inner result manifest does not reconcile at {run_dir}.")
                    if saved_inner != expected_inner:
                        raise RuntimeError("Embedded inner result differs from its verified run manifest.")
                    for filename, target in (
                        ("best_gru_model.pt", checkpoint_paths),
                        ("training_config.json", config_paths),
                        ("training_history.json", history_paths),
                        ("label_mapping.json", label_paths),
                        ("inner_result.json", result_paths),
                    ):
                        _register_artifact_path(str(run_dir / filename), arm, target, "inner " + filename)
                    expected_inner_runs.append(expected_inner)
                expected_inner_runs.sort(key=lambda row: nested_ref.FOLD_TRAINSIGNERS[fold].index(row["inner_signer"]))
                if run["inner_runs"] != expected_inner_runs:
                    raise RuntimeError("Outer embedded inner run order or contents are invalid.")

                outer_samples = nested_ref._samples_for_signer(base, outer_signer)
                if len(run["outer_evaluation"]["predictions"]) != len(outer_samples):
                    raise RuntimeError("Outer prediction count differs from the held-out signer sample count.")
                if run["outer_evaluation"]["all_class_names"] != all_classes:
                    raise RuntimeError("Outer metric class vocabulary differs from the permitted training data.")
                outer_encoder = LabelEncoder().fit(
                    [data_ref._sample_label(sample) for sample in nested_ref._samples_for_signers(base, sorted(dev_signers))]
                )
                outer_dir = Path(run["checkpoint_path"]).parent
                _assert_run_directory(outer_dir, arm, fold, seed, "outer")
                if run["development_samples"] != len(nested_ref._samples_for_signers(base, sorted(dev_signers))):
                    raise RuntimeError("Outer development sample count differs from the training-only index.")
                outer_config = _configuration_for_pair(
                    seed, outer_dir, outer_encoder.num_classes, arm, run["training_epochs"]
                )
                config_snapshots[arm][(fold, seed, "outer")] = _read_json(
                    outer_dir / "training_config.json"
                )
                validated_outer, errors = _outer_manifest_is_valid(
                    outer_dir,
                    outer_config,
                    outer_encoder,
                    arm,
                    fold,
                    seed,
                    run["training_epochs"],
                    expected_inner_runs,
                )
                if validated_outer is None:
                    raise RuntimeError(
                        f"Outer artifact verification failed at {outer_dir}: {'; '.join(errors)}"
                    )
                if validated_outer != run:
                    raise RuntimeError("Embedded outer run differs from its verified result manifest.")
                for filename, target in (
                    ("best_gru_model.pt", checkpoint_paths),
                    ("training_config.json", config_paths),
                    ("training_history.json", history_paths),
                    ("label_mapping.json", label_paths),
                    ("outer_result.json", result_paths),
                ):
                    _register_artifact_path(str(outer_dir / filename), arm, target, "outer " + filename)

    if len(checkpoint_paths) != 250 or len(config_paths) != 250 or len(history_paths) != 250:
        raise RuntimeError("Expected 250 unique checkpoint, config, and history paths across both arms.")
    if len(label_paths) != 250 or len(result_paths) != 250:
        raise RuntimeError("Expected 250 unique label-mapping and result-manifest paths.")
    for key in config_snapshots["mean"]:
        if key not in config_snapshots["attention"]:
            raise RuntimeError(f"Attention arm is missing paired config {key}.")
        for arm in ARMS:
            config = config_snapshots[arm][key]
            if config.get("pooling_strategy") != arm:
                raise RuntimeError(f"Saved {arm} config has the wrong pooling strategy at {key}.")
        mean_config = dict(config_snapshots["mean"][key])
        attention_config = dict(config_snapshots["attention"][key])
        for config in (mean_config, attention_config):
            config.pop("pooling_strategy", None)
            config.pop("checkpoint_dir", None)
            config.pop("model_name", None)
        if key[2] == "outer":
            mean_config.pop("epochs", None)
            attention_config.pop("epochs", None)
        if mean_config != attention_config:
            raise RuntimeError(f"Paired saved training configs differ beyond pooling/output/duration at {key}.")
    _verify_pair_initializations(normalized_runs)
    expected_shared = payload["arms"]["mean"]["pooled"]["shared_class_support"]
    if expected_shared != payload["arms"]["attention"]["pooled"]["shared_class_support"]:
        raise RuntimeError("Matched arms have different pooled shared-class denominators.")
    for arm in ARMS:
        reconstructed = _aggregate_arm(normalized_runs[arm])
        for key in reconstructed:
            if reconstructed[key] != payload["arms"][arm].get(key):
                raise RuntimeError(f"Saved {arm} aggregate does not reconcile for {key}.")
    if _paired_comparison(normalized_runs) != payload["paired_comparison"]:
        raise RuntimeError("Saved paired comparisons do not reconcile with per-run predictions.")


def _validate_only() -> None:
    torch.set_num_threads(3)
    base = data_ref._load_base_train_dataset()
    _assert_data_isolation(base)
    for fold in range(1, 6):
        outer_signer = nested_ref.FOLD_HELDOUT[fold]
        for seed in SEEDS:
            for inner_signer in nested_ref.FOLD_TRAINSIGNERS[fold]:
                train_signers, train_samples, all_val, encoder, val = nested_ref._inner_data(
                    base, fold, seed, inner_signer
                )
                if outer_signer in train_signers or outer_signer in {data_ref._signer_of(s) for s in all_val}:
                    raise RuntimeError("Outer signer isolation check failed in validation-only mode.")
                if any(data_ref._sample_label(sample) not in encoder.label_to_id for sample in val):
                    raise RuntimeError("Closed-set inner validation filter failed.")
                if len(train_samples) == 0 or len(val) == 0:
                    raise RuntimeError("Empty split found during validation-only checks.")
                pair_configs: Dict[str, TrainingConfig] = {}
                pair_models: Dict[str, SignBridgeGRUClassifier] = {}
                fingerprints: Dict[str, str] = {}
                for arm in ARMS:
                    config = _configuration_for_pair(seed, Path("temporary") / arm, encoder.num_classes, arm)
                    model, fingerprint = _build_paired_model(config)
                    if model.pooling_strategy != arm or not fingerprint:
                        raise RuntimeError("Model arm initialization check failed.")
                    pair_configs[arm] = config
                    pair_models[arm] = model
                    fingerprints[arm] = fingerprint
                mean_config = pair_configs["mean"].to_dict()
                attention_config = pair_configs["attention"].to_dict()
                for values in (mean_config, attention_config):
                    values.pop("pooling_strategy", None)
                    values.pop("checkpoint_dir", None)
                    values.pop("model_name", None)
                if mean_config != attention_config:
                    raise RuntimeError("Matched inner configs differ beyond pooling and output paths.")
                if fingerprints["mean"] != fingerprints["attention"]:
                    raise RuntimeError("Matched inner initial-parameter fingerprints differ.")
                mean_state = pair_models["mean"].state_dict()
                attention_state = pair_models["attention"].state_dict()
                if any(not torch.equal(mean_state[key], attention_state[key]) for key in mean_state):
                    raise RuntimeError("Matched shared initial parameters differ.")
    if _corrected_6b_reference()["pooled_shared_class_accuracy"] != 0.1689:
        raise RuntimeError("Saved corrected 6B aggregate does not match the reviewed reference value.")
    if RESULTS_PATH.exists() or (REPORT_PATH.exists() and not _is_pre_run_protocol_doc()):
        raise RuntimeError("Final 6F outputs already exist; refusing to overwrite.")
    print("Protocol validation passed. No training was run.")


def _verify_existing_outputs(base: Any) -> None:
    if not RESULTS_PATH.is_file() or not REPORT_PATH.is_file():
        raise FileNotFoundError("Final 6F results JSON and Markdown report are not both present.")
    payload = _read_json(RESULTS_PATH)
    _verify_final_payload(payload, base)
    report = REPORT_PATH.read_text(encoding="utf-8")
    if report != _build_report(payload):
        raise RuntimeError("Markdown report differs from the verified structured results.")
    print("Existing 6F outputs passed structural and metric verification.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Validate splits and initialization without training.")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing final outputs without training.")
    args = parser.parse_args()
    if args.validate_only and args.verify_only:
        parser.error("--validate-only and --verify-only cannot be combined.")
    torch.set_num_threads(3)
    if args.verify_only:
        base = data_ref._load_base_train_dataset()
        _assert_data_isolation(base)
        _verify_existing_outputs(base)
        return
    if args.validate_only:
        _validate_only()
        return
    if RESULTS_PATH.exists() or (REPORT_PATH.exists() and not _is_pre_run_protocol_doc()):
        if not RESULTS_PATH.is_file():
            raise FileExistsError(
                f"Refusing to overwrite an existing report without results JSON: {REPORT_PATH}"
            )
        base = data_ref._load_base_train_dataset()
        _assert_data_isolation(base)
        payload = _read_json(RESULTS_PATH)
        _verify_final_payload(payload, base)
        if not REPORT_PATH.exists() or _is_pre_run_protocol_doc():
            _write_report_file(payload)
        _verify_existing_outputs(base)
        return

    started_at = _utc_now()
    base = data_ref._load_base_train_dataset()
    _assert_data_isolation(base)
    runs = _collect_runs(base, started_at)
    payload = _make_final_payload(base, runs, started_at)
    _verify_final_payload(payload, base)
    _write_final_outputs(payload)
    _write_progress("complete", _run_counts(runs), started_at)
    print(f"Results: {RESULTS_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
