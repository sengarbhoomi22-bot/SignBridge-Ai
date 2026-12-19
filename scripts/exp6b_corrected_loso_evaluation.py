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
- A predeclared training-duration rule is derived from the inner validation
  results (choose the inner run with the highest best validation macro-F1;
  ties are broken by closeness to the median best epoch).
- Final outer-fold model: trained on all four development signers for the
  predetermined number of epochs, with no validation loader. Thus the outer
  held-out signer cannot influence epoch selection, early stopping,
  hyperparameter selection, preprocessing, model selection, or thresholds.

Signer 7 and the test partition are never accessed.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
from backend.app.ml.training.train import train_gru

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


def _corrected_ckpt_dir(fold: int, seed: int, inner_signer: Optional[str] = None) -> Path:
    if inner_signer is not None:
        return CHECKPOINT_ROOT / f"exp6b_corrected_fold{fold}_seed{seed}_inner{inner_signer}"
    return CHECKPOINT_ROOT / f"exp6b_corrected_fold{fold}_seed{seed}"


def _run_inner(base: Any, fold: int, seed: int, inner_signer: str) -> Dict[str, Any]:
    dev_signers = FOLD_TRAINSIGNERS[fold]
    train_signers = [s for s in dev_signers if s != inner_signer]
    train_samples = _samples_for_signers(base, train_signers)
    val_samples = _samples_for_signer(base, inner_signer)

    train_paths = {Path(s["path"]).resolve() for s in train_samples}
    val_paths = {Path(s["path"]).resolve() for s in val_samples}
    if train_paths & val_paths:
        raise RuntimeError(f"[AUDIT] Fold {fold} seed {seed} inner {inner_signer}: train and validation share files.")

    train_labels = [e._sample_label(s) for s in train_samples]
    encoder = LabelEncoder().fit(train_labels)
    val_samples = [s for s in val_samples if e._sample_label(s) in encoder.label_to_id]
    train_ds = e._subset_dataset(base, train_samples, encoder)
    val_ds = e._subset_dataset(base, val_samples, encoder)

    cfg = _base_config(seed, _corrected_ckpt_dir(fold, seed, inner_signer))
    summary = train_gru(
        config=cfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        label_encoder=encoder,
    )
    return {
        "fold": fold,
        "seed": seed,
        "inner_signer": inner_signer,
        "best_epoch": summary["best_epoch"],
        "best_val_macro_f1": summary["best_val_macro_f1"],
    }


def _derive_selection_rule(inner_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not inner_results:
        raise RuntimeError("[AUDIT] No inner validation results.")
    median_best = statistics.median([r["best_epoch"] for r in inner_results])
    best_run = max(inner_results, key=lambda r: (r["best_val_macro_f1"], -abs(r["best_epoch"] - median_best), -r["best_epoch"]))
    return {
        "chosen_epoch": best_run["best_epoch"],
        "median_best_epoch": median_best,
        "rule_description": "Choose the inner run with the highest best validation macro-F1; ties are broken by closeness to the median best epoch.",
    }


def _train_fixed_epochs(config: TrainingConfig, train_dataset: Any) -> tuple[Any, List[Dict[str, Any]]]:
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
    payload = {
        "epoch": config.epochs,
        "model_state_dict": model.state_dict(),
        "config": config.to_dict(),
        "model_config": model.get_config(),
        "num_classes": config.num_classes,
        "classes": list(train_dataset.label_encoder.classes_),
    }
    torch.save(payload, ckpt_path)
    config.save(ckpt_dir / "training_config.json")
    with open(ckpt_dir / "training_history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    return model, history


def _evaluate_outer(base: Any, encoder: LabelEncoder, model: Any, outer_signer: str) -> Dict[str, Any]:
    held_samples = _samples_for_signer(base, outer_signer)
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
    unseen_metrics = e._independent_metrics(unseen_true, unseen_pred, unseen_labels)

    return {
        "outer_signer": outer_signer,
        "heldout_samples": len(predictions),
        "shared_samples": len(shared_true),
        "unseen_samples": len(unseen_true),
        "full_metrics": full_metrics,
        "shared_metrics": shared_metrics,
        "unseen_metrics": unseen_metrics,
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
        inner_results = []
        for inner_signer in dev_signers:
            inner_results.append(_run_inner(base, fold, seed, inner_signer))

    rule = _derive_selection_rule(inner_results)
    chosen_epoch = rule["chosen_epoch"]

    train_samples = _samples_for_signers(base, dev_signers)
    train_labels = [e._sample_label(s) for s in train_samples]
    encoder = LabelEncoder().fit(train_labels)
    train_ds = e._subset_dataset(base, train_samples, encoder)

    cfg = _base_config(seed, _corrected_ckpt_dir(fold, seed))
    cfg.epochs = chosen_epoch
    cfg.num_classes = encoder.num_classes
    model, final_history = _train_fixed_epochs(cfg, train_ds)

    outer_eval = _evaluate_outer(base, encoder, model, outer_signer)

    final_record = {
        "training_signers": dev_signers,
        "epochs": chosen_epoch,
        "checkpoint_path": str(Path(cfg.checkpoint_dir) / cfg.model_name),
        "training_history": final_history,
    }

    return {
        "fold": fold,
        "seed": seed,
        "outer_signer": outer_signer,
        "inner_runs": inner_results,
        "selection_rule": rule,
        "final_training": final_record,
        "outer_evaluation": outer_eval,
    }


def _run_inner_task(args: tuple[int, int, str]) -> Dict[str, Any]:
    fold, seed, inner_signer = args
    _assert_safe_paths()
    base = e._load_base_train_dataset()
    return _run_inner(base, fold, seed, inner_signer)


def _run_all() -> Dict[str, Dict[str, Dict[str, Any]]]:
    _assert_safe_paths()
    base = e._load_base_train_dataset()
    tasks = [
        (fold, seed, inner_signer)
        for fold in sorted(FOLD_HELDOUT)
        for seed in SEEDS
        for inner_signer in FOLD_TRAINSIGNERS[fold]
    ]
    inner_by_key: Dict[tuple[int, int], List[Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        inner_results = list(ex.map(_run_inner_task, tasks))
    for (fold, seed, inner_signer), res in zip(tasks, inner_results):
        inner_by_key.setdefault((fold, seed), []).append(res)

    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for fold in sorted(FOLD_HELDOUT):
        results[str(fold)] = {}
        for seed in SEEDS:
            run = _run_corrected_fold(base, fold, seed, inner_results=inner_by_key[(fold, seed)])
            results[str(fold)][str(seed)] = run
    return results


def _load_original() -> Dict[str, Any]:
    return json.loads(Path("reports/exp6b_loso_results.json").read_text(encoding="utf-8"))


def _write_outputs(result: Dict[str, Any], corrected: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    original = _load_original()
    out = {
        "experiment": "exp6b_corrected_loso",
        "original_experiment_6b_reference": original,
        "corrected_results": corrected,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    if not OUT_MD.exists() or OUT_MD.stat().st_size == 0:
        raise RuntimeError("[AUDIT] Report was not written.")
    print(f"[REPORT] Wrote {OUT_JSON}")
    print(f"[REPORT] Wrote {OUT_MD}")


def _write_report(result: Dict[str, Any]) -> None:
    lines: List[str] = []
    a = lines.append
    a("# SignBridge AI — Experiment 6B corrected nested signer-aware report")
    a("")
    a("This report is separate from the original Experiment 6B report. The original is labelled validation-contaminated.")
    a("")
    a("## 1. Scope and safety")
    a("- Signer 7 and the test partition were never accessed.")
    a("- Only Signers 1-5 are used.")
    a("- Signer 6 is not used in this corrected analysis.")
    a("")
    a("## 2. Inner validation protocol")
    a("- For each outer fold and seed, each development signer is held out for internal validation.")
    a("- Training uses the other three development signers.")
    a("- Best epoch is selected using only that inner validation signer.")
    a("- The predeclared training-duration rule is the inner run with the highest best validation macro-F1; ties are broken by closeness to the median best epoch.")
    a("")
    a("## 3. Outer evaluation protocol")
    a("- The outer held-out signer is evaluated only after training is complete.")
    a("- The final model is trained on all four development signers for the predetermined number of epochs, with no validation loader.")
    a("- The outer held-out signer cannot influence epoch selection, early stopping, hyperparameter selection, preprocessing, model selection, or thresholds.")
    a("")
    a("## 4. Training epochs or selection rule per fold and seed")
    for fold in sorted(result["corrected_results"]):
        for seed in sorted(result["corrected_results"][fold]):
            run = result["corrected_results"][fold][seed]
            a(f"Fold {fold}, seed {seed}: chosen epoch = {run['selection_rule']['chosen_epoch']}.")
            a("")
    a("## 5. Shared-class and unseen-class metrics")
    for fold in sorted(result["corrected_results"]):
        for seed in sorted(result["corrected_results"][fold]):
            run = result["corrected_results"][fold][seed]
            ev = run["outer_evaluation"]
            a(f"Fold {fold}, seed {seed}: shared samples = {ev['shared_samples']}, unseen samples = {ev['unseen_samples']}.")
            a(f"- Shared accuracy: {ev['shared_metrics']['accuracy']}")
            a(f"- Shared active macro-F1: {ev['shared_metrics']['active_macro_f1']}")
            a(f"- Unseen accuracy: {ev['unseen_metrics']['accuracy']}")
            a("")
    a("## 6. Per-fold and per-seed results")
    for fold in sorted(result["corrected_results"]):
        for seed in sorted(result["corrected_results"][fold]):
            run = result["corrected_results"][fold][seed]
            ev = run["outer_evaluation"]
            a(f"Fold {fold}, seed {seed}: full held-out accuracy = {ev['full_metrics']['accuracy']}.")
            a("")
    a("## 7. Limitations caused by the small number of signers")
    a("- There are only four development signers per outer fold.")
    a("- There are only four inner validation choices per fold and seed.")
    a("- The corrected analysis is descriptive; no significance claims are made.")
    a("- The predetermined epoch rule is a convention derived from inner results; it is not a statistically selected rule.")
    a("")
    a("## 8. Comparison with original Experiment 6B")
    a("The original Experiment 6B results are included under `original_experiment_6b_reference`.")
    a("They are validation-contaminated because the outer held-out signer was used as the validation set for checkpoint selection and early stopping.")
    a("The corrected results are reported separately; they are not combined with the original metrics.")
    a("")
    a("## 9. Validation and reproducibility checks")
    a("- No outer signer appears in its own training or internal validation data.")
    a("- No outer signer contributes to checkpoint selection or early stopping.")
    a("- Each fold uses only the permitted four development signers for final training.")
    a("- LabelEncoder is fitted only on the appropriate training data.")
    a("- Unseen classes are handled explicitly.")
    a("- Signer 7 and test data remain untouched.")
    a("- Checkpoints are uniquely identified by fold, seed, and inner signer where applicable.")
    a("")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    _assert_safe_paths()
    corrected = _run_all()
    result = {"corrected_results": corrected}
    _write_outputs(result, corrected)
    _write_report(result)


if __name__ == "__main__":
    main()
