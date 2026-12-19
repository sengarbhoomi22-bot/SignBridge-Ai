"""Read-only signer/class coverage audit for Experiment 6C.2.

This script reads metadata only from the fixed train and validation directories
and aggregate fold results from the corrected Experiment 6B JSON.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "processed" / "isl_csltr_tensors_v2"
TRAIN_DIR = DATA_ROOT / "train"
VALIDATION_DIR = DATA_ROOT / "validation"
EXP6B_RESULTS = ROOT / "reports" / "exp6b_corrected_loso_results.json"
OUTPUT_JSON = ROOT / "reports" / "exp6c2_signer_class_coverage.json"
OUTPUT_MD = ROOT / "docs" / "exp6c2-signer-class-coverage-investigation.md"
TRAIN_SIGNERS = ("1", "2", "3", "4", "5")
VALIDATION_SIGNER = "6"
MIN_USABLE_FRAMES = 10
QC_MIN_FRAMES = 30
QC_MAX_FRAMES = 160


def _read_split_metadata(split: str) -> List[Dict[str, Any]]:
    if split not in ("train", "validation"):
        raise ValueError(f"Unsupported permitted split: {split}")
    directory = DATA_ROOT / split
    expected = TRAIN_DIR if split == "train" else VALIDATION_DIR
    if directory.resolve() != expected.resolve() or directory.name != split:
        raise RuntimeError(f"Unexpected split directory: {directory}")
    if not directory.is_dir():
        raise FileNotFoundError(f"Required permitted metadata directory not found: {directory}")

    records: List[Dict[str, Any]] = []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=True) as archive:
            raw = archive["metadata"]
            metadata = (
                json.loads(str(raw))
                if isinstance(raw, (str, np.ndarray))
                else raw
            )
        if not isinstance(metadata, dict):
            raise TypeError(f"Metadata must be an object: {path.name}")
        row = dict(metadata)
        row["_metadata_file"] = path.name
        records.append(row)
    return records


def _label(record: Mapping[str, Any]) -> str:
    return str(record.get("sentence_text", "")).strip()


def _signer(record: Mapping[str, Any]) -> str:
    return str(record.get("signer_id", "")).strip()


def _frames(record: Mapping[str, Any]) -> int:
    try:
        return int(record.get("frames_extracted", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid frames_extracted in {record.get('_metadata_file', '<metadata>')}"
        ) from exc


def _usable(record: Mapping[str, Any], split: str) -> bool:
    label = _label(record)
    if not bool(record.get("qc_pass", False)) or _frames(record) < MIN_USABLE_FRAMES or not label:
        return False
    if split == "train":
        return bool(record.get("suitability_for_training", False))
    return bool(record.get("signer_identity_verified", False))


def _percentile(values: Sequence[int], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile for an empty sequence.")
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _length_summary(values: Sequence[int]) -> Dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty sequence.")
    return {
        "min": min(values),
        "p25": round(_percentile(values, 0.25), 2),
        "median": round(float(statistics.median(values)), 2),
        "mean": round(float(statistics.mean(values)), 2),
        "p75": round(_percentile(values, 0.75), 2),
        "max": max(values),
    }


def _record_is_verified(record: Mapping[str, Any]) -> bool:
    return bool(record.get("signer_identity_verified", False))


def _quality_summary(records: Sequence[Mapping[str, Any]], split: str) -> Dict[str, Any]:
    signers = TRAIN_SIGNERS if split == "train" else (VALIDATION_SIGNER,)
    by_signer: Dict[str, Dict[str, int]] = {}
    for signer in signers:
        rows = [record for record in records if _signer(record) == signer]
        failed_qc = [record for record in rows if not bool(record.get("qc_pass", False))]
        short = [
            record for record in failed_qc
            if _frames(record) < QC_MIN_FRAMES
        ]
        long = [
            record for record in failed_qc
            if _frames(record) > QC_MAX_FRAMES
        ]
        by_signer[signer] = {
            "raw_metadata_clips": len(rows),
            "qc_pass_clips": sum(bool(record.get("qc_pass", False)) for record in rows),
            "qc_failed_clips": len(failed_qc),
            "qc_failed_short_duration": len(short),
            "qc_failed_long_duration": len(long),
            "other_qc_failure": len(failed_qc) - len(short) - len(long),
            "usable_clips": sum(_usable(record, split) for record in rows),
        }
    return {
        "by_signer": by_signer,
        "qc_duration_bounds_frames": {
            "minimum_inclusive": QC_MIN_FRAMES,
            "maximum_inclusive": QC_MAX_FRAMES,
        },
        "failure_reason_counts": dict(sorted(Counter(
            str(reason)
            for record in records
            if not bool(record.get("qc_pass", False))
            for reason in (record.get("qc_failures", []) or [])
        ).items())),
    }


def _prepare_metadata(
    train_raw: Sequence[Mapping[str, Any]],
    validation_raw: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_signers = {_signer(record) for record in train_raw}
    validation_signers = {_signer(record) for record in validation_raw}
    if not train_signers.issubset(set(TRAIN_SIGNERS)):
        raise RuntimeError(f"Unexpected signer in permitted train metadata: {sorted(train_signers)}")
    if validation_signers != {VALIDATION_SIGNER}:
        raise RuntimeError(
            f"Unexpected signer in permitted validation metadata: {sorted(validation_signers)}"
        )
    if any(not _record_is_verified(record) for record in train_raw):
        raise RuntimeError("Training metadata includes an unverified signer.")

    train = [dict(record) for record in train_raw if _usable(record, "train")]
    validation = [dict(record) for record in validation_raw if _usable(record, "validation")]
    return train, validation


def _training_summary(
    raw: Sequence[Mapping[str, Any]],
    usable: Sequence[Mapping[str, Any]],
    validation: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    total_clips = len(usable)
    total_frames = sum(_frames(record) for record in usable)
    labels = sorted({_label(record) for record in usable})
    if len(labels) != 71:
        raise RuntimeError(f"Expected 71 exact training classes, found {len(labels)}.")

    class_rows: List[Dict[str, Any]] = []
    class_matrix: Dict[str, Dict[str, int]] = {signer: {} for signer in TRAIN_SIGNERS}
    class_clip_histogram: Counter = Counter()
    signer_coverage_histogram: Counter = Counter()
    maximum_per_signer_class = 0
    for label in labels:
        clips_per_signer = {
            signer: sum(
                _signer(record) == signer and _label(record) == label
                for record in usable
            )
            for signer in TRAIN_SIGNERS
        }
        clip_count = sum(clips_per_signer.values())
        covered_signers = sum(count > 0 for count in clips_per_signer.values())
        maximum_per_signer_class = max(
            maximum_per_signer_class,
            max(clips_per_signer.values()),
        )
        class_clip_histogram[clip_count] += 1
        signer_coverage_histogram[covered_signers] += 1
        for signer, count in clips_per_signer.items():
            class_matrix[signer][label] = count
        if covered_signers == 1:
            coverage_profile = "1 signer"
        elif covered_signers <= 3:
            coverage_profile = f"limited ({covered_signers} signers)"
        elif covered_signers == 4:
            coverage_profile = "4 of 5 signers"
        else:
            coverage_profile = "all 5; balanced"
        class_rows.append({
            "sentence_class": label,
            "clips_per_signer": clips_per_signer,
            "training_clips": clip_count,
            "distinct_training_signers": covered_signers,
            "validation_clips": sum(_label(record) == label for record in validation),
            "coverage_profile": coverage_profile,
            "balanced_all_five_signers": (
                covered_signers == 5
                and max(clips_per_signer.values()) - min(clips_per_signer.values()) <= 1
            ),
        })

    validation_labels = {_label(record) for record in validation}
    train_labels = set(labels)
    signer_rows: Dict[str, Dict[str, Any]] = {}
    for signer in TRAIN_SIGNERS:
        samples = [record for record in usable if _signer(record) == signer]
        lengths = [_frames(record) for record in samples]
        frame_count = sum(lengths)
        signer_rows[signer] = {
            "usable_clips": len(samples),
            "total_frames": frame_count,
            "clip_share": round(len(samples) / total_clips, 6),
            "frame_share": round(frame_count / total_frames, 6),
            "distinct_classes": len({_label(record) for record in samples}),
            "sequence_length_frames": _length_summary(lengths),
        }

    class_counts = Counter(_label(record) for record in usable)
    one_signer_classes = [
        row["sentence_class"]
        for row in class_rows
        if row["distinct_training_signers"] == 1
    ]
    balanced = [
        row["sentence_class"]
        for row in class_rows
        if row["balanced_all_five_signers"]
    ]
    casefolded: Dict[str, List[str]] = {}
    for label in labels:
        casefolded.setdefault(label.casefold(), []).append(label)

    coverage_histogram = {
        str(number): signer_coverage_histogram[number]
        for number in range(1, len(TRAIN_SIGNERS) + 1)
    }
    clip_histogram = {
        str(number): class_clip_histogram[number]
        for number in sorted(class_clip_histogram)
    }
    return {
        "raw_metadata_clips": len(raw),
        "usable_clips": total_clips,
        "total_frames": total_frames,
        "distinct_classes": len(labels),
        "signer_distribution": signer_rows,
        "quality_control": _quality_summary(raw, "train"),
        "class_support": {
            "mean_clips_per_class": round(total_clips / len(labels), 4),
            "median_clips_per_class": float(statistics.median(class_counts.values())),
            "minimum_clips_per_class": min(class_counts.values()),
            "maximum_clips_per_class": max(class_counts.values()),
            "class_count_histogram": clip_histogram,
            "distinct_signer_coverage_histogram": coverage_histogram,
            "classes_with_one_signer": one_signer_classes,
            "classes_with_two_or_three_signers": [
                row["sentence_class"]
                for row in class_rows
                if 2 <= row["distinct_training_signers"] <= 3
            ],
            "classes_with_four_or_five_signers": [
                row["sentence_class"]
                for row in class_rows
                if row["distinct_training_signers"] >= 4
            ],
            "balanced_all_five_signers_classes": balanced,
            "balanced_definition": (
                "All five signers are represented and max-minus-min clips per signer is at most one."
            ),
            "maximum_clips_in_any_signer_class_cell": maximum_per_signer_class,
            "casefold_duplicate_label_groups": [
                group for group in casefolded.values() if len(group) > 1
            ],
        },
        "classes": class_rows,
        "signer_class_matrix": class_matrix,
        "matrix_summary": {
            "possible_signer_class_cells": len(TRAIN_SIGNERS) * len(labels),
            "observed_signer_class_cells": total_clips,
            "missing_signer_class_cells": len(TRAIN_SIGNERS) * len(labels) - total_clips,
            "row_totals_by_signer": {
                signer: sum(class_matrix[signer].values())
                for signer in TRAIN_SIGNERS
            },
            "column_totals_by_class": {
                row["sentence_class"]: row["training_clips"]
                for row in class_rows
            },
        },
        "validation_comparison": {
            "usable_validation_classes": len(validation_labels),
            "classes_present_in_validation_but_absent_from_training": sorted(
                validation_labels - train_labels
            ),
            "training_classes_absent_from_validation": sorted(
                train_labels - validation_labels
            ),
            "validation_clip_counts_by_class": {
                label: sum(_label(record) == label for record in validation)
                for label in sorted(validation_labels)
            },
        },
    }


def _fold_comparison(
    training: Sequence[Mapping[str, Any]],
    corrected_results: Mapping[str, Any],
) -> Dict[str, Any]:
    protocol = corrected_results["protocol"]
    aggregates = corrected_results["aggregates"]["per_fold"]
    outer_signers = protocol["outer_signers"]
    development_signers = protocol["development_signers_by_fold"]
    all_labels = {_label(record) for record in training}
    folds: Dict[str, Dict[str, Any]] = {}

    for fold in sorted(outer_signers, key=int):
        heldout = str(outer_signers[fold])
        development = [str(signer) for signer in development_signers[fold]]
        heldout_rows = [record for record in training if _signer(record) == heldout]
        development_labels = {
            _label(record) for record in training
            if _signer(record) in development
        }
        heldout_counts = Counter(_label(record) for record in heldout_rows)
        shared_labels = set(heldout_counts) & development_labels
        unseen_labels = set(heldout_counts) - development_labels
        development_support_histogram = Counter(
            sum(
                any(
                    _signer(record) == signer and _label(record) == label
                    for record in training
                )
                for signer in development
            )
            for label in all_labels
        )

        aggregate = aggregates[fold]
        run_count = int(aggregate["run_count"])
        expected_shared_slots = sum(
            count for label, count in heldout_counts.items()
            if label in development_labels
        ) * run_count
        expected_unseen_slots = sum(
            count for label, count in heldout_counts.items()
            if label not in development_labels
        ) * run_count
        expected_heldout_slots = len(heldout_rows) * run_count
        if (
            aggregate["heldout_samples"] != expected_heldout_slots
            or aggregate["shared_samples"] != expected_shared_slots
            or aggregate["unseen_samples"] != expected_unseen_slots
        ):
            raise RuntimeError(f"Fold {fold} metadata coverage disagrees with saved sample denominators.")

        metrics = aggregate["metrics"]
        folds[fold] = {
            "outer_signer": heldout,
            "development_signers": development,
            "development_classes_covered": len(development_labels),
            "development_classes_missing": sorted(all_labels - development_labels),
            "development_class_signer_support_histogram": {
                str(number): development_support_histogram[number]
                for number in range(len(development) + 1)
            },
            "heldout_unique_clips": len(heldout_rows),
            "heldout_unique_classes": len(heldout_counts),
            "shared_heldout_unique_classes": len(shared_labels),
            "unseen_heldout_unique_classes": len(unseen_labels),
            "unseen_heldout_classes": sorted(unseen_labels),
            "shared_heldout_unique_clips": sum(
                count for label, count in heldout_counts.items()
                if label in development_labels
            ),
            "unseen_heldout_unique_clips": sum(
                count for label, count in heldout_counts.items()
                if label not in development_labels
            ),
            "saved_evaluation_slots_across_seeds": {
                "heldout": int(aggregate["heldout_samples"]),
                "shared": int(aggregate["shared_samples"]),
                "unseen": int(aggregate["unseen_samples"]),
            },
            "corrected_exp6b_aggregate": {
                "run_count": run_count,
                "full_correct": int(aggregate["full_correct"]),
                "shared_correct": int(aggregate["shared_correct"]),
                "unseen_correct": int(aggregate["unseen_correct"]),
                "full_accuracy_pooled": float(aggregate["full_accuracy_pooled"]),
                "shared_accuracy_pooled": float(aggregate["shared_accuracy_pooled"]),
                "full_accuracy_seed_mean": float(metrics["full"]["accuracy"]["mean"]),
                "full_accuracy_seed_sample_sd": float(metrics["full"]["accuracy"]["std_sample"]),
                "shared_accuracy_seed_mean": float(metrics["shared"]["accuracy"]["mean"]),
                "shared_accuracy_seed_sample_sd": float(metrics["shared"]["accuracy"]["std_sample"]),
                "shared_active_macro_f1_seed_mean": float(
                    metrics["shared"]["active_macro_f1"]["mean"]
                ),
                "shared_active_macro_f1_seed_sample_sd": float(
                    metrics["shared"]["active_macro_f1"]["std_sample"]
                ),
            },
        }

    return {
        "source": "reports/exp6b_corrected_loso_results.json",
        "aggregation_note": (
            "Fold metrics come only from the saved corrected results aggregates. Evaluation-slot "
            "denominators sum five seed runs; held-out clip counts below are unique metadata clips."
        ),
        "predictions_opened_or_recomputed": False,
        "folds": folds,
        "overall_25_run_corrected_aggregates": {
            "full_correct": sum(row["corrected_exp6b_aggregate"]["full_correct"] for row in folds.values()),
            "full_evaluation_slots": sum(
                row["saved_evaluation_slots_across_seeds"]["heldout"]
                for row in folds.values()
            ),
            "shared_correct": sum(row["corrected_exp6b_aggregate"]["shared_correct"] for row in folds.values()),
            "shared_evaluation_slots": sum(
                row["saved_evaluation_slots_across_seeds"]["shared"]
                for row in folds.values()
            ),
        },
    }


def _validate_result(result: Mapping[str, Any]) -> None:
    training = result["training"]
    validation = result["validation"]
    classes = training["classes"]
    matrix = training["signer_class_matrix"]
    if len(classes) != 71 or len({row["sentence_class"] for row in classes}) != 71:
        raise RuntimeError("The complete training class table must contain 71 unique classes.")
    if any(len(matrix[signer]) != 71 for signer in TRAIN_SIGNERS):
        raise RuntimeError("Every signer matrix row must contain all 71 classes.")
    if any(
        matrix[signer][row["sentence_class"]] != row["clips_per_signer"][signer]
        for signer in TRAIN_SIGNERS
        for row in classes
    ):
        raise RuntimeError("Class table and signer-by-class matrix disagree.")
    if any(
        sum(row["clips_per_signer"].values()) != row["training_clips"]
        or sum(count > 0 for count in row["clips_per_signer"].values())
        != row["distinct_training_signers"]
        for row in classes
    ):
        raise RuntimeError("A class total or distinct-signer count is inconsistent.")
    if any(
        sum(matrix[signer].values()) != training["signer_distribution"][signer]["usable_clips"]
        for signer in TRAIN_SIGNERS
    ):
        raise RuntimeError("Signer matrix row totals do not match signer clip totals.")
    if sum(row["training_clips"] for row in classes) != training["usable_clips"]:
        raise RuntimeError("Class matrix column totals do not match usable training clips.")
    if training["matrix_summary"]["missing_signer_class_cells"] != 57:
        raise RuntimeError("Signer-class missing-cell count does not reconcile.")
    if any(row["distinct_training_signers"] != row["training_clips"] for row in classes):
        raise RuntimeError("This inventory is expected to contain at most one clip per signer-class cell.")
    if any(count != 1 for count in validation["validation_clip_counts_by_class"].values()):
        raise RuntimeError("Validation metadata is expected to have one usable clip per active class.")
    if sum(row["qc_failed_clips"] for row in training["quality_control"]["by_signer"].values()) != 19:
        raise RuntimeError("Training QC exclusion total does not reconcile.")
    if sum(row["other_qc_failure"] for row in training["quality_control"]["by_signer"].values()) != 0:
        raise RuntimeError("Unexpected non-duration training QC exclusion was found.")
    if validation["quality_control"]["by_signer"][VALIDATION_SIGNER]["qc_failed_clips"] != 5:
        raise RuntimeError("Validation QC exclusion total does not reconcile.")

    folds = result["corrected_exp6b_fold_comparison"]["folds"]
    if set(folds) != {"1", "2", "3", "4", "5"}:
        raise RuntimeError("Corrected Experiment 6B aggregates must contain five outer folds.")
    for row in folds.values():
        if sum(row["development_class_signer_support_histogram"].values()) != 71:
            raise RuntimeError("Fold development support histogram must cover all 71 classes.")
        if row["corrected_exp6b_aggregate"]["run_count"] != 5:
            raise RuntimeError("Each fold must aggregate five saved seed runs.")

    pooled = result["corrected_exp6b_fold_comparison"]["overall_25_run_corrected_aggregates"]
    if (
        pooled["full_correct"] != 250
        or pooled["full_evaluation_slots"] != 1490
        or pooled["shared_correct"] != 250
        or pooled["shared_evaluation_slots"] != 1480
    ):
        raise RuntimeError("Saved corrected Experiment 6B pooled aggregate totals do not reconcile.")


def _build_result() -> Dict[str, Any]:
    train_raw = _read_split_metadata("train")
    validation_raw = _read_split_metadata("validation")
    train, validation = _prepare_metadata(train_raw, validation_raw)
    if {_signer(record) for record in train} != set(TRAIN_SIGNERS):
        raise RuntimeError("Usable training metadata does not contain exactly Signers 1-5.")
    if {_signer(record) for record in validation} != {VALIDATION_SIGNER}:
        raise RuntimeError("Usable validation metadata does not contain only Signer 6.")

    with EXP6B_RESULTS.open("r", encoding="utf-8") as file:
        corrected_results = json.load(file)
    if corrected_results["execution"]["signer_7_accessed"] is not False:
        raise RuntimeError("Saved corrected Experiment 6B isolation declaration is not clear.")
    if corrected_results["execution"]["test_partition_accessed"] is not False:
        raise RuntimeError("Saved corrected Experiment 6B isolation declaration is not clear.")

    training = _training_summary(train_raw, train, validation)
    fold_comparison = _fold_comparison(train, corrected_results)
    missing_cells = training["matrix_summary"]["missing_signer_class_cells"]
    usable_frames_by_signer = sum(
        row["total_frames"] for row in training["signer_distribution"].values()
    )
    if (
        len(train_raw) != 317
        or len(train) != 298
        or len(validation_raw) != 66
        or len(validation) != 61
        or usable_frames_by_signer != 26775
        or missing_cells != 57
        or len(training["classes"]) != 71
    ):
        raise RuntimeError("Metadata inventory differs from the verified expected counts.")

    return {
        "investigation": "Experiment 6C.2 - Signer and Class Coverage Investigation",
        "status": "read_only_metadata_and_saved_aggregate_audit",
        "scope": {
            "metadata_directories_read": [
                "data/processed/isl_csltr_tensors_v2/train",
                "data/processed/isl_csltr_tensors_v2/validation",
            ],
            "saved_results_read": [
                "reports/exp6b_corrected_loso_results.json (protocol and aggregate fields only)"
            ],
            "training_signers": list(TRAIN_SIGNERS),
            "validation_signer": VALIDATION_SIGNER,
            "metadata_only": True,
            "feature_or_prediction_arrays_opened": False,
            "model_or_checkpoint_loaded": False,
            "training_or_inference_performed": False,
            "signer_7_or_prohibited_partition_accessed": False,
            "validation_performance_used_for_model_selection": False,
            "label_rule": "Exact sentence_text after strip; the existing encoder is case-sensitive.",
            "usable_definition": (
                "Existing loader QC/suitability and label filters, plus frames_extracted >= 10; "
                "frame counts are taken from metadata, not feature tensors."
            ),
        },
        "training": training,
        "validation": {
            "raw_metadata_clips": len(validation_raw),
            "usable_clips": len(validation),
            "total_frames": sum(_frames(record) for record in validation),
            "sequence_length_frames": _length_summary(
                [_frames(record) for record in validation]
            ),
            "quality_control": _quality_summary(validation_raw, "validation"),
            **training["validation_comparison"],
        },
        "corrected_exp6b_fold_comparison": fold_comparison,
        "scientific_interpretation": {
            "signer_clip_imbalance": (
                "Usable clip counts are close across five signers; clip-count balance does not "
                "mean equal temporal exposure."
            ),
            "signer_frame_imbalance": (
                "Total frame shares vary more than clip shares because sequence lengths differ."
            ),
            "class_imbalance": (
                "Class clip totals range from one to five. Most classes have five clips, but "
                "17 classes are represented by only two or three signers and two by one signer."
            ),
            "cross_signer_sufficiency": (
                "Five development signers support descriptive nested LOSO, but are insufficient "
                "to establish robust generalization across the broader signer population."
            ),
            "causal_claim": False,
        },
        "recommendations": [
            "Collect additional independent signers, with each sentence represented across signers rather than adding clips to already well-covered signer-class cells.",
            "Prioritize the two single-signer classes and the six two-signer classes; preserve signer-disjoint evaluation.",
            "Collect repeated clips or sessions per signer-class cell to estimate within-signer and session variability; equal clip counts alone do not measure signing-style diversity.",
            "Track both clip-level balance and total frame exposure. Do not reweight or discard signers based on this descriptive audit alone.",
            "Next experiment: a pre-registered coverage-controlled nested cross-signer study after data collection, comparing the current dataset with a cohort in which every target class has support from at least four independent signers and repeated clips where feasible.",
        ],
        "limitations": [
            "The audit uses metadata only; it does not validate feature-array integrity or re-evaluate model predictions.",
            "Only five training signers and one existing validation signer are available; five seeds do not create more independent signers.",
            "The current usable data contain at most one clip in each signer-class cell, so within-signer stylistic variation is not estimable from this inventory.",
            "QC exclusions are not random: 19 training and five validation records fail existing duration bounds.",
            "Cross-signer fold performance is descriptive and confounded with signer identity, class coverage, clip duration, and seed variation.",
            "The validation comparison measures label coverage only. No validation performance was used to tune or select a model.",
            "Signer 7 and the prohibited partition were not accessed; no conclusions are made about them.",
        ],
        "verification": {
            "raw_train_metadata_clips": len(train_raw),
            "usable_train_clips": len(train),
            "usable_train_classes": len(training["classes"]),
            "signer_class_matrix_rows_sum_to_usable_clips": sum(
                training["matrix_summary"]["row_totals_by_signer"].values()
            ) == len(train),
            "signer_class_matrix_columns_sum_to_usable_clips": sum(
                training["matrix_summary"]["column_totals_by_class"].values()
            ) == len(train),
            "validation_usable_clips": len(validation),
            "fold_denominators_match_metadata": True,
            "saved_corrected_exp6b_run_count": sum(
                fold["corrected_exp6b_aggregate"]["run_count"]
                for fold in fold_comparison["folds"].values()
            ),
        },
    }


def _fmt_length(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def _render_markdown(result: Mapping[str, Any]) -> str:
    training = result["training"]
    validation = result["validation"]
    lines = [
        "# Experiment 6C.2 - Signer and Class Coverage Investigation",
        "",
        "**Status:** Read-only metadata and saved-aggregate investigation",
        "",
        "## Executive findings",
        "",
        f"- The usable training inventory is **{training['usable_clips']} clips, "
        f"{training['total_frames']:,} frames, and {training['distinct_classes']} exact sentence classes** "
        f"from Signers 1-5.",
        "- Clip counts are close across signers, but frame contributions differ more because "
        "sequence durations vary; Signer 2 supplies the smallest frame share and Signer 5 the largest.",
        "- Class support is incomplete for some labels: two classes have one signer, six have two, "
        "and nine have three. Forty-one classes have one clip from each of all five signers.",
        "- Every observed signer-class cell contains at most one clip. Thus class coverage is "
        "directly limited by signer coverage, and within-signer style/session variation cannot be estimated.",
        f"- Signer 6 validation has {validation['usable_clips']} usable clips over "
        f"{validation['usable_validation_classes']} classes; no validation class is absent from training, "
        f"while {len(validation['training_classes_absent_from_validation'])} training classes have no "
        "validation support.",
        "- Corrected Experiment 6B shows a descriptive performance range across held-out Signers 1-5. "
        "The lowest fold has two held-out classes absent from its development vocabulary, but another "
        "low-performing fold has complete class vocabulary; coverage alone does not explain the outcomes.",
        "",
        "**Conclusion:** Clip-count signer imbalance is small, but temporal exposure is uneven and "
        "class-by-signer support is incomplete. Five training signers are not enough to establish "
        "general cross-signer reliability. These are descriptive findings, not proof that imbalance "
        "caused low performance.",
        "",
        "## Scope, definitions, and safeguards",
        "",
        "Only metadata from the explicit `train` and `validation` directories was read. The saved "
        "corrected Experiment 6B JSON was used only for protocol and aggregate fold fields; no "
        "prediction arrays were opened or recomputed. No feature tensors, models, or checkpoints were "
        "loaded, and no training or inference was performed. Validation labels were used only to "
        "measure coverage, not to tune a model.",
        "",
        "A usable training clip follows the existing dataset loader's `qc_pass`, "
        "`suitability_for_training`, minimum-frame, and nonempty-label filters; the frame threshold "
        "is 10. Usable validation metadata follows `qc_pass`, verified-signer, minimum-frame, and "
        "nonempty-label filters. Frame counts here use `frames_extracted` metadata. Labels are exact "
        "`sentence_text.strip()` strings; the existing encoder does not case-normalize them. QC duration "
        "bounds are 30-160 frames inclusive.",
        "",
        "Sources: [dataset loader](../backend/app/ml/dataset.py#L79), "
        "[label encoder](../backend/app/ml/labels.py#L20), "
        "[preprocessing duration bounds](../scripts/preprocess_isl_csltr.py#L63), "
        "[QC duration check](../scripts/preprocess_isl_csltr.py#L574), and "
        "[corrected Experiment 6B results](../reports/exp6b_corrected_loso_results.json).",
        "",
        "## Signer distribution and QC exclusions",
        "",
        "The clip share and frame share use the usable training set as their respective denominators. "
        "Sequence-length quartiles use linear interpolation over metadata frame counts.",
        "",
        "| Signer | Raw metadata clips | Usable clips | Clip share | Total frames | Frame share | Length min | P25 | Median | Mean | P75 | Max | Classes covered |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for signer in TRAIN_SIGNERS:
        row = training["signer_distribution"][signer]
        lengths = row["sequence_length_frames"]
        quality = training["quality_control"]["by_signer"][signer]
        lines.append(
            f"| {signer} | {quality['raw_metadata_clips']} | {row['usable_clips']} | "
            f"{row['clip_share']*100:.1f}% | {row['total_frames']:,} | "
            f"{row['frame_share']*100:.1f}% | {lengths['min']} | "
            f"{_fmt_length(lengths['p25'])} | {_fmt_length(lengths['median'])} | "
            f"{_fmt_length(lengths['mean'])} | {_fmt_length(lengths['p75'])} | "
            f"{lengths['max']} | {row['distinct_classes']} |"
        )

    lines += [
        "",
        "Clip counts range from 57 to 63 (max/min 1.11), whereas frame shares range from "
        "14.4% to 24.8%. The latter reflects differing durations and is not by itself evidence "
        "of a training bug or a causal signer effect. The training dataset samples clips, not "
        "individual frames, as examples.",
        "",
        "| Signer | Raw clips | QC pass | QC excluded | Short (<30 frames) | Long (>160 frames) | Usable |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for signer in TRAIN_SIGNERS:
        row = training["quality_control"]["by_signer"][signer]
        lines.append(
            f"| {signer} | {row['raw_metadata_clips']} | {row['qc_pass_clips']} | "
            f"{row['qc_failed_clips']} | {row['qc_failed_short_duration']} | "
            f"{row['qc_failed_long_duration']} | {row['usable_clips']} |"
        )
    lines += [
        "",
        f"Across Signers 1-5, {training['raw_metadata_clips']} metadata records yielded "
        f"{training['usable_clips']} usable clips. All {training['quality_control']['by_signer']['1']['qc_failed_clips'] + sum(training['quality_control']['by_signer'][s]['qc_failed_clips'] for s in TRAIN_SIGNERS[1:])} "
        "QC exclusions were duration-bound failures under the existing 30-160-frame rule; no other "
        "QC-failure category was present in the metadata. These exclusions are part of the observed "
        "data-selection process.",
        "",
        "## Class coverage and signer-by-class matrix",
        "",
        f"Training contains {training['distinct_classes']} exact label strings and "
        f"{training['usable_clips']} clips ({training['class_support']['mean_clips_per_class']:.2f} "
        f"clips/class on average; median {training['class_support']['median_clips_per_class']:.0f}). "
        "A class is called balanced here only when all five signers are represented and the "
        "maximum-minus-minimum signer clip count is at most one. This operational definition does "
        "not imply equal signing-style diversity.",
        "",
        "The table is the full class-by-signer matrix (transpose orientation: class rows, signer "
        "columns), with per-class totals and validation support.",
        "",
        "| Sentence class | S1 | S2 | S3 | S4 | S5 | Train clips | Train signers | Validation clips | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in training["classes"]:
        values = row["clips_per_signer"]
        lines.append(
            f"| {row['sentence_class']} | {values['1']} | {values['2']} | {values['3']} | "
            f"{values['4']} | {values['5']} | {row['training_clips']} | "
            f"{row['distinct_training_signers']} | {row['validation_clips']} | "
            f"{row['coverage_profile']} |"
        )

    support = training["class_support"]
    lines += [
        "",
        "Class-count histogram (number of classes by training-clip count): "
        + ", ".join(
            f"{clips} clip(s): {count}"
            for clips, count in support["class_count_histogram"].items()
        )
        + ".",
        "Distinct-signer histogram: "
        + ", ".join(
            f"{signers} signer(s): {count} class(es)"
            for signers, count in support["distinct_signer_coverage_histogram"].items()
        )
        + ".",
        "",
        f"There are {training['matrix_summary']['observed_signer_class_cells']} observed cells and "
        f"{training['matrix_summary']['missing_signer_class_cells']} missing cells in the "
        f"{training['matrix_summary']['possible_signer_class_cells']}-cell matrix. "
        f"The {len(support['classes_with_one_signer'])} one-signer classes are: "
        + (", ".join(f"`{label}`" for label in support["classes_with_one_signer"]) or "none")
        + ". The two single-signer classes are both represented only by Signer 2. "
        f"{len(support['balanced_all_five_signers_classes'])} classes meet the defined all-five "
        "balanced criterion. No signer contributes more than one clip to any exact class.",
        "",
        "## Signer-class interaction",
        "",
        "| Signer | Usable clips | Distinct classes | Classes absent for signer | Matrix row total |",
        "|---|---:|---:|---:|---:|",
    ]
    for signer in TRAIN_SIGNERS:
        row = training["signer_distribution"][signer]
        lines.append(
            f"| {signer} | {row['usable_clips']} | {row['distinct_classes']} | "
            f"{training['distinct_classes']-row['distinct_classes']} | "
            f"{training['matrix_summary']['row_totals_by_signer'][signer]} |"
        )
    lines += [
        "",
        "Signer counts are relatively even, and each represented class cell is one clip. The main "
        "interaction is therefore missing coverage rather than repeated clips from a dominant "
        "signer: some classes are absent for one or more signers, and Signer 2 uniquely supplies "
        "two classes. Equal clip counts do not measure variation in signing style, session, or "
        "within-signer repeatability.",
        "",
        "## Signer 6 validation coverage",
        "",
        f"Validation metadata contains {validation['raw_metadata_clips']} records, of which "
        f"{validation['usable_clips']} pass the existing filters. It covers "
        f"{validation['usable_validation_classes']} classes, with "
        f"{len(validation['classes_present_in_validation_but_absent_from_training'])} labels "
        "absent from training and "
        f"{len(validation['training_classes_absent_from_validation'])} training labels absent "
        "from validation. These are coverage counts only; no validation scores were used.",
        "",
        "Validation classes absent from training: "
        + (
            ", ".join(
                f"`{label}`"
                for label in validation["classes_present_in_validation_but_absent_from_training"]
            )
            or "None."
        ),
        "",
        "Training classes absent from validation: "
        + ", ".join(
            f"`{label}`"
            for label in validation["training_classes_absent_from_validation"]
        )
        + ".",
        "",
        "All validation classes have one usable clip in the metadata. Lack of validation support "
        "for a training class is not the same as lack of training support: the absent-validation "
        "list includes classes that are present in training, including the two Signer-2-only labels.",
        "",
        "Validation QC exclusions:",
        "",
        "| Signer | Raw metadata clips | QC pass | QC excluded | Short (<30 frames) | Long (>160 frames) | Usable |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    val_quality = validation["quality_control"]["by_signer"][VALIDATION_SIGNER]
    lines.append(
        f"| 6 | {val_quality['raw_metadata_clips']} | {val_quality['qc_pass_clips']} | "
        f"{val_quality['qc_failed_clips']} | {val_quality['qc_failed_short_duration']} | "
        f"{val_quality['qc_failed_long_duration']} | {val_quality['usable_clips']} |"
    )

    lines += [
        "",
        "## Corrected Experiment 6B fold comparison",
        "",
        "This section uses only saved corrected-6B protocol and aggregate fields. Metrics are not "
        "recomputed from predictions. Each outer-fold aggregate sums five seed runs; `unique clips` "
        "comes from permitted training metadata, while evaluation-slot denominators count one "
        "clip again for each seed. Seed mean and sample SD are shown separately from pooled accuracy.",
        "",
        "| Fold / held-out signer | Development classes | Dev support histogram (signers: classes) | Held-out unique clips / classes | Shared / unseen unique clips | Evaluation slots full/shared/unseen | Full accuracy mean +/- SD; pooled | Shared accuracy mean +/- SD; pooled | Shared active macro-F1 mean +/- SD |",
        "|---|---:|---|---:|---:|---|---|---|---|",
    ]
    folds = result["corrected_exp6b_fold_comparison"]["folds"]
    for fold, row in folds.items():
        agg = row["corrected_exp6b_aggregate"]
        support_text = ", ".join(
            f"{number}:{count}"
            for number, count in row["development_class_signer_support_histogram"].items()
        )
        slots = row["saved_evaluation_slots_across_seeds"]
        lines.append(
            f"| {fold} / {row['outer_signer']} | {row['development_classes_covered']}/71 | "
            f"{support_text} | {row['heldout_unique_clips']} / {row['heldout_unique_classes']} | "
            f"{row['shared_heldout_unique_clips']} / {row['unseen_heldout_unique_clips']} | "
            f"{slots['heldout']}/{slots['shared']}/{slots['unseen']} | "
            f"{agg['full_accuracy_seed_mean']*100:.2f}% +/- "
            f"{agg['full_accuracy_seed_sample_sd']*100:.2f}%; "
            f"{agg['full_correct']}/{slots['heldout']} = "
            f"{agg['full_accuracy_pooled']*100:.2f}% | "
            f"{agg['shared_accuracy_seed_mean']*100:.2f}% +/- "
            f"{agg['shared_accuracy_seed_sample_sd']*100:.2f}%; "
            f"{agg['shared_correct']}/{slots['shared']} = "
            f"{agg['shared_accuracy_pooled']*100:.2f}% | "
            f"{agg['shared_active_macro_f1_seed_mean']*100:.2f}% +/- "
            f"{agg['shared_active_macro_f1_seed_sample_sd']*100:.2f}% |"
        )
    lines += [
        "",
        "Fold 2 (Signer 2) has two held-out classes absent from its four-signer development set; "
        "its two unseen unique clips account for ten unseen evaluation slots across five seeds. "
        "Fold 2 is the lowest-performing fold, which is consistent with a possible coverage "
        "contribution but does not establish one. Fold 1 is also low-performing despite all 71 "
        "classes being present in development. Folds 3 and 4 have complete development vocabulary "
        "and higher scores, while Fold 5 has complete vocabulary and intermediate performance. "
        "The five-fold pattern is not a causal or statistically reliable test of coverage effects.",
        "",
        "## Scientific interpretation and limitations",
        "",
        "- **Signer clip imbalance:** small in usable clip counts (57-63), so the data are not dominated by one signer by clip count.",
        "- **Temporal exposure imbalance:** meaningful in total frames (frame shares 14.4%-24.8%); clip-count balance does not equal frame-count balance.",
        "- **Class imbalance:** present as uneven support (one to five clips/class), though 41/71 classes have five clips and the mean is about 4.2.",
        "- **Class diversity across signers:** incomplete for 30/71 classes; 17 have at most three signers, and two have only one.",
        "- **Cross-signer sufficiency:** limited. Five training signers support a descriptive nested LOSO estimate but not a stable claim about the broader signer population.",
        "- **Data collection limitation:** there is at most one usable clip in each signer-class cell, preventing estimation of within-signer repeatability or style diversity.",
        "- **QC selection:** duration-bound failures remove 19 training records and five validation records; excluded clips may not be exchangeable with retained clips.",
        "- **Confounding:** outer-fold scores combine signer identity, class coverage, sequence length, and seed variation; no causal attribution is possible.",
        "",
        "## Evidence-backed recommendations and next experiment",
        "",
        "1. Collect more independent signers and distribute each target sentence across signers. Prioritize the two single-signer and six two-signer classes.",
        "2. Collect repeated clips across sessions for each signer-class pair. This is necessary to separate signer variation from within-signer and session variation.",
        "3. Monitor both clip shares and frame shares during collection and training. Do not automatically rebalance or exclude signers based only on these descriptive totals.",
        "4. **Recommended next experiment:** after coverage expansion, pre-register a coverage-controlled nested cross-signer comparison. Require at least four independent signers per target class and repeated clips where feasible; compare the current collection protocol with the expanded cohort under identical folds, seeds, and epoch selection. Keep the validation signer out of tuning and reserve new signers for external confirmation.",
        "",
        "## Limitations and access record",
        "",
        "This was a metadata-only inventory and aggregate-results review. It did not load landmark arrays, labels from any other partition, predictions, checkpoints, or models; it did not train or run inference. Signer 7 and the prohibited partition were not accessed. Existing Experiment 6B aggregates are system-level descriptive results, not independent samples of new signers. The class matrix measures count coverage, not signing-style diversity.",
        "",
        "Machine-readable counts and verification flags: [JSON report](../reports/exp6c2_signer_class_coverage.json).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    result = _build_result()
    _validate_result(result)
    OUTPUT_JSON.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    OUTPUT_MD.write_text(_render_markdown(result), encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON.relative_to(ROOT)}")
    print(f"Wrote {OUTPUT_MD.relative_to(ROOT)}")
    print(
        "Verified metadata: "
        f"{result['training']['usable_clips']} usable train clips, "
        f"{result['training']['distinct_classes']} classes, "
        f"{result['validation']['usable_clips']} usable validation clips, "
        f"{result['verification']['saved_corrected_exp6b_run_count']} corrected outer runs."
    )


if __name__ == "__main__":
    main()
