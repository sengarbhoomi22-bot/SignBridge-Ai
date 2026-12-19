"""Build a read-only Experiment 6D plan from the saved 6C.2 summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping


ROOT = Path(__file__).resolve().parents[1]
SOURCE_JSON = ROOT / "reports" / "exp6c2_signer_class_coverage.json"
OUTPUT_JSON = ROOT / "reports" / "exp6d_data_sufficiency_and_collection_strategy.json"
OUTPUT_MD = ROOT / "docs" / "exp6d-data-sufficiency-and-collection-strategy.md"
SIGNERS = ("1", "2", "3", "4", "5")
TARGETS = (3, 4, 5)


def _priority(signers: int) -> Dict[str, str]:
    priorities = {
        1: (
            "P0 - highest",
            "Only one training signer is represented; recruit at least two additional "
            "independent signers for the proposed three-signer floor.",
        ),
        2: (
            "P1 - high",
            "Only two training signers are represented; one additional independent signer "
            "would reach the proposed three-signer floor.",
        ),
        3: (
            "P2 - medium",
            "Three signers meet the proposed initial floor but not the proposed four-signer "
            "coverage target.",
        ),
        4: (
            "P3 - coverage completion",
            "Four signers are represented; one missing existing-signer cell remains for the "
            "proposed all-five target.",
        ),
        5: (
            "P4 - maintain / repeat",
            "All five existing training signers are represented; prioritize independent "
            "repeat takes and new-signer coverage rather than counting a same-signer repeat "
            "as new signer diversity.",
        ),
    }
    tier, reason = priorities[signers]
    return {
        "tier": tier,
        "reason": reason,
        "status": "PROPOSED",
    }


def _class_plan(source: Mapping[str, Any]) -> List[Dict[str, Any]]:
    matrix = source["training"]["signer_class_matrix"]
    plan: List[Dict[str, Any]] = []
    for row in source["training"]["classes"]:
        label = row["sentence_class"]
        counts = {signer: int(matrix[signer][label]) for signer in SIGNERS}
        current_signers = sum(count > 0 for count in counts.values())
        if (
            sum(counts.values()) != row["training_clips"]
            or current_signers != row["distinct_training_signers"]
        ):
            raise RuntimeError(f"Saved 6C.2 class summary does not reconcile for {label!r}.")
        if max(counts.values()) > 1:
            raise RuntimeError(f"More than one usable clip in a signer-class cell: {label!r}.")
        missing = [signer for signer in SIGNERS if counts[signer] == 0]
        plan.append({
            "sentence_class": label,
            "current_training_recordings": int(row["training_clips"]),
            "current_distinct_signers": current_signers,
            "current_recordings_by_signer": counts,
            "missing_existing_training_signers": missing,
            "additional_signer_diversity_needed": {
                f"at_least_{target}": max(0, target - current_signers)
                for target in TARGETS
            },
            "recommended_priority": _priority(current_signers),
            "priority_reason": _priority(current_signers)["reason"],
        })
    if len(plan) != 71 or len({row["sentence_class"] for row in plan}) != 71:
        raise RuntimeError("The saved 6C.2 summary must contain 71 unique sentence classes.")
    return plan


def _build_result() -> Dict[str, Any]:
    with SOURCE_JSON.open("r", encoding="utf-8") as file:
        source = json.load(file)
    if source["scope"]["metadata_only"] is not True:
        raise RuntimeError("The source 6C.2 artifact does not declare a metadata-only audit.")
    if source["scope"]["signer_7_or_prohibited_partition_accessed"] is not False:
        raise RuntimeError("The source 6C.2 artifact does not declare the required data isolation.")
    if source["scope"]["feature_or_prediction_arrays_opened"] is not False:
        raise RuntimeError("The source 6C.2 artifact does not declare array isolation.")

    training = source["training"]
    class_support = training["class_support"]
    signer_distribution = training["signer_distribution"]
    plan = _class_plan(source)
    priority_counts = {
        tier: sum(row["recommended_priority"]["tier"] == tier for row in plan)
        for tier in sorted({row["recommended_priority"]["tier"] for row in plan})
    }
    gap_totals = {
        f"at_least_{target}": sum(
            row["additional_signer_diversity_needed"][f"at_least_{target}"]
            for row in plan
        )
        for target in TARGETS
    }

    corrected = source["corrected_exp6b_fold_comparison"]
    pooled = corrected["overall_25_run_corrected_aggregates"]
    pooled_metrics = {
        "shared_correct": pooled["shared_correct"],
        "shared_evaluation_slots": pooled["shared_evaluation_slots"],
        "shared_accuracy": round(
            pooled["shared_correct"] / pooled["shared_evaluation_slots"], 4
        ),
        "full_correct": pooled["full_correct"],
        "full_evaluation_slots": pooled["full_evaluation_slots"],
        "full_accuracy": round(
            pooled["full_correct"] / pooled["full_evaluation_slots"], 4
        ),
    }
    if (
        pooled_metrics["shared_correct"] != 250
        or pooled_metrics["shared_evaluation_slots"] != 1480
        or pooled_metrics["full_correct"] != 250
        or pooled_metrics["full_evaluation_slots"] != 1490
    ):
        raise RuntimeError("Corrected 6B pooled aggregate totals do not match the saved summary.")

    return {
        "investigation": "Experiment 6D - Data Sufficiency and Collection Strategy",
        "status": "read_only_planning_analysis_from_saved_6c2_summary",
        "scope": {
            "input_files_read": [
                "reports/exp6c2_signer_class_coverage.json"
            ],
            "metadata_or_dataset_files_read_in_this_analysis": False,
            "feature_or_prediction_arrays_loaded": False,
            "models_or_checkpoints_loaded": False,
            "training_or_inference_performed": False,
            "signer_7_or_prohibited_partition_accessed": False,
            "planning_thresholds_are_empirical_facts": False,
        },
        "current_data": {
            "training_summary": {
                "usable_recordings": training["usable_clips"],
                "total_frames": training["total_frames"],
                "sentence_classes": training["distinct_classes"],
                "signers": list(SIGNERS),
                "class_support_histogram": class_support["class_count_histogram"],
                "class_signer_coverage_histogram": class_support[
                    "distinct_signer_coverage_histogram"
                ],
                "classes_with_one_signer": class_support["classes_with_one_signer"],
                "classes_with_two_or_three_signers": class_support[
                    "classes_with_two_or_three_signers"
                ],
                "classes_with_four_or_five_signers": class_support[
                    "classes_with_four_or_five_signers"
                ],
                "classes_balanced_across_all_five": class_support[
                    "balanced_all_five_signers_classes"
                ],
                "maximum_recordings_in_one_signer_class_cell": class_support[
                    "maximum_clips_in_any_signer_class_cell"
                ],
                "missing_signer_class_cells": training["matrix_summary"][
                    "missing_signer_class_cells"
                ],
            },
            "signer_contributions": {
                signer: {
                    "usable_recordings": signer_distribution[signer]["usable_clips"],
                    "distinct_classes": signer_distribution[signer]["distinct_classes"],
                    "total_frames": signer_distribution[signer]["total_frames"],
                    "clip_share": signer_distribution[signer]["clip_share"],
                    "frame_share": signer_distribution[signer]["frame_share"],
                    "sequence_length_frames": signer_distribution[signer][
                        "sequence_length_frames"
                    ],
                }
                for signer in SIGNERS
            },
            "classes": plan,
            "planning_gap_totals": {
                "status": "PROPOSED signer-class placement counts, not unique people to recruit",
                "additional_signer_class_placements_needed": gap_totals,
                "priority_tier_counts": priority_counts,
            },
            "validation_coverage": {
                "usable_signer_6_recordings": source["validation"]["usable_clips"],
                "covered_classes": source["validation"]["usable_validation_classes"],
                "validation_only_classes": source["validation"][
                    "classes_present_in_validation_but_absent_from_training"
                ],
                "training_classes_without_validation_support": source["validation"][
                    "training_classes_absent_from_validation"
                ],
            },
        },
        "corrected_exp6b_context": {
            "source": "Saved Experiment 6C.2 aggregate extracted from corrected Experiment 6B results.",
            "pooled_25_run_metrics": pooled_metrics,
            "folds": corrected["folds"],
            "interpretation": (
                "Descriptive fold variation; not evidence that signer or class coverage caused "
                "the performance differences."
            ),
        },
        "planning_targets": {
            "status": "PROPOSED project planning targets; not scientifically proven thresholds",
            "minimum_distinct_training_signers_per_class": 3,
            "preferred_distinct_training_signers_per_class": 4,
            "aspirational_coverage_of_all_five_existing_training_signers": 5,
            "target_recordings_per_signer_class_cell": 2,
            "new_validation_signers": 2,
            "new_external_evaluation_signers": 5,
            "recordings_per_class_per_validation_or_evaluation_signer": 2,
            "note": (
                "Repeated recordings improve within-signer sampling but do not count as additional "
                "distinct signers. These values are planning choices for feasibility and should be "
                "reviewed with dataset owners and sign-language experts."
            ),
        },
        "collection_strategy": [
            {
                "status": "PROPOSED",
                "topic": "Signer recruitment and class scheduling",
                "recommendation": (
                    "Recruit new consenting signers beyond Signers 1-5, and collect multiple "
                    "target classes from each participant using a balanced, randomized schedule. "
                    "Where feasible, fill missing cells for existing signers as a separate task."
                ),
            },
            {
                "status": "PROPOSED",
                "topic": "Capture conditions",
                "recommendation": (
                    "Use a documented baseline camera position, framing, resolution, and frame "
                    "rate that keeps both hands and upper body visible. Introduce planned lighting "
                    "and background variation across multiple signers rather than confounding each "
                    "condition with a single signer."
                ),
            },
            {
                "status": "PROPOSED",
                "topic": "Natural signing variation",
                "recommendation": (
                    "Collect independent natural takes with comfortable variation in pace and "
                    "phrasing, and record take/session context. Avoid prompting artificial "
                    "exaggeration or treating repeated takes as signer diversity."
                ),
            },
            {
                "status": "PROPOSED",
                "topic": "Quality control",
                "recommendation": (
                    "Retain the existing QC baseline for the next collection wave, document every "
                    "pass/fail reason, verify signer and sentence labels, review hand/pose coverage, "
                    "and preserve excluded-record counts. Do not silently relax QC to meet quotas."
                ),
            },
            {
                "status": "PROPOSED",
                "topic": "Consent and privacy",
                "recommendation": (
                    "Obtain explicit informed consent for capture, storage, research use, and "
                    "retention; use pseudonymous signer IDs; restrict raw-video access; keep identity "
                    "keys separate; and provide a documented withdrawal and deletion workflow."
                ),
            },
            {
                "status": "PROPOSED",
                "topic": "Metadata and duplicate prevention",
                "recommendation": (
                    "Record canonical class ID and exact label, pseudonymous signer ID, consent "
                    "attestation, session/take IDs, timestamp, device/camera setup, frame rate, "
                    "resolution, capture conditions, take order, self-reported pace when feasible, "
                    "QC metrics/reasons, and file checksum. Check IDs and hashes for exact duplicates "
                    "and review suspected near-duplicates before assignment."
                ),
            },
        ],
        "future_evaluation_design": {
            "status": "PROPOSED protocol; do not use the prohibited existing partition",
            "development": (
                "Use only designated development signers for training and nested signer-level "
                "cross-validation; fit all learned preprocessing and selection within those folds."
            ),
            "validation": (
                "Use at least two separate validation signers for predeclared model selection, with "
                "class support collected before tuning; freeze the pipeline after this stage."
            ),
            "external_evaluation": (
                "Reserve at least five newly recruited, completely unseen signers and evaluate "
                "multiple recordings per class and signer. Keep them unavailable to collection "
                "decisions, model selection, and threshold tuning."
            ),
            "analysis_unit": (
                "Report per-signer metrics and uncertainty across signers; clips and random seeds "
                "are not independent substitutes for signer-level replication."
            ),
            "class_vocabulary": (
                "Collect every target evaluation class in the development vocabulary. Any class "
                "without development support must be declared unseen and reported separately."
            ),
        },
        "readiness_checklist": [
            {
                "status": "PROPOSED_TARGET",
                "criterion": "Training signer coverage",
                "threshold": "At least 3 distinct training signers per class; target 4, with all five existing signers as an aspirational coverage goal.",
            },
            {
                "status": "PROPOSED_TARGET",
                "criterion": "Within-signer replication",
                "threshold": "At least 2 independent usable takes per signer-class cell where feasible; these do not increase the distinct-signer count.",
            },
            {
                "status": "PROPOSED_TARGET",
                "criterion": "Validation coverage",
                "threshold": "At least 2 validation signers and 2 usable recordings per target class per signer, with no development/evaluation signer overlap.",
            },
            {
                "status": "PROPOSED_TARGET",
                "criterion": "External evaluation",
                "threshold": "At least 5 entirely unseen evaluation signers, each covering all target classes with repeated recordings where feasible.",
            },
            {
                "status": "PROPOSED_TARGET",
                "criterion": "Recording quality and provenance",
                "threshold": "Complete consent and metadata for every clip; pass documented QC or retain an explicit exclusion reason; unique clip/session IDs and duplicate checks.",
            },
            {
                "status": "PROPOSED_TARGET",
                "criterion": "Split isolation and reproducibility",
                "threshold": "Signer-disjoint, versioned split manifests; frozen class vocabulary; recorded code/config/data-manifest hashes; predeclared selection and reporting rules.",
            },
        ],
        "recommendations": [
            {
                "status": "PROPOSED",
                "priority": 1,
                "recommendation": "Resolve the two single-signer and six two-signer classes first, while ensuring new signers record across many classes.",
            },
            {
                "status": "PROPOSED",
                "priority": 2,
                "recommendation": "Recruit additional independent signers and fill signer-class coverage before adding many repeats to already covered cells.",
            },
            {
                "status": "PROPOSED",
                "priority": 3,
                "recommendation": "Collect repeated takes and sessions after signer coverage improves, to measure within-signer and capture-condition variation.",
            },
            {
                "status": "PROPOSED",
                "priority": 4,
                "recommendation": "Start the next model experiment only after coverage, consent, QC, duplicate checks, and signer-disjoint split manifests meet the readiness checklist.",
            },
        ],
        "limitations": [
            "All current-data figures are inherited from the saved 6C.2 JSON; this analysis did not revisit raw metadata.",
            "Coverage counts do not measure signing-style, demographic, regional, or within-signer diversity.",
            "The five training signers and one validation signer provide limited independent signer-level evidence.",
            "The proposed thresholds are operational planning targets, not validated minimums or guarantees of improved accuracy.",
            "Additional recordings may fail to help if labels, capture quality, signer coverage, or split isolation are poor.",
            "No model, checkpoint, feature array, prediction array, or prohibited partition was accessed.",
        ],
        "verification": {
            "source_class_rows": len(plan),
            "source_signer_matrix_reconciled": True,
            "all_class_recording_and_signer_counts_reconciled": True,
            "all_planning_targets_and_recommendations_labelled_proposed": True,
            "no_prohibited_data_or_model_access": True,
        },
    }


def _render_markdown(result: Mapping[str, Any]) -> str:
    current = result["current_data"]
    training = current["training_summary"]
    lines = [
        "# Experiment 6D - Data Sufficiency and Collection Strategy",
        "",
        "**Status:** Read-only planning analysis based on saved Experiment 6C.2 results",
        "",
        "## Executive summary",
        "",
        "**Observed:** The permitted training set has 298 usable recordings across 71 classes and "
        "Signers 1-5. Signer clip counts are close (57-63), while frame shares range from 14.4% "
        "to 24.8%. Forty-one classes have one recording from each of all five signers; 17 classes "
        "have only two or three signers, and two are represented only by Signer 2. Each observed "
        "signer-class cell has one usable recording.",
        "",
        "**Interpretation:** Clip-count imbalance is not the main observed coverage gap. The stronger "
        "limitations are incomplete class-by-signer coverage, one recording per represented cell, "
        "uneven frame exposure, and only five independent training signers. These facts do not prove "
        "that coverage caused the low corrected-6B performance or that collecting more data will "
        "automatically improve it.",
        "",
        "**Planning status:** All target numbers and collection priorities below are proposals, not "
        "scientifically established thresholds.",
        "",
        "## Scope and evidence",
        "",
        "This analysis used only the saved [Experiment 6C.2 JSON](../reports/exp6c2_signer_class_coverage.json) "
        "and its cited [coverage report](./exp6c2-signer-class-coverage-investigation.md). It did not "
        "read raw dataset files, feature arrays, prediction arrays, models, or checkpoints. The "
        "[Experiment 6C.1 report](./exp6c1-landmark-representation-investigation.md) found that "
        "descriptive input statistics do not isolate predictive contribution. The [corrected "
        "Experiment 6B report](./exp6b-corrected-cross-signer-report.md) supplies system-level "
        "generalization context, not a causal explanation.",
        "",
        "Current-data values are facts reported in 6C.2. Interpretations and collection/evaluation "
        "recommendations are labeled separately. Coverage targets are explicitly marked as proposals.",
        "",
        "## Current dataset sufficiency",
        "",
        "### Signer contributions",
        "",
        "| Signer | Usable recordings | Distinct classes | Total frames | Clip share | Frame share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for signer in SIGNERS:
        row = current["signer_contributions"][signer]
        lines.append(
            f"| {signer} | {row['usable_recordings']} | {row['distinct_classes']} | "
            f"{row['total_frames']:,} | {row['clip_share']*100:.1f}% | "
            f"{row['frame_share']*100:.1f}% |"
        )

    coverage_histogram = training["class_signer_coverage_histogram"]
    class_histogram = training["class_support_histogram"]
    lines += [
        "",
        f"Signer 1 contributes the fewest distinct classes ({current['signer_contributions']['1']['distinct_classes']}); "
        f"Signer 4 is next ({current['signer_contributions']['4']['distinct_classes']}). Signer 2 has "
        f"the fewest frames ({current['signer_contributions']['2']['total_frames']:,}) despite the "
        "most clips, while Signer 5 has the largest frame share. These are inventory differences, "
        "not proof of signer dominance in model updates or prediction errors.",
        "",
        "### Class support",
        "",
        "| Current usable recordings per class | Number of classes | Distinct signer coverage | Number of classes |",
        "|---:|---:|---:|---:|",
    ]
    for count in range(1, 6):
        lines.append(
            f"| {count} | {class_histogram.get(str(count), 0)} | "
            f"{count} signer(s) | {coverage_histogram.get(str(count), 0)} |"
        )
    lines += [
        "",
        f"The two one-signer classes are {', '.join(f'`{label}`' for label in training['classes_with_one_signer'])}. "
        "Both currently have Signer 2 as their only contributor. Six additional classes have two "
        "signers and nine have three. Forty-one classes have five signers, one recording each. "
        "Across all classes there are "
        f"{training['missing_signer_class_cells']} unfilled cells in the 5-by-71 signer-class matrix.",
        "",
        "### Recording repeats and missing combinations",
        "",
        "The saved 6C.2 matrix has a maximum of "
        f"{training['maximum_recordings_in_one_signer_class_cell']} usable recording per "
        "signer-class cell. Thus every currently represented signer-class combination has only one "
        "usable take; repeatability within a signer cannot be estimated. A repeat take is useful "
        "within-signer evidence, but it does not substitute for a new signer.",
        "",
        "The per-class plan below lists every missing current signer ID and the number of additional "
        "distinct signer placements needed for each proposed target. These counts are class-cell "
        "gaps, not a count of unique people to recruit; a recruited signer can cover many classes.",
        "",
        "## Per-class collection-priority plan",
        "",
        "**Proposed target definitions:** at least 3 distinct signers (initial floor), at least 4 "
        "(preferred target), and all 5 current training signers (aspirational completion target). "
        "These are planning targets only; they are not proven scientific thresholds. New signers "
        "beyond the current five are still needed for a stronger external evaluation.",
        "",
        "| Sentence class | Current recordings | Current signers | Current recordings by signer (S1-S5) | Missing existing signers | Additional signers to >=3 | To >=4 | To all 5 | Proposed priority | Reason |",
        "|---|---:|---:|---|---|---:|---:|---:|---|---|",
    ]
    for row in current["classes"]:
        counts = row["current_recordings_by_signer"]
        distribution = ", ".join(f"S{s}={counts[s]}" for s in SIGNERS)
        gaps = row["additional_signer_diversity_needed"]
        priority = row["recommended_priority"]
        lines.append(
            f"| {row['sentence_class']} | {row['current_training_recordings']} | "
            f"{row['current_distinct_signers']} | {distribution} | "
            f"{', '.join(row['missing_existing_training_signers']) or 'none'} | "
            f"{gaps['at_least_3']} | {gaps['at_least_4']} | {gaps['at_least_5']} | "
            f"{priority['tier']} | {priority['reason']} |"
        )
    gap_totals = current["planning_gap_totals"]["additional_signer_class_placements_needed"]
    lines += [
        "",
        "The priority tiers are proposed collection triage: P0 one-signer classes; P1 two-signer "
        "classes; P2 three-signer classes; P3 four-signer classes; P4 maintain/repeat classes already "
        "covered by all five. Proposed gap totals are "
        f"{gap_totals['at_least_3']} signer-class placements to reach the three-signer floor, "
        f"{gap_totals['at_least_4']} to reach four, and {gap_totals['at_least_5']} to fill all "
        "five existing signer cells. A placement is not a unique participant count.",
        "",
        "## Corrected Experiment 6B context",
        "",
        "The saved corrected-6B aggregates report pooled shared accuracy "
        f"{result['corrected_exp6b_context']['pooled_25_run_metrics']['shared_correct']}/"
        f"{result['corrected_exp6b_context']['pooled_25_run_metrics']['shared_evaluation_slots']} "
        f"({result['corrected_exp6b_context']['pooled_25_run_metrics']['shared_accuracy']:.4f}) "
        "and pooled full accuracy "
        f"{result['corrected_exp6b_context']['pooled_25_run_metrics']['full_correct']}/"
        f"{result['corrected_exp6b_context']['pooled_25_run_metrics']['full_evaluation_slots']} "
        f"({result['corrected_exp6b_context']['pooled_25_run_metrics']['full_accuracy']:.4f}). "
        "These are system-level descriptive results and do not show that coverage caused the errors.",
        "",
        "The 6C.2 fold summary shows the lowest performance for Signer 2, whose fold had two classes "
        "missing from its development vocabulary. Signer 1's fold was also low despite complete "
        "development vocabulary. This pattern is insufficient to attribute performance to class "
        "coverage alone.",
        "",
        "## Proposed recording collection strategy",
        "",
        "Every item in this section is a **proposal**, not an observed dataset property or proven "
        "performance intervention.",
        "",
    ]
    for item in result["collection_strategy"]:
        lines.append(f"- **PROPOSAL - {item['topic']}:** {item['recommendation']}")

    lines += [
        "",
        "### Proposed future evaluation design",
        "",
        "- **PROPOSED - Development:** use designated development signers, including the current training cohort "
        "and additional recruits. Run nested signer-level evaluation and keep all learned preprocessing "
        "and selection inside development folds.",
        "- **PROPOSED - Validation:** reserve at least two separate signers for predeclared model selection; "
        "collect class coverage before tuning and freeze the pipeline afterward.",
        "- **PROPOSED - External evaluation:** reserve at least five new, completely unseen signers with multiple "
        "recordings per target class. Do not use the prohibited existing partition or any signer from "
        "development/validation for this external cohort.",
        "- **PROPOSED - Analysis:** report per-signer results and uncertainty over signers. Seeds and clips from "
        "one signer do not count as independent signer replications.",
        "- **PROPOSED - Vocabulary:** ensure each target class is represented in development; report any class "
        "without training support separately rather than silently treating it as closed-set.",
        "",
        "All cohort sizes and recording counts in this design are **proposed planning targets**, not "
        "validated minima.",
        "",
        "## Proposed data-readiness checklist",
        "",
        "| Status | Criterion | Proposed measurable target |",
        "|---|---|---|",
    ]
    for item in result["readiness_checklist"]:
        lines.append(
            f"| {item['status']} | {item['criterion']} | {item['threshold']} |"
        )
    lines += [
        "",
        "## Final recommendations",
        "",
    ]
    for item in result["recommendations"]:
        lines.append(
            f"{item['priority']}. **PROPOSAL:** {item['recommendation']}"
        )
    lines += [
        "",
        "### Strengths and limits",
        "",
        "- **Observed strengths:** five-signer training inventory; close clip counts; 41 classes "
        "covered once by each signer; a complete class-by-signer count matrix and QC summary.",
        "- **Observed limitations:** 17 classes have at most three signers; two have one signer; "
        "all represented cells have a single usable recording; Signer 6 validation is one signer "
        "with 61 active classes; frame contribution is uneven.",
        "- **Interpretive limit:** signer counts cannot reveal signing-style, dialect, demographic, "
        "or within-person variation. The current fold evidence is descriptive and confounded.",
        "- **PROPOSAL before the next model experiment:** agree the coverage plan with ISL experts and data "
        "stewards, obtain consent, collect/quality-check the prioritized signer-class cells, freeze "
        "signer-disjoint manifests, and meet the proposed readiness criteria. More recordings alone "
        "do not guarantee better generalization.",
        "",
        "## Scientific limitations and access record",
        "",
        "All current statistics were inherited from the saved 6C.2 JSON; no raw metadata was reread "
        "for this planning analysis. No landmark arrays, prediction arrays, models, or checkpoints "
        "were loaded. No training, inference, or hyperparameter experiment was run. The prohibited "
        "partition and Signer 7 were not accessed. Proposed targets are decision aids to make the "
        "next collection wave measurable; they must not be presented as empirically established "
        "accuracy thresholds.",
        "",
        "Machine-readable plan: [Experiment 6D JSON](../reports/exp6d_data_sufficiency_and_collection_strategy.json).",
        "",
    ]
    return "\n".join(lines)


def _validate_result(result: Mapping[str, Any]) -> None:
    training = result["current_data"]["training_summary"]
    classes = result["current_data"]["classes"]
    if len(classes) != 71 or sum(row["current_training_recordings"] for row in classes) != 298:
        raise RuntimeError("Class plan rows do not reconcile to the saved 6C.2 inventory.")
    if any(
        row["additional_signer_diversity_needed"] != {
            f"at_least_{target}": max(0, target - row["current_distinct_signers"])
            for target in TARGETS
        }
        for row in classes
    ):
        raise RuntimeError("A per-class signer coverage gap is inconsistent.")
    if any(row["recommended_priority"]["status"] != "PROPOSED" for row in classes):
        raise RuntimeError("Every per-class priority must be explicitly marked as proposed.")
    if any(item["status"] != "PROPOSED" for item in result["collection_strategy"]):
        raise RuntimeError("Every collection recommendation must be marked as proposed.")
    if any(item["status"] != "PROPOSED" for item in result["recommendations"]):
        raise RuntimeError("Every final recommendation must be marked as proposed.")
    if any(item["status"] != "PROPOSED_TARGET" for item in result["readiness_checklist"]):
        raise RuntimeError("Every readiness threshold must be marked as proposed.")
    if not result["planning_targets"]["status"].startswith("PROPOSED"):
        raise RuntimeError("Planning targets must be explicitly marked as proposed.")
    if not result["future_evaluation_design"]["status"].startswith("PROPOSED"):
        raise RuntimeError("The future evaluation design must be explicitly marked as proposed.")
    if training["missing_signer_class_cells"] != 57:
        raise RuntimeError("Missing signer-class cell total differs from saved 6C.2.")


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
    print(f"Prepared collection priorities for {len(result['current_data']['classes'])} classes.")


if __name__ == "__main__":
    main()
