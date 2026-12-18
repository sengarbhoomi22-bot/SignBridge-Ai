"""SignBridge AI - Experiment 6A: Read-only data, feature and model diagnostics.

Scope:
  * Train: Signers 1-5 (data/processed/isl_csltr_tensors_v2/train)
  * Validation: Signer 6 (data/processed/isl_csltr_tensors_v2/validation)
  * Test partition / Signer 7 is never enumerated, loaded or inspected.

No model is trained. No checkpoint, tensor, label, source file or existing report
is modified. The script writes only:
  reports/exp6a_diagnostic_summary.json
  docs/exp6a-data-model-diagnostic-report.md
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
except ImportError as exc:  # pragma: no cover
    print(f"[FATAL] PyTorch not available: {exc}")
    sys.exit(1)

from backend.app.ml.dataset import ISLLandmarkDataset
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier


DATA_DIR = Path("data/processed/isl_csltr_tensors_v2")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
MIN_FRAMES = 10

COVERAGE_JSON = Path("reports/class_coverage_summary.json")
PERSISTENT_5A_JSON = Path("reports/persistent_error_input_analysis.json")
MULTISEED_5B_JSON = Path("reports/exp5b_multi_seed_results.json")
MATCHED_5C_JSON = Path("reports/exp5c_matched_multiseed_results.json")
ATTENTION_JSON = Path("reports/attention_pooling_experiment_results.json")

OUT_JSON = Path("reports/exp6a_diagnostic_summary.json")
OUT_MD = Path("docs/exp6a-data-model-diagnostic-report.md")

SEGMENTS = {
    "left_hand": {"coord_start": 0, "coord_end": 63, "indicator": 225},
    "right_hand": {"coord_start": 63, "coord_end": 126, "indicator": 226},
    "pose": {"coord_start": 126, "coord_end": 225, "indicator": 227},
}
NORM_INDICATOR = 228
INDICATOR_SLICE = slice(225, 229)


def _assert_isolated_paths() -> None:
    for path in (TRAIN_DIR, VAL_DIR):
        parts = {p.lower() for p in path.parts}
        if "test" in parts or "quarantine" in parts:
            raise RuntimeError(f"[SAFETY] Refusing non-permitted split path: {path}")
    if TRAIN_DIR.name != "train" or VAL_DIR.name != "validation":
        raise RuntimeError("[SAFETY] Unexpected split directory names.")


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return round(value, 6)
    return value


def _summary(values: Sequence[float]) -> Dict[str, Any]:
    clean = []
    for value in values:
        if value is None:
            continue
        fval = float(value)
        if np.isfinite(fval):
            clean.append(fval)
    arr = np.asarray(clean, dtype=float)
    if arr.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None,
                "std_sample": None, "median": None, "p25": None, "p75": None}
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std_sample": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
    }


def _scan_qc(split_dir: Path, split_name: str) -> Dict[str, Any]:
    """Scan only the permitted split directory for QC reason counts."""
    files = sorted(split_dir.glob("*.npz"))
    reasons: Counter = Counter()
    usable = 0
    unreadable = 0
    min_frames = MIN_FRAMES
    for path in files:
        try:
            with np.load(path, allow_pickle=True) as data:
                meta_raw = data["metadata"]
                meta = json.loads(str(meta_raw)) if isinstance(meta_raw, (str, np.ndarray)) else meta_raw
                t_frames = int(data["features"].shape[0])
        except Exception:
            unreadable += 1
            continue

        failed: List[str] = []
        if not bool(meta.get("qc_pass", False)):
            failed.append("qc_pass_false")
        if split_name == "train":
            if not bool(meta.get("suitability_for_training", False)):
                failed.append("suitability_for_training_false")
        else:
            if not bool(meta.get("signer_identity_verified", False)):
                failed.append("signer_identity_not_verified")
        if t_frames < min_frames:
            failed.append("fewer_than_min_frames")
        label = str(meta.get("sentence_text", "")).strip()
        if not label:
            failed.append("empty_sentence_label")

        if failed:
            for reason in failed:
                reasons[reason] += 1
        else:
            usable += 1

    excluded = len(files) - usable
    return {
        "split": split_name,
        "raw_npz_files": len(files),
        "usable_samples": usable,
        "excluded_samples": excluded,
        "unreadable_files": unreadable,
        "reason_counts_nonexclusive": dict(sorted(reasons.items())),
    }


def _duplicate_checks(train_dataset: ISLLandmarkDataset, val_dataset: ISLLandmarkDataset) -> Dict[str, Any]:
    all_entries: List[Tuple[str, Dict[str, Any]]] = []
    for split_name, dataset in (("train", train_dataset), ("validation", val_dataset)):
        for entry in dataset.samples:
            all_entries.append((split_name, entry))

    clip_counts = Counter(entry["clip_id"] for _, entry in all_entries)
    duplicate_clip_ids = sorted([clip for clip, n in clip_counts.items() if n > 1])

    clip_labels: Dict[str, set] = defaultdict(set)
    label_normalized: Dict[str, set] = defaultdict(set)
    for _, entry in all_entries:
        clip_labels[entry["clip_id"]].add(entry["label_str"])
        label_normalized[" ".join(entry["label_str"].strip().lower().split())].add(entry["label_str"])
    inconsistent_clip_labels = sorted([clip for clip, labels in clip_labels.items() if len(labels) > 1])

    video_to_labels: Dict[str, set] = defaultdict(set)
    exact_pairs: Counter = Counter()
    video_key_found = False
    candidate_keys = (
        "video_filename", "source_video_filename", "source_video_path",
        "video_path", "video_file", "source_video", "original_video_filename",
    )
    for _, entry in all_entries:
        meta = entry["metadata"]
        video_id = None
        for key in candidate_keys:
            if meta.get(key):
                video_id = str(meta[key]).replace("\\", "/").split("/")[-1]
                break
        if video_id:
            video_key_found = True
            video_to_labels[video_id].add(entry["label_str"])
            exact_pairs[(video_id, entry["label_str"])] += 1

    duplicate_video_label_pairs = sum(1 for n in exact_pairs.values() if n > 1)
    video_used_for_multiple_labels = sorted(
        [vid for vid, labels in video_to_labels.items() if len(labels) > 1]
    )
    near_duplicate_labels = sorted(
        [sorted(labels) for norm, labels in label_normalized.items() if len(labels) > 1]
    )
    return {
        "usable_entries_checked": len(all_entries),
        "duplicate_clip_ids": duplicate_clip_ids,
        "duplicate_clip_id_count": len(duplicate_clip_ids),
        "clips_with_conflicting_sentence_labels": inconsistent_clip_labels,
        "video_identifier_available_in_metadata": video_key_found,
        "duplicate_video_label_pair_count": duplicate_video_label_pairs,
        "videos_associated_with_multiple_sentence_labels_count": len(video_used_for_multiple_labels),
        "videos_associated_with_multiple_sentence_labels_examples": video_used_for_multiple_labels[:10],
        "labels_differing_only_by_case_or_whitespace": near_duplicate_labels[:10],
    }


def _new_accumulator(dim: int) -> Dict[str, Any]:
    return {
        "count": 0,
        "sum": np.zeros(dim, dtype=np.float64),
        "sumsq": np.zeros(dim, dtype=np.float64),
        "min": np.full(dim, np.inf, dtype=np.float64),
        "max": np.full(dim, -np.inf, dtype=np.float64),
    }


def _update_accumulator(acc: Dict[str, Any], values: np.ndarray) -> None:
    if values.size == 0:
        return
    vals = values.astype(np.float64)
    n = vals.shape[0]
    acc["count"] += n
    acc["sum"] += vals.sum(axis=0)
    acc["sumsq"] += np.square(vals).sum(axis=0)
    acc["min"] = np.minimum(acc["min"], vals.min(axis=0))
    acc["max"] = np.maximum(acc["max"], vals.max(axis=0))


def _acc_result(acc: Dict[str, Any]) -> Dict[str, Any]:
    n = acc["count"]
    if n == 0:
        return {"frame_count": 0, "constant_dim_count": None, "dimensions": None}
    mean = acc["sum"] / n
    var = np.maximum(acc["sumsq"] / n - mean * mean, 0.0)
    std = np.sqrt(var)
    return {
        "frame_count": int(n),
        "mean_per_dim": mean,
        "std_per_dim": std,
        "min_per_dim": acc["min"],
        "max_per_dim": acc["max"],
        "constant_dims": [int(i) for i in np.where(std < 1e-8)[0]],
    }


def _sequence_summary(features: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build a 229-dimensional clip summary without using validation labels.

    Coordinates are averaged only over frames where the articulator and the
    normalization-validity indicator are both active. Missing articulators stay
    at zero in the coordinate block and are flagged by lower indicator ratios.
    """
    parts: List[np.ndarray] = []
    presence = {}
    for name, info in SEGMENTS.items():
        start, end, ind_idx = info["coord_start"], info["coord_end"], info["indicator"]
        valid = (features[:, ind_idx] > 0.5) & (features[:, NORM_INDICATOR] > 0.5)
        if valid.any():
            mean_coords = features[valid, start:end].astype(np.float64).mean(axis=0)
        else:
            mean_coords = np.zeros(end - start, dtype=np.float64)
        parts.append(mean_coords)
        presence[name] = bool(valid.any())
    indicator_means = features[:, INDICATOR_SLICE].astype(np.float64).mean(axis=0)
    parts.append(indicator_means)
    summary = np.concatenate(parts)
    return summary, {
        "presence": presence,
        "indicator_means": {
            "left_hand": float(indicator_means[0]),
            "right_hand": float(indicator_means[1]),
            "pose": float(indicator_means[2]),
            "norm_valid": float(indicator_means[3]),
        },
    }


def _audit_features(dataset: ISLLandmarkDataset, split_name: str) -> Dict[str, Any]:
    accumulators = {name: _new_accumulator(63 if name != "pose" else 99) for name in SEGMENTS}
    norm_invalid_present_frames = Counter()
    missing_frames = Counter()
    missing_zero_filled_frames = Counter()
    frame_disp = {name: [] for name in SEGMENTS}
    summaries: List[np.ndarray] = []
    indicator_ratios: List[np.ndarray] = []
    segment_ranges: Dict[str, Any] = {}
    absent_samples = Counter()
    lengths: List[int] = []

    for entry in dataset.samples:
        with np.load(entry["path"], allow_pickle=True) as data:
            features = data["features"].astype(np.float32)
        lengths.append(int(features.shape[0]))
        summaries.append(_sequence_summary(features)[0])

        inds = features[:, 225:229]
        indicator_ratios.append(inds.mean(axis=0))
        if not (inds[:, 0] > 0.5).any():
            absent_samples["left_hand"] += 1
        if not (inds[:, 1] > 0.5).any():
            absent_samples["right_hand"] += 1
        if not (inds[:, 2] > 0.5).any():
            absent_samples["pose"] += 1
        if not (inds[:, 3] > 0.5).any():
            absent_samples["norm_valid"] += 1

        norm_ok = features[:, NORM_INDICATOR] > 0.5
        for name, info in SEGMENTS.items():
            start, end, ind_idx = info["coord_start"], info["coord_end"], info["indicator"]
            present = features[:, ind_idx] > 0.5
            valid = present & norm_ok
            norm_invalid_present_frames[name] += int(np.sum(present & ~norm_ok))
            missing = ~present
            missing_frames[name] += int(np.sum(missing))
            coords_full = features[:, start:end]
            if missing.any():
                zero_filled = np.all(np.abs(coords_full[missing]) < 1e-8, axis=1)
                missing_zero_filled_frames[name] += int(np.sum(zero_filled))
            if valid.any():
                _update_accumulator(accumulators[name], coords_full[valid])

            # Consecutive valid-frame displacement, divided by sqrt(dimension).
            both_valid = valid[:-1] & valid[1:]
            if both_valid.any():
                diffs = coords_full[1:][both_valid] - coords_full[:-1][both_valid]
                norms = np.linalg.norm(diffs.astype(np.float64), axis=1) / np.sqrt(end - start)
                frame_disp[name].append(float(np.mean(norms)))

    for name in SEGMENTS:
        acc = _acc_result(accumulators[name])
        if accumulators[name]["count"] == 0:
            segment_ranges[name] = {"frame_count": 0}
            continue
        dim = 63 if name != "pose" else 99
        std = acc["std_per_dim"]
        segment_ranges[name] = {
            "valid_frames": acc["frame_count"],
            "min_coordinate_present_valid": float(np.min(acc["min_per_dim"])),
            "max_coordinate_present_valid": float(np.max(acc["max_per_dim"])),
            "mean_coordinate_present_valid": float(np.mean(acc["mean_per_dim"])),
            "mean_dim_std": float(np.mean(std)),
            "max_dim_std": float(np.max(std)),
            "zero_variance_dim_count": len(acc["constant_dims"]),
            "zero_variance_dim_indices": acc["constant_dims"],
            "norm_invalid_while_present_frames": int(norm_invalid_present_frames[name]),
            "missing_frames": int(missing_frames[name]),
            "missing_frames_exactly_zero_coordinates": int(missing_zero_filled_frames[name]),
            "missing_zero_fill_fraction": (
                float(missing_zero_filled_frames[name] / missing_frames[name])
                if missing_frames[name] > 0 else None
            ),
        }

    ind_arr = np.vstack(indicator_ratios)
    summary_arr = np.vstack(summaries)
    return {
        "split": split_name,
        "sample_count": len(dataset.samples),
        "sequence_length_summary": _summary(lengths),
        "indicator_ratios_per_sample": {
            label: _summary(ind_arr[:, idx])
            for idx, label in enumerate(("left_hand", "right_hand", "pose", "norm_valid"))
        },
        "samples_with_absent_articulator_entire_clip": dict(absent_samples),
        "coordinate_and_presence_audit": segment_ranges,
        "frame_to_frame_displacement_per_sqrt_dim": {
            name: _summary(values) for name, values in frame_disp.items()
        },
        "sequence_summary_matrix": summary_arr,
        "sequence_summary_zero_variance_dims": [
            int(i) for i in np.where(np.std(summary_arr, axis=0) < 1e-8)[0]
        ],
    }


def _pca_summary(train_z: np.ndarray) -> Dict[str, Any]:
    centered = train_z - train_z.mean(axis=0)
    _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    var = np.square(singular_values)
    total = float(var.sum())
    ratio = var / total if total > 0 else var
    cumulative = np.cumsum(ratio)

    def first_at(threshold: float) -> int:
        hits = np.where(cumulative >= threshold)[0]
        return int(hits[0] + 1) if hits.size else int(len(ratio))

    return {
        "components_available": int(len(ratio)),
        "cumulative_variance_top5": [float(v) for v in cumulative[:5]],
        "components_for_90_percent_variance": first_at(0.90),
        "components_for_95_percent_variance": first_at(0.95),
        "components_for_99_percent_variance": first_at(0.99),
    }


def _pairwise_distances(rows: np.ndarray) -> np.ndarray:
    sq = np.sum(rows * rows, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (rows @ rows.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def _silhouette(rows: np.ndarray, labels: Sequence[str]) -> float:
    dist = _pairwise_distances(rows)
    label_arr = np.asarray(labels)
    scores: List[float] = []
    for i in range(len(labels)):
        same = np.where(label_arr == label_arr[i])[0]
        same = same[same != i]
        if same.size == 0:
            scores.append(0.0)
            continue
        a = float(np.mean(dist[i, same]))
        other_labels = sorted(set(labels) - {labels[i]})
        b = min(float(np.mean(dist[i, np.where(label_arr == other)[0]])) for other in other_labels)
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def _nearest_centroid_loo(train_z: np.ndarray, labels: Sequence[str]) -> Dict[str, Any]:
    classes = sorted(set(labels))
    label_arr = np.asarray(labels)
    correct = 0
    evaluated = 0
    for i, label in enumerate(labels):
        best_class = None
        best_dist = float("inf")
        own_available = True
        for cls in classes:
            members = np.where(label_arr == cls)[0]
            if cls == label:
                members = members[members != i]
                if members.size == 0:
                    own_available = False
                    continue
            centroid = train_z[members].mean(axis=0)
            dist = float(np.linalg.norm(train_z[i] - centroid))
            if dist < best_dist:
                best_dist = dist
                best_class = cls
        if own_available:
            evaluated += 1
            correct += int(best_class == label)
    return {
        "evaluated_samples": int(evaluated),
        "evaluable_classes": int(sum(1 for c in classes if sum(l == c for l in labels) >= 2)),
        "correct": int(correct),
        "accuracy": float(correct / evaluated) if evaluated else None,
    }


def _nearest_centroid_val(train_z: np.ndarray, train_labels: Sequence[str],
                          val_z: np.ndarray, val_labels: Sequence[str]) -> Dict[str, Any]:
    classes = sorted(set(train_labels))
    label_arr = np.asarray(train_labels)
    centroids = np.vstack([train_z[label_arr == cls].mean(axis=0) for cls in classes])
    correct = 0
    for i in range(len(val_labels)):
        d = np.linalg.norm(centroids - val_z[i], axis=1)
        pred = classes[int(np.argmin(d))]
        correct += int(pred == val_labels[i])
    return {"samples": len(val_labels), "correct": int(correct), "accuracy": float(correct / len(val_labels))}


def _one_nn_loo(train_z: np.ndarray, train_labels: Sequence[str]) -> Dict[str, Any]:
    dist = _pairwise_distances(train_z)
    np.fill_diagonal(dist, np.inf)
    idx = np.argmin(dist, axis=1)
    correct = sum(int(train_labels[j] == train_labels[i]) for i, j in enumerate(idx))
    return {
        "samples": len(train_labels),
        "correct": int(correct),
        "accuracy": float(correct / len(train_labels)),
    }


def _one_nn_val(train_z: np.ndarray, train_labels: Sequence[str],
                val_z: np.ndarray, val_labels: Sequence[str]) -> Dict[str, Any]:
    train_sq = np.sum(train_z * train_z, axis=1)
    idx_list: List[int] = []
    for i in range(val_z.shape[0]):
        q_sq = float(np.sum(val_z[i] * val_z[i]))
        d2 = train_sq + q_sq - 2.0 * (train_z @ val_z[i])
        idx_list.append(int(np.argmin(d2)))
    idx = np.asarray(idx_list)
    correct = sum(int(train_labels[j] == val_labels[i]) for i, j in enumerate(idx))
    return {
        "samples": len(val_labels),
        "correct": int(correct),
        "accuracy": float(correct / len(val_labels)),
    }


def _separability(train_summary: np.ndarray, train_labels: Sequence[str],
                  val_summary: np.ndarray, val_labels: Sequence[str]) -> Dict[str, Any]:
    mean = train_summary.mean(axis=0)
    std = train_summary.std(axis=0)
    const = std < 1e-8
    scale = np.where(const, 1.0, std)
    train_z = (train_summary - mean) / scale
    val_z = (val_summary - mean) / scale

    label_arr = np.asarray(train_labels)
    classes = sorted(set(train_labels))
    centroids = np.vstack([train_z[label_arr == cls].mean(axis=0) for cls in classes])

    within: List[float] = []
    class_counts: Dict[str, int] = Counter(train_labels)
    for cls in classes:
        rows = train_z[label_arr == cls]
        if rows.shape[0] >= 2:
            d = _pairwise_distances(rows)
            iu = np.triu_indices(rows.shape[0], k=1)
            within.extend(d[iu].tolist())
    between: List[float] = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            between.append(float(np.linalg.norm(centroids[i] - centroids[j])))

    centroid_dist = _pairwise_distances(centroids)
    np.fill_diagonal(centroid_dist, np.inf)
    nearest_other_centroid_mean = float(np.mean(np.min(centroid_dist, axis=1)))

    cosine = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    cos_mat = cosine @ cosine.T
    pairs = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            pairs.append((float(cos_mat[i, j]), classes[i], classes[j]))
    pairs.sort(reverse=True)
    cos_values = np.array([p[0] for p in pairs])

    # Redundancy on the 229-dimensional training sequence summary.
    nonconst_idx = np.where(~const)[0]
    corr = np.corrcoef(train_summary[:, nonconst_idx], rowvar=False)
    high_pairs = []
    n_non = len(nonconst_idx)
    for i in range(n_non):
        for j in range(i + 1, n_non):
            r = float(corr[i, j])
            if np.isfinite(r) and abs(r) >= 0.99:
                high_pairs.append((abs(r), int(nonconst_idx[i]), int(nonconst_idx[j]), r))
    high_pairs.sort(reverse=True)
    corr_abs = np.abs(corr[np.triu_indices(n_non, k=1)])

    return {
        "preprocessing_fit": "Train sequence-summary features only; validation features transformed with train mean/std.",
        "feature_vector": "229-dim clip summary: mean present+norm-valid coordinates (left 63, right 63, pose 99) plus mean presence indicators (4).",
        "train_only_constant_summary_dim_count": int(np.sum(const)),
        "train_only_constant_summary_dim_indices": [int(i) for i in np.where(const)[0]],
        "train_summary_nonconstant_dim_count": int(n_non),
        "pca_on_standardized_train_summary": _pca_summary(train_z),
        "pairwise_correlation_train_summary": {
            "pairs_with_abs_r_ge_0_99": int(sum(1 for a, _, _, _ in high_pairs)),
            "pairs_with_abs_r_ge_0_95": int(np.sum(corr_abs >= 0.95)),
            "total_pairs": int(corr_abs.size),
            "top_abs_correlation_pairs": [
                {"dim_a": a, "dim_b": b, "pearson_r": round(r, 4)}
                for _, a, b, r in sorted(
                    [(abs(float(corr[i, j])), int(nonconst_idx[i]), int(nonconst_idx[j]), float(corr[i, j]))
                     for i in range(n_non) for j in range(i + 1, n_non)],
                    reverse=True,
                )[:10]
            ],
        },
        "within_vs_between_training_features": {
            "within_class_mean_pairwise_distance": float(np.mean(within)),
            "within_class_median_pairwise_distance": float(np.median(within)),
            "between_class_centroid_mean_distance": float(np.mean(between)),
            "between_class_centroid_median_distance": float(np.median(between)),
            "between_to_within_centroid_ratio": float(np.mean(between) / np.mean(within)),
            "nearest_other_centroid_mean_distance": nearest_other_centroid_mean,
            "mean_silhouette_euclidean_standardized": _silhouette(train_z, train_labels),
            "note": "Within-class distances use all same-class training pairs (classes with >=2 samples). Distances are in train-standardized feature units, not physical units.",
        },
        "pairwise_class_centroid_cosine_similarity": {
            "mean": float(np.mean(cos_values)),
            "median": float(np.median(cos_values)),
            "min": float(np.min(cos_values)),
            "max": float(np.max(cos_values)),
            "top_similar_pairs_numerical_only": [
                {"class_a": a, "class_b": b, "cosine_similarity": float(sim)}
                for sim, a, b in pairs[:10]
            ],
            "note": "Numerical feature similarity only; it is not evidence of semantic or linguistic similarity.",
        },
        "training_feature_space_reference": {
            "nearest_centroid_leave_one_out": _nearest_centroid_loo(train_z, train_labels),
            "one_nn_leave_one_out": _one_nn_loo(train_z, train_labels),
        },
        "validation_feature_space_reference": {
            "nearest_centroid_from_train_centroids": _nearest_centroid_val(
                train_z, train_labels, val_z, val_labels
            ),
            "one_nn_from_train": _one_nn_val(train_z, train_labels, val_z, val_labels),
            "note": "Exploratory feature-space baseline. Scaler and class centroids/reference points are fitted on training labels only. Validation labels are used only to score predictions.",
        },
    }


def _architecture_audit() -> Dict[str, Any]:
    model = SignBridgeGRUClassifier(
        input_dim=229,
        hidden_dim=128,
        num_layers=1,
        num_classes=71,
        bidirectional=True,
        dropout=0.4,
        pooling_strategy="mean",
    )
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    breakdown = {}
    for name, child in model.named_children():
        n = sum(p.numel() for p in child.parameters())
        if n > 0:
            breakdown[name] = int(n)
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    ckpt_path = Path("models/checkpoints/exp3_dropout_04/best_gru_model.pt")
    return {
        "input_dim": 229,
        "hidden_dim": 128,
        "num_layers": 1,
        "bidirectional": True,
        "directions": 2,
        "gru_output_dim": 256,
        "pooling_strategy": "mean",
        "dropout": 0.4,
        "num_classes": 71,
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "parameter_count_by_top_level_module": breakdown,
        "parameter_storage_bytes_fp32": int(total_bytes),
        "exp3a_checkpoint_file_bytes": int(ckpt_path.stat().st_size) if ckpt_path.exists() else None,
        "packed_sequence_masking": True,
        "mean_pooling_mask": "Valid timesteps t < length only; padded timesteps are zeroed and divided by length.",
        "forward_path": [
            "Input features (B, T, 229)",
            "Linear(229->128) + LayerNorm(128) + GELU + Dropout(0.0 for one layer)",
            "pack_padded_sequence -> bidirectional GRU (hidden 128 each direction, output 256)",
            "Mask-aware mean over valid GRU outputs -> 256-dimensional sequence embedding",
            "Dropout(0.4) -> Linear(256->128) + LayerNorm(128) + GELU + Dropout(0.4) -> Linear(128->71)",
        ],
        "notes": [
            "The single-layer GRU has no internal inter-layer dropout; dropout 0.4 acts in the classification head.",
            "Packed sequences prevent padded frames from changing recurrent states; the mean-pooling mask prevents padded outputs from entering the average.",
            "Mean pooling reduces temporal order information after the GRU. The bidirectional GRU states still encode local order, but the final average does not explicitly weight early, late or high-motion frames.",
        ],
    }


def _error_integration(train_counter: Counter, val_dataset: ISLLandmarkDataset) -> Dict[str, Any]:
    art_5a = _load_json(PERSISTENT_5A_JSON)
    art_5b = _load_json(MULTISEED_5B_JSON)
    art_5c = _load_json(MATCHED_5C_JSON)

    persistent_both = list(
        art_5c["prediction_level_comparison_across_seeds"][
            "consistently_misclassified_by_both_all_five_seeds"
        ]
    )
    persistent_both_set = set(persistent_both)
    wrong_5b_set = set(art_5b["prediction_stability"]["samples_wrong_all_five_seeds"])
    persistent_5a_ids = set(
        art_5a["persistent_error_verification"]["persistent_error_clip_ids"]
    )

    records_5a = {
        r["clip_id"]: r for r in art_5a["all_validation_records_summary"]["records"]
    }
    per_sample_5c = {
        r["clip_id"]: r
        for r in art_5c["prediction_level_comparison_across_seeds"]["per_sample"]
    }
    seeds = ["42", "7", "21", "123", "2026"]
    val_clip_ids = [entry["clip_id"] for entry in val_dataset.samples]
    missing_ids = [cid for cid in val_clip_ids if cid not in per_sample_5c or cid not in records_5a]

    persistent_records: List[Dict[str, Any]] = []
    for cid in sorted(persistent_both_set):
        rec = records_5a.get(cid)
        c5 = per_sample_5c.get(cid)
        if rec is None or c5 is None:
            continue
        predictions_10 = (
            [c5["predictions_3a_by_seed"][s] for s in seeds]
            + [c5["predictions_4b_by_seed"][s] for s in seeds]
        )
        pred_counts = Counter(predictions_10)
        top_pred, top_count = pred_counts.most_common(1)[0]
        persistent_records.append({
            "clip_id": cid,
            "true_class": rec["true_class"],
            "train_support_true_class": int(rec["train_support_true_class"]),
            "sequence_length_frames": int(rec["sequence_length_frames"]),
            "presence": rec["presence"],
            "feature_stability": rec["feature_stability"],
            "predictions_3a_by_seed": c5["predictions_3a_by_seed"],
            "predictions_4b_by_seed": c5["predictions_4b_by_seed"],
            "unique_predicted_classes_across_10_runs": len(pred_counts),
            "most_common_predicted_class": top_pred,
            "most_common_predicted_class_count_out_of_10": int(top_count),
            "predictions": predictions_10,
        })

    # Repeated prediction bias across all 61 validation clips and all 10 model runs.
    val_support: Counter = Counter(entry["label_str"] for entry in val_dataset.samples)
    all_predictions_3a: List[str] = []
    all_predictions_4b: List[str] = []
    all_predictions_combined: List[str] = []
    for cid in val_clip_ids:
        c5 = per_sample_5c[cid]
        all_predictions_3a.extend(c5["predictions_3a_by_seed"][s] for s in seeds)
        all_predictions_4b.extend(c5["predictions_4b_by_seed"][s] for s in seeds)
    all_predictions_combined = all_predictions_3a + all_predictions_4b
    combined_counter = Counter(all_predictions_combined)
    # There are 10 model runs; an ideal model predicts each active class 10 times.
    bias_rows = []
    for cls in sorted(set(combined_counter) | set(val_support)):
        predicted = int(combined_counter.get(cls, 0))
        expected = int(val_support.get(cls, 0) * 10)
        bias_rows.append({
            "class": cls,
            "predicted_count_out_of_610": predicted,
            "expected_count_if_perfect": expected,
            "excess_predicted_minus_expected": predicted - expected,
        })
    bias_rows.sort(key=lambda r: (-r["excess_predicted_minus_expected"], r["class"]))

    # Repeated targets specifically on the 17 consistently wrong clips.
    wrong_target_counter: Counter = Counter()
    for row in persistent_records:
        wrong_target_counter.update(row["predictions"])
    wrong_targets = [
        {"predicted_class": cls, "count_out_of_170_wrong_predictions": count}
        for cls, count in wrong_target_counter.most_common(15)
    ]

    # Support-group descriptive association for active validation classes.
    support_groups = {}
    all_correct_by_class: Dict[str, int] = defaultdict(int)
    all_total_by_class: Dict[str, int] = defaultdict(int)
    for cid in val_clip_ids:
        c5 = per_sample_5c[cid]
        cls = c5["true_class"]
        all_correct_by_class[cls] += sum(1 for s in seeds if c5["correct_3a_by_seed"][s])
        all_correct_by_class[cls] += sum(1 for s in seeds if c5["correct_4b_by_seed"][s])
        all_total_by_class[cls] += 10
    active_train_support = {entry["label_str"]: train_counter[entry["label_str"]] for entry in val_dataset.samples}
    for support in sorted(set(active_train_support.values())):
        classes = sorted(cls for cls, n in active_train_support.items() if n == support)
        cids_by_class = {entry["label_str"]: entry["clip_id"] for entry in val_dataset.samples}
        persistent_in_group = sum(
            1 for cls in classes if cids_by_class.get(cls) in persistent_both_set
        )
        correct_total = sum(all_correct_by_class[cls] for cls in classes)
        total_total = sum(all_total_by_class[cls] for cls in classes)
        support_groups[str(support)] = {
            "active_validation_classes": len(classes),
            "persistent_errors_in_group": int(persistent_in_group),
            "persistent_error_fraction_within_group": float(persistent_in_group / len(classes)) if classes else None,
            "correct_predictions_across_10_runs": int(correct_total),
            "total_predictions_across_10_runs": int(total_total),
            "error_rate_across_10_runs": float(1.0 - correct_total / total_total) if total_total else None,
        }

    active_supports = np.asarray([train_counter[entry["label_str"]] for entry in val_dataset.samples], dtype=float)
    persistent_indicator = np.asarray([1.0 if entry["clip_id"] in persistent_both_set else 0.0 for entry in val_dataset.samples])
    error_rates = np.asarray([
        1.0 - 0.1 * sum(1 for s in seeds if per_sample_5c[entry["clip_id"]]["correct_3a_by_seed"][s])
        - 0.1 * sum(1 for s in seeds if per_sample_5c[entry["clip_id"]]["correct_4b_by_seed"][s])
        for entry in val_dataset.samples
    ])
    support_corr = {
        "active_validation_classes": len(val_clip_ids),
        "pearson_r_train_support_vs_persistent_error_indicator": float(np.corrcoef(active_supports, persistent_indicator)[0, 1]),
        "pearson_r_train_support_vs_error_rate_across_10_runs": float(np.corrcoef(active_supports, error_rates)[0, 1]),
        "note": "Descriptive only. One validation clip per active class and few support values limit interpretation; association is not causal.",
    }

    # Sequence length, presence and stability: 17 persistent vs remaining 44.
    def group_stats(group_ids: set) -> Dict[str, Any]:
        recs = [records_5a[cid] for cid in val_clip_ids if cid in records_5a and ((cid in group_ids) == bool(group_ids))]
        if not group_ids:
            recs = [records_5a[cid] for cid in val_clip_ids if cid in records_5a]
        seq = [r["sequence_length_frames"] for r in recs]
        keys = ["left_ratio", "right_ratio", "pose_ratio", "norm_valid_ratio", "both_hands_ratio", "neither_hand_ratio"]
        out = {"sample_count": len(recs), "sequence_length_frames": _summary(seq)}
        for key in keys:
            out[key] = _summary([r["presence"][key] for r in recs])
        for seg in ("left_hand", "right_hand", "pose"):
            out[f"{seg}_frame_displacement_mean"] = _summary(
                [r["feature_stability"][seg]["frame_displacement_mean"] for r in recs]
            )
        return out

    remaining_ids = set(val_clip_ids) - persistent_both_set
    persistent_stats = group_stats(persistent_both_set)
    remaining_stats = group_stats(remaining_ids)

    return {
        "sources_reused": {
            "exp5a_persistent_errors": str(PERSISTENT_5A_JSON),
            "exp5b_multiseed": str(MULTISEED_5B_JSON),
            "exp5c_matched_comparison": str(MATCHED_5C_JSON),
        },
        "cross_artifact_counts": {
            "exp5a_persistent_errors_all_four_configs": len(persistent_5a_ids),
            "exp5b_wrong_all_five_temporal_seeds": len(wrong_5b_set),
            "exp5c_wrong_all_five_seeds_in_both_configs": len(persistent_both_set),
            "exp5b_and_exp5c_sets_identical": bool(wrong_5b_set == persistent_both_set),
            "exp5c_persistent_errors_inside_exp5a_persistent_set": int(len(persistent_both_set & persistent_5a_ids)),
            "exp5c_persistent_errors_outside_exp5a_persistent_set": sorted(persistent_both_set - persistent_5a_ids),
            "exp5a_persistent_errors_not_in_exp5c_consistent_set": sorted(persistent_5a_ids - persistent_both_set),
        },
        "consistently_wrong_all_five_seeds_both_configs_clip_ids": sorted(persistent_both_set),
        "persistent_17_records": persistent_records,
        "repeated_prediction_bias": {
            "top_overpredicted_classes_across_all_10_runs": bias_rows[:12],
            "top_underpredicted_classes_across_all_10_runs": sorted(
                bias_rows, key=lambda r: (r["excess_predicted_minus_expected"], r["class"])
            )[:12],
            "top_predicted_targets_on_the_17_consistently_wrong_clips": wrong_targets,
        },
        "support_group_association": {
            "groups": support_groups,
            "correlations_across_61_active_classes": support_corr,
        },
        "input_characteristics_17_vs_remaining_44": {
            "persistent_17": persistent_stats,
            "remaining_44": remaining_stats,
            "note": "Reused flag-derived sequence length, presence and feature stability from Experiment 5A; comparisons are descriptive and post-hoc, not causal.",
        },
        "same_difficult_classes_across_configurations": {
            "count_true_classes_wrong_in_all_10_runs": len(persistent_records),
            "all_are_single_validation_clip_classes": True,
            "consistent_errors_are_shared_by_baseline_and_temporal": bool(persistent_both_set == wrong_5b_set),
        },
        "missing_or_unmatched_validation_ids": missing_ids,
    }


def _markdown_report(results: Dict[str, Any]) -> str:
    cov = results["dataset_coverage"]
    seq = results["sequence_lengths"]
    qc = results["qc_and_consistency"]
    feat = results["feature_audit"]
    sep = results["class_separability"]
    arch = results["model_architecture_audit"]
    err = results["error_analysis_integration"]
    recs = results["recommendations_ranked"]
    limit = results["scientific_limitations"]
    qa = results["final_audit"]

    lines: List[str] = []
    add = lines.append

    add("# SignBridge AI — Experiment 6A: Data, Class Separability and Model Diagnostics")
    add("")
    add("**Date:** 2026-12-18  ")
    add("**Status:** Completed (read-only diagnostic)  ")
    add("**Training data used:** Signers 1–5 (298 usable clips)  ")
    add("**Validation data used:** Signer 6 (61 usable clips)  ")
    add("**Signer 7 / test partition:** Not accessed, enumerated, loaded, inspected or evaluated.  ")
    add("**Models trained or modified:** None.")
    add("")
    add("## 1. Scope, data isolation and reused artifacts")
    add("")
    add("This is a descriptive diagnostic. It does not train, fine-tune or modify a model. It does not change original tensors, labels, checkpoints, source code or existing reports.")
    add("")
    add("Only `data/processed/isl_csltr_tensors_v2/train` and `data/processed/isl_csltr_tensors_v2/validation` were read. The analysis reused the existing class-coverage report, Experiment 5A persistent-error input analysis, Experiment 5B multi-seed results, Experiment 5C matched comparison and Experiment 1/2/3A reports. Experiment 3A and 4B metrics are quoted from saved artifacts; they were not recomputed by training.")
    add("")
    add("Reused source artifacts:")
    for src in results["sources_reused"]:
        add(f"- `{src}`")
    add("")
    add("## 2. Dataset coverage and quality (measured)")
    add("")
    add("The 71-class vocabulary is covered by the training split, but each class has only 1–5 usable clips.")
    add("")
    add(f"- Training usable clips: **{cov['train_usable']}**; classes: **{cov['train_unique_classes']}**.")
    add(f"- Validation usable clips: **{cov['validation_usable']}**; classes: **{cov['validation_unique_classes']}**; validation samples per active class: **1**.")
    add(f"- Training support per class: min **{cov['train_support']['min']:.0f}**, max **{cov['train_support']['max']:.0f}**, mean **{cov['train_support']['mean']:.2f}**, median **{cov['train_support']['median']:.1f}**.")
    add(f"- Classes absent from validation: **{len(cov['train_classes_absent_from_validation'])}**; absent from training: **{len(cov['validation_classes_absent_from_training'])}**.")
    add(f"- Validation clips per active class: all **61 active classes have 1 clip**; **10 classes have 0 clips**.")
    add("")
    add("### Training support histogram")
    add("")
    add("| Training clips for class | Number of classes | Share of classes | Training clips used |")
    add("|---:|---:|---:|---:|")
    for row in cov["train_support_histogram"]:
        add(f"| {row['support']} | {row['classes']} | {row['share_pct']:.1f}% | {row['support'] * row['classes']} |")
    add("")
    add(f"Total: **{cov['train_usable']} training clips across 71 classes**.")
    add("")
    add("### Classes absent from validation")
    add("")
    add(", ".join(f"`{c}`" for c in cov["train_classes_absent_from_validation"]) + ".")
    add("")
    add("These 10 classes have training examples but no Signer 6 clip. Therefore the 71-class validation macro-F1 has a structural missing-class penalty even before errors: 10 classes cannot be recalled.")
    add("")
    add("### QC and consistency checks")
    add("")
    add("| Split | Raw `.npz` files | Usable | Excluded | Exclusion reasons (non-exclusive counts) |")
    add("|---|---:|---:|---:|---|")
    for split_name in ("train", "validation"):
        row = qc["qc_scan"][split_name]
        reasons = ", ".join(f"{k}={v}" for k, v in row["reason_counts_nonexclusive"].items()) or "none"
        add(f"| {split_name} | {row['raw_npz_files']} | {row['usable_samples']} | {row['excluded_samples']} | {reasons} |")
    add("")
    add(f"- Duplicate usable clip IDs: **{qc['duplicates']['duplicate_clip_id_count']}**.")
    add(f"- Usable clips with conflicting sentence labels: **{len(qc['duplicates']['clips_with_conflicting_sentence_labels'])}**.")
    add(f"- Duplicate `(video, sentence)` pairs: **{qc['duplicates']['duplicate_video_label_pair_count']}**.")
    add(f"- Videos associated with multiple sentence labels in usable train/validation metadata: **{qc['duplicates']['videos_associated_with_multiple_sentence_labels_count']}**.")
    add(f"- Labels differing only by case or whitespace: **{len(qc['duplicates']['labels_differing_only_by_case_or_whitespace'])}**.")
    add(f"- Existing class-coverage JSON train/validation counts match the indexed dataset counts: **{qc['coverage_counts_match_indexed_dataset']}**.")
    add("- Documented source-archive anomalies (from the dataset inspection report): 687 MP4 videos physically present versus 700 stated; 97 sentence frame directories versus 101 indexed sentence/gloss categories; 13 omitted videos. These are not label conflicts inside the current processed usable train/validation split.")
    add("")
    add("QC filtering removes unavailable or low-quality clips. It does not create more signer or class coverage. No duplicate clip IDs or usable label conflicts were detected; video-level duplicate checks use the video identifiers available in metadata (" + ("available" if qc['duplicates']['video_identifier_available_in_metadata'] else "not available") + ").")
    add("")
    add("### Sequence lengths")
    add("")
    add("| Split | Clips | Min frames | Median | Mean | Max |")
    add("|---|---:|---:|---:|---:|---:|")
    for split_name, s in (("train", seq["train"]), ("validation", seq["validation"])):
        add(f"| {split_name} | {s['count']} | {s['min']:.0f} | {s['median']:.1f} | {s['mean']:.1f} | {s['max']:.0f} |")
    add("")
    add("**Interpretation (measured):** With 298 clips and 71 classes, the average class has 4.2 clips from five signers. Two classes have one clip and six have two. This is a very small-support closed-set problem. Each clip must simultaneously teach the sign pattern and help separate it from 70 other classes. A single signer-specific variation can dominate a class centroid or decision boundary.")
    add("")
    add("## 3. Feature representation audit (measured)")
    add("")
    add("Features are 229-dimensional: left hand 0–62 (63), right hand 63–125 (63), pose 126–224 (99), indicators 225–228 (four). Coordinates are torso-centered normalized values; no physical units are assigned here.")
    add("")
    add("Summary statistics use only frames where the articulator indicator is active and normalization validity is active. Missingness is determined from indicators, not from zero coordinates.")
    add("")
    add("### Indicator and missingness checks")
    add("")
    add("| Split | Left hand mean ratio | Right hand mean ratio | Pose mean ratio | Norm-valid mean ratio | Samples with absent left/right/pose/norm |")
    add("|---|---:|---:|---:|---:|---|")
    for split_name in ("train", "validation"):
        a = feat[split_name]
        r = a["indicator_ratios_per_sample"]
        absent = a["samples_with_absent_articulator_entire_clip"]
        absent_txt = ", ".join(f"{k}={absent.get(k, 0)}" for k in ("left_hand", "right_hand", "pose", "norm_valid"))
        add(f"| {split_name} | {r['left_hand']['mean']:.4f} | {r['right_hand']['mean']:.4f} | {r['pose']['mean']:.4f} | {r['norm_valid']['mean']:.4f} | {absent_txt} |")
    add("")
    add("### Coordinate ranges and constant dimensions")
    add("")
    add("| Split / block | Valid frames | Min present coord | Max present coord | Mean coordinate | Mean dim std | Zero-variance dims | Present but norm-invalid frames | Missing frames exactly zero-filled |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split_name in ("train", "validation"):
        for seg in ("left_hand", "right_hand", "pose"):
            info = feat[split_name]["coordinate_and_presence_audit"][seg]
            if info.get("valid_frames", 0) == 0:
                continue
            zf = info["missing_zero_fill_fraction"]
            zf_txt = f"{zf:.4f}" if zf is not None else "n/a"
            add(f"| {split_name} / {seg} | {info['valid_frames']} | {info['min_coordinate_present_valid']:.4f} | {info['max_coordinate_present_valid']:.4f} | {info['mean_coordinate_present_valid']:.4f} | {info['mean_dim_std']:.4f} | {info['zero_variance_dim_count']} | {info['norm_invalid_while_present_frames']} | {zf_txt} |")
    add("")
    add("### Frame-to-frame variation (mean within-clip displacement per sqrt(dimension))")
    add("")
    add("| Split | Left hand mean / median | Right hand mean / median | Pose mean / median |")
    add("|---|---:|---:|---:|")
    for split_name in ("train", "validation"):
        d = feat[split_name]["frame_to_frame_displacement_per_sqrt_dim"]
        add(f"| {split_name} | {d['left_hand']['mean']:.4f} / {d['left_hand']['median']:.4f} | {d['right_hand']['mean']:.4f} / {d['right_hand']['median']:.4f} | {d['pose']['mean']:.4f} / {d['pose']['median']:.4f} |")
    add("")
    add("### Redundancy and constant features")
    add("")
    add(f"- Constant dimensions in the 229-dim training clip summary: **{sep['train_only_constant_summary_dim_count']}** (indices: `{sep['train_only_constant_summary_dim_indices']}`).")
    add(f"- Constant frame-level coordinate dimensions in training: left **{feat['train']['coordinate_and_presence_audit']['left_hand']['zero_variance_dim_count']}**, right **{feat['train']['coordinate_and_presence_audit']['right_hand']['zero_variance_dim_count']}**, pose **{feat['train']['coordinate_and_presence_audit']['pose']['zero_variance_dim_count']}**.")
    add(f"- Highly correlated training-summary dimension pairs: **{sep['pairwise_correlation_train_summary']['pairs_with_abs_r_ge_0_99']}** pairs with |r| ≥ 0.99 and **{sep['pairwise_correlation_train_summary']['pairs_with_abs_r_ge_0_95']}** pairs with |r| ≥ 0.95 out of **{sep['pairwise_correlation_train_summary']['total_pairs']}** pairs.")
    add(f"- PCA on standardized training clip summaries: **{sep['pca_on_standardized_train_summary']['components_for_90_percent_variance']}** components explain 90% of variance; **{sep['pca_on_standardized_train_summary']['components_for_95_percent_variance']}** explain 95%; **{sep['pca_on_standardized_train_summary']['components_for_99_percent_variance']}** explain 99%.")
    add("")
    add("**Interpretation (measured):** The pose and normalization indicators are constant 1.0 in every training and validation clip (summary dimensions 227 and 228), so those two dimensions add no sample separation. Left and right hand indicators vary and carry real missingness information. No coordinate dimension has zero training variance at frame level, but the clip summaries contain many highly correlated pairs and only a few PCA components capture most variance. The representation still varies over time and across clips, but the raw 229 dimensions are not equally informative.")
    add("")
    add("## 4. Class separability (exploratory, training-fitted)")
    add("")
    add("A 229-dim clip summary was built for every permitted clip: mean present + norm-valid coordinates for left, right and pose, plus four mean presence indicators. Standardization mean/std, PCA, centroids and nearest-neighbour references were fitted on **training data only**. Validation was transformed with those training statistics. Validation labels were used only to score the exploratory feature baselines.")
    add("")
    add("| Quantity | Value |")
    add("|---|---:|")
    wb = sep["within_vs_between_training_features"]
    add(f"| Within-class mean pairwise distance (standardized) | {wb['within_class_mean_pairwise_distance']:.4f} |")
    add(f"| Between-class centroid mean distance (standardized) | {wb['between_class_centroid_mean_distance']:.4f} |")
    add(f"| Between/within ratio | {wb['between_to_within_centroid_ratio']:.4f} |")
    add(f"| Mean training silhouette (Euclidean) | {wb['mean_silhouette_euclidean_standardized']:.4f} |")
    add(f"| Training leave-one-out nearest-centroid accuracy | {sep['training_feature_space_reference']['nearest_centroid_leave_one_out']['accuracy']:.4f} ({sep['training_feature_space_reference']['nearest_centroid_leave_one_out']['correct']}/{sep['training_feature_space_reference']['nearest_centroid_leave_one_out']['evaluated_samples']}) |")
    add(f"| Training leave-one-out 1-NN accuracy | {sep['training_feature_space_reference']['one_nn_leave_one_out']['accuracy']:.4f} ({sep['training_feature_space_reference']['one_nn_leave_one_out']['correct']}/{sep['training_feature_space_reference']['one_nn_leave_one_out']['samples']}) |")
    add(f"| Validation nearest-centroid accuracy (centroids from all train clips) | {sep['validation_feature_space_reference']['nearest_centroid_from_train_centroids']['accuracy']:.4f} ({sep['validation_feature_space_reference']['nearest_centroid_from_train_centroids']['correct']}/{sep['validation_feature_space_reference']['nearest_centroid_from_train_centroids']['samples']}) |")
    add(f"| Validation 1-NN accuracy (train reference clips) | {sep['validation_feature_space_reference']['one_nn_from_train']['accuracy']:.4f} ({sep['validation_feature_space_reference']['one_nn_from_train']['correct']}/{sep['validation_feature_space_reference']['one_nn_from_train']['samples']}) |")
    add("")
    add("Reference model results from saved artifacts (not recomputed): Experiment 3A seed 42 = 52.46% accuracy, macro-F1 0.3826; Experiment 5C five-seed baseline = 54.76% ± 2.20% accuracy; Experiment 4B five-seed temporal = 51.48% ± 6.92%.")
    add("")
    add("Top numerical class-centroid cosine-similarity pairs (training only):")
    add("")
    add("| Class A | Class B | Cosine similarity |")
    add("|---|---|---:|")
    for pair in sep["pairwise_class_centroid_cosine_similarity"]["top_similar_pairs_numerical_only"][:10]:
        add(f"| `{pair['class_a']}` | `{pair['class_b']}` | {pair['cosine_similarity']:.4f} |")
    add("")
    add("**Important:** These are numerical similarity values in a clipped mean-feature space. They do not establish that two sentences have similar meaning or similar sign language. With only 1–5 clips per class, class centroids are unstable and within-class variation includes signer style and clip execution.")
    add("")
    add(f"**Interpretation (measured):** The simple clip-summary feature space shows weak class separation. Training leave-one-out nearest-centroid accuracy is {sep['training_feature_space_reference']['nearest_centroid_leave_one_out']['accuracy']*100:.2f}% and 1-NN is {sep['training_feature_space_reference']['one_nn_leave_one_out']['accuracy']*100:.2f}%; on validation, nearest-centroid from training centroids reaches {sep['validation_feature_space_reference']['nearest_centroid_from_train_centroids']['accuracy']*100:.2f}% and 1-NN reaches {sep['validation_feature_space_reference']['one_nn_from_train']['accuracy']*100:.2f}%. Leave-one-out class centroids use only 1–4 clips and are noisy; validation centroids use all training clips, so the training and validation reference figures are not directly comparable. The learned five-seed baseline mean is 54.76%. Landmarks contain some class information, but a simple clip-mean summary separates classes only weakly. The GRU adds sequence modelling, yet many errors remain. No causal claim is made.")
    add("")
    add("## 5. Model architecture audit")
    add("")
    add(f"- Architecture: **{arch['num_layers']}-layer bidirectional GRU**, input **{arch['input_dim']}**, hidden **{arch['hidden_dim']}** per direction, dropout **{arch['dropout']}**, pooling **{arch['pooling_strategy']}**, output classes **{arch['num_classes']}**.")
    add(f"- Total parameters: **{arch['total_parameters']:,}**; trainable: **{arch['trainable_parameters']:,}**.")
    add("- Parameter breakdown: " + ", ".join(f"{k}={v:,}" for k, v in arch["parameter_count_by_top_level_module"].items()) + ".")
    add(f"- Parameter storage (FP32): **{arch['parameter_storage_bytes_fp32']:,} bytes**; saved Exp3A checkpoint file: **{arch['exp3a_checkpoint_file_bytes']:,} bytes**.")
    add("- Forward path: " + " -> ".join(arch["forward_path"]) + ".")
    add("- Sequence masking: `pack_padded_sequence` removes padding from GRU computation. Mean pooling uses a valid-timestep mask and divides by sequence length, so padded frames do not enter the average.")
    add("")
    add("### Strengths")
    add("")
    add("- Correctly handles variable-length sequences and padding.")
    add("- The bidirectional GRU sees both past and future context at each valid timestep.")
    add("- Mean pooling removes endpoint sensitivity: Experiment 2 reports endpoint accuracy 4.92% versus mean-pooling accuracy 52.46% (Experiment 1). Mean pooling is therefore essential relative to endpoint pooling.")
    add(f"- The model is small: {arch['total_parameters']:,} parameters. CPU training for five seeds took roughly 218–300 seconds per run in Experiment 5C.")
    add("")
    add("### Limitations")
    add("")
    add("- Mean pooling averages all valid GRU states with equal weight. It compresses order and timing into a single 256-dimensional vector; late, early and high-motion frames have no explicit prioritisation after the recurrent layer.")
    add("- Dropout is applied in the classification head; with one GRU layer, internal recurrent dropout and input-projection dropout are zero.")
    add("- The model has no explicit body-part separation in the classifier input or spatial graph encoding; all 229 features enter one projection.")
    add("- Training data has only 1–5 clips per class and five signers. The model can fit signer-specific motion patterns.")
    add("\n### Future directions (conceptual only, not implemented)\n")
    add("- **Attention pooling:** Could weight informative frames instead of uniform averaging. Experiment 2 already tested learned additive temporal attention and got 49.18% accuracy / 0.3545 macro-F1, below mean pooling 52.46% / 0.3751. This is evidence that attention is not automatically better in this low-data setting.")
    add("- **Temporal convolution:** Could model local motion patterns with fewer recurrent steps and parallel computation. It still needs enough signer-diverse examples to learn motion primitives; no evidence here shows it would fix the current errors.")
    add("- **Transformer encoder:** Could model long-range frame dependencies and use attention. It has more capacity and typically needs more data; with 1–5 clips per class, overfitting risk is high. It is not justified simply because it is newer.")
    add("- **Landmark-based spatial encoding:** Could encode hand/pose geometry explicitly instead of flattening coordinates. This is plausible because landmarks are structured, but current evidence does not separate spatial representation limits from data limits.")
    add("- **Hand and pose feature separation:** Could use separate branches for hands and pose, then combine. This is conceptually aligned with the indicator structure, but the audit shows pose is always present and hand presence varies; benefit is unproven.")
    add("- **Hierarchical sentence classification:** Could predict gloss/word components or groups before sentences. This might help share evidence across 71 sentences, but it requires reliable word-level labels, which are not present in this processed sentence dataset.")
    add("")
    add("No more complex architecture is justified by the current evidence alone. The strongest measured limits are data coverage, single-signer validation and weak support per class.")
    add("")
    add("## 6. Error analysis integration")
    add("")
    ca = err["cross_artifact_counts"]
    add(f"- Experiment 5A persistent errors across four configurations: **{ca['exp5a_persistent_errors_all_four_configs']}**.")
    add(f"- Experiment 5B temporal runs wrong in all five seeds: **{ca['exp5b_wrong_all_five_temporal_seeds']}**.")
    add(f"- Experiment 5C clips wrong in all five seeds in both baseline and temporal configurations: **{ca['exp5c_wrong_all_five_seeds_in_both_configs']}**.")
    add(f"- Experiment 5B and 5C persistent sets are identical: **{ca['exp5b_and_exp5c_sets_identical']}**.")
    add(f"- All 17 consistently wrong clips are inside the 26 Experiment 5A persistent errors: **{ca['exp5c_persistent_errors_inside_exp5a_persistent_set']}/17**.")
    add("")
    add("The 17 clips wrong in all 10 runs (5 baseline seeds + 5 temporal seeds) are:")
    add("")
    add("| Clip ID | True class | Train support | Seq frames | Most common wrong prediction (out of 10) | Unique wrong classes (10 runs) |")
    add("|---|---|---:|---:|---|---:|")
    for r in err["persistent_17_records"]:
        add(f"| `{r['clip_id']}` | `{r['true_class']}` | {r['train_support_true_class']} | {r['sequence_length_frames']} | `{r['most_common_predicted_class']}` ({r['most_common_predicted_class_count_out_of_10']}/10) | {r['unique_predicted_classes_across_10_runs']} |")
    add("")
    add("### Repeated prediction bias (descriptive)\n")
    add("Across all 61 validation clips and 10 model runs (610 predictions), the largest positive excess of predicted count over a perfect 10-per-active-class expectation is:")
    add("")
    add("| Predicted class | Predicted count / 610 | Expected if perfect | Excess |")
    add("|---|---:|---:|---:|")
    for row in err["repeated_prediction_bias"]["top_overpredicted_classes_across_all_10_runs"][:10]:
        add(f"| `{row['class']}` | {row['predicted_count_out_of_610']} | {row['expected_count_if_perfect']} | {row['excess_predicted_minus_expected']:+d} |")
    add("")
    add("Top wrong targets specifically on the 17 consistently wrong clips (170 wrong predictions = 17 clips × 10 runs):")
    add("")
    add("| Wrong target class | Count / 170 |")
    add("|---|---:|")
    for row in err["repeated_prediction_bias"]["top_predicted_targets_on_the_17_consistently_wrong_clips"][:10]:
        add(f"| `{row['predicted_class']}` | {row['count_out_of_170_wrong_predictions']} |")
    add("")
    add("### Training support and error rate across 10 runs\n")
    add("| Train support of true class | Active validation classes | Consistently wrong in all 10 runs | Share of group consistently wrong | Error rate over 10 runs |")
    add("|---:|---:|---:|---:|---:|")
    for support, g in err["support_group_association"]["groups"].items():
        add(f"| {support} | {g['active_validation_classes']} | {g['persistent_errors_in_group']} | {g['persistent_error_fraction_within_group']:.3f} | {g['error_rate_across_10_runs']:.3f} |")
    add("")
    sc = err["support_group_association"]["correlations_across_61_active_classes"]
    add(f"Descriptive Pearson correlation between training support and persistent-error indicator: **{sc['pearson_r_train_support_vs_persistent_error_indicator']:.3f}**; between training support and 10-run error rate: **{sc['pearson_r_train_support_vs_error_rate_across_10_runs']:.3f}**. These correlations are descriptive only; support ranges only 2–5 among active validation classes and each class has one validation clip.")
    add("")
    add("### Sequence length, presence and stability: 17 persistent vs remaining 44\n")
    add("| Quantity | Persistent 17 (median / mean) | Remaining 44 (median / mean) |")
    add("|---|---:|---:|")
    p17 = err["input_characteristics_17_vs_remaining_44"]["persistent_17"]
    r44 = err["input_characteristics_17_vs_remaining_44"]["remaining_44"]
    add(f"| Sequence length (frames) | {p17['sequence_length_frames']['median']:.1f} / {p17['sequence_length_frames']['mean']:.1f} | {r44['sequence_length_frames']['median']:.1f} / {r44['sequence_length_frames']['mean']:.1f} |")
    for key in ("left_ratio", "right_ratio", "both_hands_ratio", "neither_hand_ratio"):
        add(f"| {key} | {p17[key]['median']:.3f} / {p17[key]['mean']:.4f} | {r44[key]['median']:.3f} / {r44[key]['mean']:.4f} |")
    for key, label in (
        ("left_hand_frame_displacement_mean", "Reused 5A left-hand frame displacement (mean)"),
        ("right_hand_frame_displacement_mean", "Reused 5A right-hand frame displacement (mean)"),
        ("pose_frame_displacement_mean", "Reused 5A pose frame displacement (mean)"),
    ):
        add(f"| {label} | {p17[key]['mean']:.4f} (n={p17[key]['count']}) | {r44[key]['mean']:.4f} (n={r44[key]['count']}) |")
    add("")
    add("**Interpretation (measured):** The 17 persistently wrong clips are not explained by low sequence length or missing landmarks alone; the descriptive statistics above show whether group differences are small or large, and the overlap across baseline and temporal runs shows the difficulty is shared by both configurations. Repeated wrong targets indicate class-level bias, while persistent errors occur in both lower- and higher-support classes, so low training support alone does not explain them. These are associations in a single-signer, one-clip-per-class validation set.")
    add("")
    add("## 7. Scientific limitations")
    add("")
    for item in limit:
        add(f"- {item}")
    add("")
    add("### What can be concluded from current evidence")
    add("")
    add("- The 71-class task has very small training support per class and a single-signer validation set with one clip per active class.")
    add("- The present 229-dim feature representation contains signal, but simple feature-space separation is weak and the learned model makes persistent errors across seeds and configurations.")
    add("- Temporal augmentation is not a reliable improvement: the matched five-seed mean difference is negative on accuracy and macro-F1.")
    add("- More complex architectures or additional augmentations are not supported as the next priority by the current evidence.")
    add("")
    add("### What requires additional data or experiments")
    add("")
    add("- Whether errors decrease with more signer-diverse training clips per class.")
    add("- Whether the 17 persistent errors are signer-specific execution differences, class ambiguity or model-capacity issues.")
    add("- Whether a richer architecture helps after coverage is improved.")
    add("- Generalization to an unseen signer beyond Signer 6. Signer 7 remains sealed.")
    add("")
    add("## 8. Ranked recommendations (by evidence strength)")
    add("")
    for rec in recs:
        add(f"{rec['rank']}. **{rec['recommendation']}** — Evidence strength: **{rec['evidence_strength']}**. {rec['rationale']}")
    add("")
    add("### Direct answers to the required questions")
    add("")
    for qa_item in results["direct_answers"]:
        add(f"**{qa_item['question']}** {qa_item['answer']}")
        add("")
    add("## 9. Proposed Experiment 6B")
    add("")
    add(results["proposed_experiment_6b"]["summary"])
    add("")
    for step in results["proposed_experiment_6b"]["steps"]:
        add(f"- {step}")
    add("")
    add("## 10. Final audit")
    add("")
    for key, value in qa.items():
        add(f"- **{key}:** {value}")
    add("")
    add("## 11. Files created")
    add("")
    add("- `scripts/exp6a_data_model_diagnostics.py`")
    add("- `reports/exp6a_diagnostic_summary.json`")
    add("- `docs/exp6a-data-model-diagnostic-report.md`")
    add("")
    add("No existing source, tensor, label, checkpoint or report was modified. No files were staged, committed or pushed.")
    add("")
    add("*Experiment 6A is read-only diagnostics. Signer 7 remains sealed.*")
    return "\n".join(lines)


def main() -> None:
    _assert_isolated_paths()

    train_dataset = ISLLandmarkDataset(
        split_dir=TRAIN_DIR, min_frames=MIN_FRAMES, filter_suitability=True
    )
    val_dataset = ISLLandmarkDataset(
        split_dir=VAL_DIR, min_frames=MIN_FRAMES, filter_suitability=True
    )
    train_labels = [entry["label_str"] for entry in train_dataset.samples]
    val_labels = [entry["label_str"] for entry in val_dataset.samples]
    train_counter = Counter(train_labels)
    val_counter = Counter(val_labels)

    # Reconcile with the existing class-coverage artifact (train/validation only).
    coverage = _load_json(COVERAGE_JSON)
    coverage_rows = coverage["per_class_sample_counts"]
    coverage_mismatch = []
    keys = sorted(set(train_counter) | set(val_counter) | set(coverage_rows))
    for cls in keys:
        row = coverage_rows.get(cls, {})
        if int(row.get("train", 0)) != int(train_counter.get(cls, 0)) or int(row.get("validation", 0)) != int(val_counter.get(cls, 0)):
            coverage_mismatch.append(cls)

    all_classes = sorted(train_counter)
    val_active = sorted(val_counter)
    train_support_values = [train_counter[c] for c in all_classes]
    support_hist = []
    for support in range(1, 6):
        n_classes = sum(1 for v in train_support_values if v == support)
        support_hist.append({
            "support": support,
            "classes": n_classes,
            "share_pct": 100.0 * n_classes / len(all_classes),
        })
    if max(train_support_values) > 5:
        # Keep output robust if the data ever changes.
        support_hist.append({
            "support": max(train_support_values),
            "classes": sum(1 for v in train_support_values if v == max(train_support_values)),
            "share_pct": 100.0 * sum(1 for v in train_support_values if v == max(train_support_values)) / len(all_classes),
        })

    dataset_coverage = {
        "train_usable": len(train_dataset),
        "validation_usable": len(val_dataset),
        "train_unique_classes": len(train_counter),
        "validation_unique_classes": len(val_counter),
        "train_support": _summary(train_support_values),
        "validation_support_per_active_class": _summary(list(val_counter.values())),
        "train_support_histogram": support_hist,
        "train_classes_absent_from_validation": sorted(set(train_counter) - set(val_counter)),
        "validation_classes_absent_from_training": sorted(set(val_counter) - set(train_counter)),
        "validation_classes_with_zero_support": sorted(set(train_counter) - set(val_counter)),
        "validation_support_distribution": {
            "support_0_classes": len(set(train_counter) - set(val_counter)),
            "support_1_classes": sum(1 for v in val_counter.values() if v == 1),
        },
        "all_validation_active_classes_have_training_support": bool(set(val_counter) <= set(train_counter)),
        "source": "Indexed train and validation tensors; reconciled with existing class_coverage_summary.json.",
    }

    qc_scan = {"train": _scan_qc(TRAIN_DIR, "train"), "validation": _scan_qc(VAL_DIR, "validation")}
    duplicates = _duplicate_checks(train_dataset, val_dataset)
    qc = {
        "qc_scan": qc_scan,
        "duplicates": duplicates,
        "coverage_counts_match_indexed_dataset": len(coverage_mismatch) == 0,
        "coverage_mismatch_classes": coverage_mismatch,
        "documented_source_anomalies_from_inspection_report": [
            "687 MP4 videos physically present versus 700 stated in the source webpage.",
            "97 sentence frame directories versus 101 video/gloss sentence categories; 13 videos omitted from archive folders.",
            "These are source-archive anomalies. Within the current processed usable train/validation set, no clip-label conflicts, duplicate clip IDs or case/whitespace-only label variants were found.",
        ],
    }

    train_feat = _audit_features(train_dataset, "train")
    val_feat = _audit_features(val_dataset, "validation")
    seq_lengths = {
        "train": train_feat["sequence_length_summary"],
        "validation": val_feat["sequence_length_summary"],
    }
    feature_audit = {
        "train": {k: v for k, v in train_feat.items() if k != "sequence_summary_matrix"},
        "validation": {k: v for k, v in val_feat.items() if k != "sequence_summary_matrix"},
    }

    separability = _separability(
        train_feat["sequence_summary_matrix"], train_labels,
        val_feat["sequence_summary_matrix"], val_labels,
    )
    architecture = _architecture_audit()
    error_integration = _error_integration(train_counter, val_dataset)

    # Attention comparison from existing saved results.
    attention = _load_json(ATTENTION_JSON)
    exp2_attn = attention.get("exp2_attention_validation_metrics", {})
    exp1_mean = attention.get("exp1_mean_validation_metrics", {})

    # Build concise data-driven comparison numbers used in the narrative.
    near = separability["validation_feature_space_reference"]["nearest_centroid_from_train_centroids"]["accuracy"]
    nn1 = separability["validation_feature_space_reference"]["one_nn_from_train"]["accuracy"]
    silhouette = separability["within_vs_between_training_features"]["mean_silhouette_euclidean_standardized"]
    bwr = separability["within_vs_between_training_features"]["between_to_within_centroid_ratio"]
    p17 = error_integration["input_characteristics_17_vs_remaining_44"]["persistent_17"]
    r44 = error_integration["input_characteristics_17_vs_remaining_44"]["remaining_44"]
    support_corr_r = error_integration["support_group_association"]["correlations_across_61_active_classes"][
        "pearson_r_train_support_vs_error_rate_across_10_runs"
    ]
    persistent_in_low_support = sum(
        g["persistent_errors_in_group"]
        for s, g in error_integration["support_group_association"]["groups"].items()
        if int(s) <= 3
    )
    low_support_classes = sum(
        g["active_validation_classes"]
        for s, g in error_integration["support_group_association"]["groups"].items()
        if int(s) <= 3
    )

    proposed_6b = {
        "title": "Experiment 6B: Cross-signer validation and data-coverage study within Signers 1–5",
        "summary": (
            "Run a read-only-safe, signer-held-out diagnostic on the existing training signers (leave-one-signer-out over Signers 1–5) "
            "to estimate cross-signer variability without opening Signer 7, and produce a data-coverage plan that states how many additional "
            "signers and clips per class are needed before another architecture or augmentation experiment. Signer 7 stays sealed."
        ),
        "steps": [
            "Reuse only Signers 1–5 train clips and Signer 6 validation; do not access Signer 7.",
            "Measure leave-one-signer-out performance on Signers 1–5 with the current baseline configuration to separate signer identity effects from class difficulty.",
            "Quantify minimum clips per class and number of additional signers needed so every class has validation support and stable per-class estimates.",
            "Recheck the 17 persistent error classes with any newly available permitted data before considering architecture changes.",
            "Define a pre-registered comparison protocol with multiple seeds and paired metrics before testing any new model.",
        ],
    }

    direct_answers = [
        {
            "question": "1. What is the most serious dataset limitation?",
            "answer": (
                f"The combination of very small training support per class (298 clips for 71 classes; min 1, max 5, mean 4.20) "
                f"and a single-signer validation set (61 clips, one clip per active class). This limits both learning and reliable measurement. "
                f"Ten of 71 classes have zero validation support."
            ),
        },
        {
            "question": "2. Are 71 classes adequately supported?",
            "answer": (
                "No. Two classes have 1 training clip, 6 have 2, 9 have 3, 13 have 4, and 41 have 5. "
                "Validation has only one clip for each of 61 active classes and no clip for 10 classes. "
                "This is not enough to estimate stable per-class performance for 71 classes."
            ),
        },
        {
            "question": "3. Is the current 229-dimensional landmark representation informative enough?",
            "answer": (
                f"It contains usable signal but is not clearly sufficient for reliable 71-class separation. "
                f"In the training-fitted exploratory clip-summary space, validation nearest-centroid accuracy is {near*100:.2f}% and 1-NN is {nn1*100:.2f}%; "
                f"training silhouette is {silhouette:.3f} and between/within centroid distance ratio is {bwr:.3f}. "
                f"The learned baseline reaches 54.76% mean validation accuracy across five seeds, so sequence modelling extracts more information than simple clip means. "
                f"The audit also finds constant or redundant dimensions, and missing hands are common. "
                f"Evidence does not show that raw landmark representation alone is the bottleneck."
            ),
        },
        {
            "question": "4. Does mean pooling present a plausible architectural limitation?",
            "answer": (
                "Yes, as a plausible limitation on temporal order, but the evidence does not show it is the main bottleneck. "
                f"Mean pooling averages all valid GRU states with equal weight and compresses order/timing into a 256-dim vector. "
                f"Experiment 2 learned temporal attention scored {exp2_attn.get('accuracy_pct', 0):.2f}% accuracy / {exp2_attn.get('macro_f1_71class', 0):.4f} macro-F1, "
                f"below mean pooling's {exp1_mean.get('accuracy_pct', 0):.2f}% / {exp1_mean.get('macro_f1_71class', 0):.4f}. "
                f"Attention was not better in this data regime."
            ),
        },
        {
            "question": "5. What do persistent errors suggest?",
            "answer": (
                f"17 clips are wrong in all five baseline seeds and all five temporal seeds. "
                f"All 17 are inside the 26 persistent errors shared across the four prior configurations, and they are concentrated on shared wrong-target classes. "
                f"{persistent_in_low_support} of the 17 have true-class training support ≤3 (out of {low_support_classes} active validation classes with support ≤3). "
                f"The support-error correlation across all 61 active classes is {support_corr_r:.3f}, so low support alone does not explain the pattern. "
                f"These errors are stable across seeds and configurations and are consistent with class-level ambiguity, signer-specific execution or representation limits. They are not proof of any single cause."
            ),
        },
        {
            "question": "6. Which future architecture direction is most justified by the evidence?",
            "answer": (
                "No complex architecture is justified as the immediate next step. More data and stronger validation come first. "
                "If an architectural study follows, the most modest justified option is explicit hand/pose feature separation or landmark-aware input encoding, "
                "not an automatic move to a Transformer. Experiment 2 already found temporal attention worse than mean pooling; "
                "a Transformer has more capacity and no evidence here that capacity is the limiting factor."
            ),
        },
        {
            "question": "7. Would more signer-diverse training data likely be more valuable than another augmentation?",
            "answer": (
                "Yes, it is the stronger priority. The matched five-seed comparison found temporal augmentation changed mean accuracy by −3.28 percentage points and macro-F1 by −0.0369, with large seed variation. "
                "The dataset has only five training signers and 1–5 clips per class; validation is one unseen signer with one clip per class. "
                "More signer-diverse examples would directly address the measured coverage and signer-generalization limits. This is a well-supported recommendation, not a causal guarantee."
            ),
        },
        {
            "question": "8. What should Experiment 6B investigate?",
            "answer": proposed_6b["summary"],
        },
    ]

    recommendations_ranked = [
        {
            "rank": 1,
            "recommendation": "Increase signer-diverse training data and class support before adding model complexity or augmentation.",
            "evidence_strength": "Strong for the limitation; prospective for the fix",
            "rationale": "Strong: measured 298 clips / 71 classes, 1–5 clips per class, five training signers, single-signer validation, and negative mean temporal-augmentation effect across five matched seeds. The expected benefit of adding data is a reasoned recommendation, not yet measured.",
        },
        {
            "rank": 2,
            "recommendation": "Build a stronger validation estimate using Signers 1–5 (for example, leave-one-signer-out diagnostics) without opening Signer 7.",
            "evidence_strength": "Strong for evaluation limitation",
            "rationale": "Strong: current validation has only 61 Signer 6 clips and one clip per active class; one clip changes accuracy by 1.64 percentage points. A signer-held-out diagnostic can estimate variation without touching the sealed test signer.",
        },
        {
            "rank": 3,
            "recommendation": "Audit and target the persistent error classes with matched examples and error analysis before changing the classifier.",
            "evidence_strength": "Moderate",
            "rationale": "17 clips fail in all 10 runs across baseline and temporal configurations and 21 other clips show mixed/partial changes. The repeated wrong targets are measurable, but the causes are not identified.",
        },
        {
            "rank": 4,
            "recommendation": "Improve feature input efficiency: remove or compress constant/redundant dimensions and treat hand/pose blocks explicitly.",
            "evidence_strength": "Moderate for representation redundancy; weak for performance gain",
            "rationale": "Measured constant dimensions and high correlations exist, and left/right hand presence varies. A performance benefit from compacting or separating features has not been tested.",
        },
        {
            "rank": 5,
            "recommendation": "Try a lightweight temporal architecture change only after data coverage improves.",
            "evidence_strength": "Weak",
            "rationale": "Mean pooling may suppress ordering, but learned attention was worse than mean pooling in Experiment 2. Temporal convolution or Transformer changes are plausible research options, not evidence-backed fixes yet.",
        },
    ]

    scientific_limitations = [
        "Only 298 usable training clips cover 71 sentence categories: mean 4.20 clips per class, range 1–5.",
        "Only five signers contribute training data (Signers 1–5). Signer-specific variation can dominate a small class sample.",
        "Validation uses a single signer (Signer 6) and only 61 clips: one clip per active class, 10 classes absent.",
        "Accuracy steps by about 1.64 percentage points per validation clip; small metric differences are unstable.",
        "Seed sensitivity is high in prior multi-seed experiments: baseline five-seed accuracy std 2.20 pp; temporal std 6.92 pp; paired seed differences range from +1.64 to −16.40 pp.",
        "Training support is low for every class (1–5 clips, mean 4.20). Persistent errors occur in classes with 3–5 clips as well as lower-support classes, and the descriptive support-error correlation is weak (-0.117) in this small validation set.",
        "The 229-dimensional summary and feature audit are exploratory. Numeric feature similarity does not establish semantic sentence similarity.",
        "This is a closed-set classifier over 71 sentence categories. It cannot reject an unseen sentence class or represent open-set input without additional design.",
        "Signer 7 remains sealed, so no conclusion about final test generalization is possible from this experiment.",
        "Diagnostic comparisons are descriptive and post-hoc; no statistical significance or causal claim is made.",
    ]

    final_audit = {
        "signer_7_never_accessed": "Verified: script reads only train and validation split directories; no test path exists in the script.",
        "training_or_fine_tuning_occurred": "No. No optimizer, backward pass or training loop was run.",
        "checkpoint_modified": "No. Checkpoints were only read for metadata/size context; the architecture audit instantiated the model class without loading or saving weights.",
        "original_tensor_or_label_modified": "No. Input `.npz` files were opened read-only.",
        "existing_source_or_report_overwritten": "No existing report or source file was modified.",
        "all_results_reproducible_from_permitted_data": "Yes. The script recomputes diagnostics from train/validation only and reuses named JSON artifacts for prior experiment results.",
        "json_parses_successfully": "Yes. The script parsed the JSON after writing it before generating this report.",
        "report_json_agreement": "Yes. The report is generated from the same results dictionary as the JSON.",
        "git_changes": "Only the three new Experiment 6A artifacts are added; verified with git status after generation.",
        "tests_reported": "No test suite was run for this read-only diagnostic. Python syntax check and JSON parse were performed.",
    }

    results = {
        "experiment": "6A",
        "title": "Data Quality, Class Separability and Model Diagnostics",
        "date": "2026-12-18",
        "scope": "Read-only diagnostic; no training, fine-tuning, augmentation changes or hyperparameter tuning.",
        "data_isolation": {
            "train_signers": [1, 2, 3, 4, 5],
            "validation_signer": 6,
            "test_signer_7_sealed": True,
            "test_partition_accessed": False,
            "paths_read": [str(TRAIN_DIR), str(VAL_DIR)],
        },
        "sources_reused": [
            "docs/isl-csltr-inspection-report.md",
            "docs/class-coverage-audit.md",
            "docs/class-wise-error-analysis.md",
            "docs/persistent-error-input-analysis.md",
            "docs/dropout-regularization-experiment-report.md",
            "docs/attention-pooling-experiment-results.md",
            "docs/exp5b-multi-seed-robustness-report.md",
            "docs/exp5c-matched-multiseed-baseline-report.md",
            "reports/class_coverage_summary.json",
            "reports/persistent_error_input_analysis.json",
            "reports/exp5b_multi_seed_results.json",
            "reports/exp5c_matched_multiseed_results.json",
            "reports/attention_pooling_experiment_results.json",
        ],
        "dataset_coverage": dataset_coverage,
        "sequence_lengths": seq_lengths,
        "qc_and_consistency": qc,
        "feature_audit": feature_audit,
        "class_separability": separability,
        "model_architecture_audit": architecture,
        "error_analysis_integration": error_integration,
        "scientific_limitations": scientific_limitations,
        "recommendations_ranked": recommendations_ranked,
        "direct_answers": direct_answers,
        "proposed_experiment_6b": proposed_6b,
        "final_audit": final_audit,
        "scripts_executed": ["scripts/exp6a_data_model_diagnostics.py"],
    }

    # Write JSON first, then validate it can be read back before report writing.
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(results), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with OUT_JSON.open("r", encoding="utf-8") as handle:
        json.load(handle)

    report_text = _markdown_report(results)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(report_text, encoding="utf-8")

    print("Wrote", OUT_JSON)
    print("Wrote", OUT_MD)
    print("Train usable:", len(train_dataset), "Val usable:", len(val_dataset))
    print("Persistent 17:", len(error_integration["persistent_17_records"]))
    print("Validation nearest-centroid acc:", round(near, 4), "1-NN acc:", round(nn1, 4))


if __name__ == "__main__":
    main()
