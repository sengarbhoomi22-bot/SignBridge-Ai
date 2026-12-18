"""Diagnostic script for SignBridge AI GRU baseline error analysis.

Analyzes:
1. Predictions of best checkpoint on validation partition (Signer 6).
2. Confusion matrix and top false-positive attractor classes.
3. Active vs 71-class Macro-F1 comparison.
4. Biomechanical and preprocessing distribution comparison (Signers 1-5 vs Signer 6):
   - Sequence length T
   - Hand presence ratios (left, right, both, none)
   - Coordinate statistics (mean, std, ranges for hands and pose)
   - Normalization validity
   - Applied rotation
"""

import json
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn.functional as F

from backend.app.ml.dataset import ISLLandmarkDataset
from backend.app.ml.collate import SequenceBatchCollator
from backend.app.ml.inference import SignBridgeInferenceEngine
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
from backend.app.ml.metrics import compute_classification_metrics, compute_confusion_matrix


def run_diagnostics():
    data_dir = Path("data/processed/isl_csltr_tensors_v2")
    checkpoint_path = Path("models/checkpoints/gru_baseline_v1/best_gru_model.pt")
    
    assert checkpoint_path.exists(), f"Checkpoint not found: {checkpoint_path}"
    
    # 1. Load Checkpoint
    chk = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    epoch = chk["epoch"]
    classes = chk["classes"]
    num_classes = chk["num_classes"]
    
    model = SignBridgeGRUClassifier.from_config(chk["model_config"])
    model.load_state_dict(chk["model_state_dict"])
    model.eval()
    
    print(f"Loaded checkpoint from Epoch {epoch} with {num_classes} classes.")
    
    # 2. Load Datasets
    train_ds = ISLLandmarkDataset(data_dir / "train", filter_suitability=True, min_frames=10)
    val_ds = ISLLandmarkDataset(data_dir / "validation", filter_suitability=True, min_frames=10)
    
    print(f"Loaded {len(train_ds)} train samples and {len(val_ds)} val samples.")
    
    # Map classes to ID
    class_to_id = {c: i for i, c in enumerate(classes)}
    
    # 3. Evaluate Validation Predictions in Detail
    collator = SequenceBatchCollator(feature_dim=229)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collator)
    
    val_records = []
    y_true_list = []
    y_pred_list = []
    y_conf_list = []
    
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            feats = batch["features"]
            lens = batch["lengths"]
            meta = batch["metadata"][0]
            true_label = meta["sentence_text"]
            true_id = class_to_id[true_label]
            
            logits = model(feats, lens)
            probs = F.softmax(logits, dim=-1).squeeze(0)
            
            pred_id = int(torch.argmax(probs).item())
            pred_label = classes[pred_id]
            conf = float(probs[pred_id].item())
            
            y_true_list.append(true_id)
            y_pred_list.append(pred_id)
            y_conf_list.append(conf)
            
            is_correct = (true_id == pred_id)
            
            val_records.append({
                "clip_id": meta.get("clip_id", ""),
                "true_label": true_label,
                "pred_label": pred_label,
                "is_correct": is_correct,
                "confidence": round(conf, 4),
                "true_id": true_id,
                "pred_id": pred_id
            })
            
    # Confusion Matrix
    cm = compute_confusion_matrix(y_true_list, y_pred_list, num_classes=num_classes)
    
    # Check top confusion pairs
    confusion_pairs = []
    for r in val_records:
        if not r["is_correct"]:
            confusion_pairs.append((r["true_label"], r["pred_label"]))
            
    confusion_counter = Counter(confusion_pairs)
    
    # False positive attractor classes
    pred_counts = Counter(y_pred_list)
    attractor_classes = []
    for cid, count in pred_counts.most_common():
        cname = classes[cid]
        # TP count
        tp = sum(1 for r in val_records if r["pred_id"] == cid and r["is_correct"])
        fp = count - tp
        attractor_classes.append({
            "class_id": cid,
            "class_name": cname,
            "total_predicted": count,
            "true_positives": tp,
            "false_positives": fp,
            "precision": round(tp / count, 4) if count > 0 else 0.0
        })
        
    # Active vs 71-class Macro-F1
    active_val_class_ids = sorted(list(set(y_true_list)))
    metrics_71 = compute_classification_metrics(y_true_list, y_pred_list, num_classes=71, class_names=classes)
    
    # Compute active-class only Macro-F1 (over the 61 classes with support > 0)
    active_f1s = [metrics_71["per_class"][classes[cid]]["f1"] for cid in active_val_class_ids]
    active_precs = [metrics_71["per_class"][classes[cid]]["precision"] for cid in active_val_class_ids]
    active_recs = [metrics_71["per_class"][classes[cid]]["recall"] for cid in active_val_class_ids]
    
    active_macro_f1 = float(np.mean(active_f1s))
    active_macro_prec = float(np.mean(active_precs))
    active_macro_rec = float(np.mean(active_recs))
    
    print("\n--- Metric Comparison ---")
    print(f"Overall Accuracy: {metrics_71['accuracy']:.4f} (3 / 61)")
    print(f"Global 71-class Macro-F1: {metrics_71['macro_f1']:.4f}")
    print(f"Active 61-class Macro-F1: {active_macro_f1:.4f}")
    print(f"Active 61-class Macro-Precision: {active_macro_prec:.4f}")
    print(f"Active 61-class Macro-Recall: {active_macro_rec:.4f}")
    
    # 4. Preprocessing and Biomechanical Distribution Analysis
    def analyze_dataset_features(ds):
        seq_lengths = []
        left_ratios = []
        right_ratios = []
        both_ratios = []
        neither_ratios = []
        norm_ratios = []
        rotations = []
        signer_counts = Counter()
        
        # Landmark coordinate accumulations
        lh_means = []
        rh_means = []
        pose_means = []
        lh_stds = []
        rh_stds = []
        pose_stds = []
        
        for sample in ds.samples:
            path = sample["path"]
            with np.load(path, allow_pickle=True) as d:
                feat = d["features"]
                meta = sample["metadata"]
                
            T = feat.shape[0]
            seq_lengths.append(T)
            
            m_left = feat[:, 225]
            m_right = feat[:, 226]
            m_pose = feat[:, 227]
            m_norm = feat[:, 228]
            
            l_pres = (m_left > 0.5)
            r_pres = (m_right > 0.5)
            
            left_ratios.append(float(np.mean(l_pres)))
            right_ratios.append(float(np.mean(r_pres)))
            both_ratios.append(float(np.mean(l_pres & r_pres)))
            neither_ratios.append(float(np.mean((~l_pres) & (~r_pres))))
            norm_ratios.append(float(np.mean(m_norm > 0.5)))
            
            rotations.append(meta.get("applied_rotation_deg", 0))
            signer_counts[str(meta.get("signer_id", ""))] += 1
            
            # Slices
            lh_coords = feat[:, 0:63]
            rh_coords = feat[:, 63:126]
            pose_coords = feat[:, 126:225]
            
            # Compute means for frames where hand is present
            if np.any(l_pres):
                lh_means.append(float(np.mean(lh_coords[l_pres])))
                lh_stds.append(float(np.std(lh_coords[l_pres])))
            if np.any(r_pres):
                rh_means.append(float(np.mean(rh_coords[r_pres])))
                rh_stds.append(float(np.std(rh_coords[r_pres])))
            pose_means.append(float(np.mean(pose_coords)))
            pose_stds.append(float(np.std(pose_coords)))
            
        return {
            "num_samples": len(ds),
            "signers": dict(signer_counts),
            "seq_length": {
                "mean": round(float(np.mean(seq_lengths)), 2),
                "std": round(float(np.std(seq_lengths)), 2),
                "median": round(float(np.median(seq_lengths)), 2),
                "min": int(np.min(seq_lengths)),
                "max": int(np.max(seq_lengths)),
            },
            "hand_presence": {
                "left_hand_ratio_mean": round(float(np.mean(left_ratios)), 4),
                "right_hand_ratio_mean": round(float(np.mean(right_ratios)), 4),
                "both_hands_ratio_mean": round(float(np.mean(both_ratios)), 4),
                "neither_hand_ratio_mean": round(float(np.mean(neither_ratios)), 4),
            },
            "norm_valid_ratio_mean": round(float(np.mean(norm_ratios)), 4),
            "rotations": dict(Counter(rotations)),
            "landmark_coordinate_stats": {
                "left_hand_mean": round(float(np.mean(lh_means)), 4) if lh_means else None,
                "left_hand_std": round(float(np.mean(lh_stds)), 4) if lh_stds else None,
                "right_hand_mean": round(float(np.mean(rh_means)), 4) if rh_means else None,
                "right_hand_std": round(float(np.mean(rh_stds)), 4) if rh_stds else None,
                "pose_mean": round(float(np.mean(pose_means)), 4),
                "pose_std": round(float(np.mean(pose_stds)), 4),
            }
        }
        
    print("\nAnalyzing train feature distributions...")
    train_dist = analyze_dataset_features(train_ds)
    print("Analyzing val feature distributions...")
    val_dist = analyze_dataset_features(val_ds)
    
    # 5. Class-wise training support vs validation performance
    train_counts = Counter(s["label_str"] for s in train_ds.samples)
    val_counts = Counter(s["label_str"] for s in val_ds.samples)
    
    class_perf = []
    for cname in classes:
        t_cnt = train_counts.get(cname, 0)
        v_cnt = val_counts.get(cname, 0)
        m = metrics_71["per_class"][cname]
        class_perf.append({
            "class_name": cname,
            "train_support": t_cnt,
            "val_support": v_cnt,
            "val_true_positives": m["true_positives"],
            "val_false_positives": m["false_positives"],
            "val_false_negatives": m["false_negatives"],
            "val_precision": m["precision"],
            "val_recall": m["recall"],
            "val_f1": m["f1"]
        })
        
    # Highest and lowest validation performance
    # Sorted by F1 descending
    perf_sorted = sorted(class_perf, key=lambda x: (x["val_f1"], x["val_recall"]), reverse=True)
    highest_perf = [x for x in perf_sorted if x["val_f1"] > 0]
    lowest_perf_active = [x for x in perf_sorted if x["val_support"] > 0 and x["val_f1"] == 0]
    
    # 6. Assemble Full Diagnostic Report
    diagnostic_report = {
        "summary": {
            "checkpoint_epoch": epoch,
            "total_val_samples": len(val_ds),
            "correct_val_samples": int(np.sum(cm.diagonal())),
            "val_accuracy": metrics_71["accuracy"],
            "global_71_macro_f1": metrics_71["macro_f1"],
            "active_61_macro_f1": round(active_macro_f1, 4),
            "active_61_macro_precision": round(active_macro_prec, 4),
            "active_61_macro_recall": round(active_macro_rec, 4),
            "active_classes_count": len(active_val_class_ids),
            "zero_support_classes_count": 71 - len(active_val_class_ids)
        },
        "top_attractor_classes": attractor_classes[:10],
        "top_confusion_pairs": [
            {"true_class": pair[0], "predicted_class": pair[1], "count": cnt}
            for pair, cnt in confusion_counter.most_common(10)
        ],
        "distribution_comparison": {
            "train_signers_1_to_5": train_dist,
            "val_signer_6": val_dist
        },
        "class_performance_highlights": {
            "highest_performing": highest_perf,
            "lowest_performing_sample_count": len(lowest_perf_active)
        },
        "detailed_class_performance": class_perf
    }
    
    out_path = Path("reports/gru_baseline_error_analysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(diagnostic_report, f, indent=2)
    print(f"\nWrote diagnostic report to {out_path}")

if __name__ == "__main__":
    run_diagnostics()
