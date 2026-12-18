"""Script to audit sentence class coverage across train, validation, and test partitions."""

import json
from pathlib import Path
from collections import Counter, defaultdict
import statistics
import csv
import numpy as np

def audit_coverage():
    data_dir = Path("data/processed/isl_csltr_tensors_v2")
    manifest_path = data_dir / "manifests" / "master_manifest.csv"
    
    # 1. Read master manifest if present
    manifest_rows = []
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            manifest_rows = list(reader)
        print(f"Loaded master manifest with {len(manifest_rows)} rows.")
    
    # 2. Read usable tensors using the exact ISLLandmarkDataset filtering logic
    splits = ["train", "validation", "test"]
    partition_samples = defaultdict(list)
    partition_categories = defaultdict(list)
    partition_class_counts = {}
    partition_signers = defaultdict(set)
    
    min_frames = 10
    
    for split in splits:
        split_dir = data_dir / split
        npz_files = sorted(split_dir.glob("*.npz"))
        
        for npz_path in npz_files:
            try:
                with np.load(npz_path, allow_pickle=True) as data:
                    meta_raw = data["metadata"]
                    meta = json.loads(str(meta_raw)) if isinstance(meta_raw, (str, np.ndarray)) else meta_raw
                    feat_shape = data["features"].shape
                
                # Check partition-appropriate quality
                qc_pass = meta.get("qc_pass", False)
                if not qc_pass:
                    continue
                
                if split == "train":
                    if not meta.get("suitability_for_training", False):
                        continue
                elif split in ("validation", "test"):
                    if not meta.get("signer_identity_verified", False):
                        continue
                
                t_frames = feat_shape[0]
                if t_frames < min_frames:
                    continue
                
                sentence = meta.get("sentence_text", "").strip()
                if not sentence:
                    continue
                
                signer_id = str(meta.get("signer_id", ""))
                clip_id = meta.get("clip_id", npz_path.stem)
                
                partition_samples[split].append({
                    "clip_id": clip_id,
                    "sentence": sentence,
                    "signer_id": signer_id,
                    "num_frames": t_frames,
                    "file": npz_path.name
                })
                partition_categories[split].append(sentence)
                partition_signers[split].add(signer_id)
            except Exception as e:
                print(f"Error reading {npz_path}: {e}")
        
        counts = Counter(partition_categories[split])
        partition_class_counts[split] = dict(counts)
        print(f"Split '{split}': {len(partition_samples[split])} usable samples across {len(counts)} categories.")
        print(f"  Signers: {sorted(list(partition_signers[split]))}")

    # Sets of classes
    train_classes = set(partition_class_counts["train"].keys())
    val_classes = set(partition_class_counts["validation"].keys())
    test_classes = set(partition_class_counts["test"].keys())
    
    # Analysis
    union_all = train_classes | val_classes | test_classes
    intersection_all = train_classes & val_classes & test_classes
    
    val_absent_from_train = sorted(list(val_classes - train_classes))
    test_absent_from_train = sorted(list(test_classes - train_classes))
    train_absent_from_val = sorted(list(train_classes - val_classes))
    train_absent_from_test = sorted(list(train_classes - test_classes))
    
    train_val_overlap = sorted(list(train_classes & val_classes))
    train_test_overlap = sorted(list(train_classes & test_classes))
    val_test_overlap = sorted(list(val_classes & test_classes))
    
    print("\n--- Summary of Overlaps ---")
    print(f"Total Unique Classes across all partitions: {len(union_all)}")
    print(f"Classes in Train: {len(train_classes)}")
    print(f"Classes in Validation: {len(val_classes)}")
    print(f"Classes in Test: {len(test_classes)}")
    print(f"Classes in Train & Val & Test (Intersection): {len(intersection_all)}")
    print(f"Validation classes absent from Train: {len(val_absent_from_train)} -> {val_absent_from_train}")
    print(f"Test classes absent from Train: {len(test_absent_from_train)} -> {test_absent_from_train}")
    print(f"Train classes absent from Validation: {len(train_absent_from_val)} -> {train_absent_from_val}")
    print(f"Train classes absent from Test: {len(train_absent_from_test)} -> {train_absent_from_test}")
    
    # Class distribution stats in Train
    train_counts_list = list(partition_class_counts["train"].values())
    train_hist = Counter(train_counts_list)
    print("\n--- Train Class Distribution Stats ---")
    print(f"Min samples per class: {min(train_counts_list)}")
    print(f"Max samples per class: {max(train_counts_list)}")
    print(f"Mean samples per class: {statistics.mean(train_counts_list):.2f}")
    print(f"Median samples per class: {statistics.median(train_counts_list):.2f}")
    print("Class frequency histogram (samples_per_class: num_classes):")
    for k in sorted(train_hist.keys()):
        print(f"  {k} samples: {train_hist[k]} classes")
    
    # Compile full report dictionary
    report = {
        "summary": {
            "total_usable_samples": {
                "train": len(partition_samples["train"]),
                "validation": len(partition_samples["validation"]),
                "test": len(partition_samples["test"]),
                "total": len(partition_samples["train"]) + len(partition_samples["validation"]) + len(partition_samples["test"])
            },
            "class_counts_by_partition": {
                "train": len(train_classes),
                "validation": len(val_classes),
                "test": len(test_classes),
                "union_all": len(union_all),
                "intersection_all": len(intersection_all)
            },
            "signer_distribution": {
                split: sorted(list(partition_signers[split])) for split in splits
            }
        },
        "overlaps_and_absences": {
            "classes_in_all_three_partitions": sorted(list(intersection_all)),
            "validation_classes_absent_from_train": val_absent_from_train,
            "test_classes_absent_from_train": test_absent_from_train,
            "train_classes_absent_from_validation": train_absent_from_val,
            "train_classes_absent_from_test": train_absent_from_test,
            "train_val_overlap_count": len(train_val_overlap),
            "train_test_overlap_count": len(train_test_overlap),
            "val_test_overlap_count": len(val_test_overlap)
        },
        "train_class_distribution": {
            "min": min(train_counts_list),
            "max": max(train_counts_list),
            "mean": round(statistics.mean(train_counts_list), 3),
            "median": statistics.median(train_counts_list),
            "histogram": {str(k): train_hist[k] for k in sorted(train_hist.keys())}
        },
        "per_class_sample_counts": {
            cls: {
                "train": partition_class_counts["train"].get(cls, 0),
                "validation": partition_class_counts["validation"].get(cls, 0),
                "test": partition_class_counts["test"].get(cls, 0),
                "total": (partition_class_counts["train"].get(cls, 0) + 
                          partition_class_counts["validation"].get(cls, 0) + 
                          partition_class_counts["test"].get(cls, 0))
            }
            for cls in sorted(union_all)
        }
    }
    
    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "class_coverage_summary.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote full report to {report_path}")

if __name__ == "__main__":
    audit_coverage()
