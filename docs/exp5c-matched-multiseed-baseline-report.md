# SignBridge AI — Experiment 5C: Matched Multi-Seed Baseline Evaluation

**Baseline:** Experiment 3A configuration (temporal disabled), five fresh seeds  
**Comparison:** Experiment 4B temporal speed scaling ([0.90, 1.10]), five matched seeds from Experiment 5B  
**Validation:** Signer 6 only (61 samples, 61 active classes)  
**Signer 7 (test):** not accessed, not loaded, not evaluated  
**Machine-readable results:** `reports/exp5c_matched_multiseed_results.json`

---

## 1. Experimental configuration and matched design

- Baseline configuration is based on the saved authoritative Experiment 3A config: `models/checkpoints/exp3_dropout_04/training_config.json`.
- Model: 1-layer bidirectional GRU, hidden 128, mean pooling, dropout 0.4.
- Optimizer: AdamW, lr=0.001, weight decay=0.0001, batch size 16, max epochs 100, patience 10, gradient clip 1.0.
- Loss: unweighted CrossEntropyLoss. Checkpoint selection: validation global 71-class macro-F1 (first strict improvement).
- Minimum sequence length 10. Spatial augmentation disabled. Temporal augmentation disabled.
- Only intended difference from matched Experiment 4B runs: temporal augmentation flag (3A off, 4B on with range [0.90, 1.10]).
- Config discrepancy note: The saved Experiment 3A training_config.json predates the augmentation fields and omits them. All fields present in the saved 3A config match the new runs. New runs record the default augmentation fields, with augmentation_enabled=false and temporal_augmentation_enabled=false.
- New run configs were verified identical to the saved Experiment 3A fields and identical to Experiment 5B configs except temporal flag and checkpoint directory.
- Seeds: **42, 7, 21, 123, 2026**. All five baseline runs were newly trained; no 5B checkpoint was reused.

### Randomness control
- Python: random.seed(seed) in set_seed
- NumPy: np.random.seed(seed) in set_seed
- PyTorch CPU: torch.manual_seed(seed) in set_seed
- PyTorch CUDA: torch.cuda.manual_seed_all + cudnn deterministic flags when CUDA is available (not used; device=cpu)
- DataLoader shuffling: train DataLoader shuffle=True uses global torch RNG seeded by torch.manual_seed(seed); validation shuffle=False
- Augmentation sampling: augmentation disabled for 5C; no augmentation sampling occurs
- Model initialization: model is constructed after set_seed(seed); initializer draws use the seeded global torch RNG
- Limitation: PYTHONHASHSEED is assigned inside the running process after interpreter start; torch.use_deterministic_algorithms is not enabled; device is CPU with num_workers=0.

## 2. Data isolation

- Training: Signers 1-5 (existing processed tensors; 298 usable samples).
- Validation: Signer 6 (61 usable samples, 61 active classes).
- Test: Signer 7 — not accessed, not loaded, not evaluated.
- Validation signer IDs observed: `6`.
- Each run wrote to a unique `models/checkpoints/exp5c_seed<seed>/` directory containing the best checkpoint, label mapping, training config and training history.
- No original tensor, existing checkpoint, or Experiment 5B artifact was modified.

## 3. Five individual baseline results (best checkpoint, Signer 6)

| Seed | Best epoch | Stop epoch | Duration (s) | Val loss | Accuracy | Correct / 61 | Global macro-F1 | Active macro-F1 | Macro precision | Macro recall | Unique predicted classes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 39 | 49 | 217.72 | 2.2791 | 52.46% | 32 / 61 | 0.3826 | 0.4454 | 0.3549 | 0.4507 | 41 |
| 7 | 58 | 68 | 299.75 | 1.9584 | 55.74% | 34 / 61 | 0.4249 | 0.4945 | 0.4042 | 0.4789 | 42 |
| 21 | 70 | 80 | 276.26 | 2.1656 | 57.38% | 35 / 61 | 0.4308 | 0.5014 | 0.4086 | 0.4930 | 41 |
| 123 | 57 | 67 | 227.45 | 2.0611 | 55.74% | 34 / 61 | 0.4272 | 0.4973 | 0.4066 | 0.4789 | 45 |
| 2026 | 57 | 67 | 235.82 | 2.3952 | 52.46% | 32 / 61 | 0.3967 | 0.4618 | 0.3761 | 0.4507 | 39 |

- Fresh seed-42 baseline reproduces saved original Experiment 3A metrics: **True**.
- Fresh seed-42 minus saved original 3A: accuracy +0.00 pp, macro-F1 +0.0000, loss +0.0000.
- Every fixed seed's recomputed metrics matched the metrics saved inside its checkpoint.

## 4. Aggregate baseline metrics

| Group | Accuracy | Global macro-F1 | Active macro-F1 | Validation loss |
|---|---|---|---|---|
| Baseline 3A (five seeds, temporal off) | 54.76% ± 2.20% (min 52.46%, max 57.38%) | 0.4124 ± 0.0215 (min 0.3826, max 0.4308) | 0.4801 ± 0.0250 (min 0.4454, max 0.5014) | 2.1719 ± 0.1727 (min 1.9584, max 2.3952) |
| Temporal 4B (five seeds, temporal on) | 51.48% ± 6.92% (min 39.34%, max 55.74%) | 0.3755 ± 0.0612 (min 0.2700, max 0.4272) | 0.4371 ± 0.0713 (min 0.3142, max 0.4973) | 2.3057 ± 0.3203 (min 2.1319, max 2.8759) |

Standard deviations are sample standard deviations (n−1). The validation set has 61 samples; one clip changes accuracy by about 1.64 percentage points. No statistical significance is claimed, and this split does not establish generalization to unseen signers.

## 5. Paired five-seed comparison against Experiment 4B

| Seed | 3A acc | 4B acc | Acc Δ (pp) | 3A macro-F1 | 4B macro-F1 | Macro-F1 Δ | Active Δ | Precision Δ | Recall Δ | Correct Δ | Loss Δ (4B−3A) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 52.46% | 54.10% | +1.64 | 0.3826 | 0.3920 | +0.0094 | +0.0109 | +0.0071 | +0.0141 | +1 | -0.1414 |
| 7 | 55.74% | 39.34% | -16.40 | 0.4249 | 0.2700 | -0.1549 | -0.1803 | -0.1585 | -0.1409 | -10 | +0.9175 |
| 21 | 57.38% | 55.74% | -1.64 | 0.4308 | 0.4049 | -0.0259 | -0.0301 | -0.0305 | -0.0141 | -1 | +0.0452 |
| 123 | 55.74% | 55.74% | +0.00 | 0.4272 | 0.4272 | +0.0000 | +0.0000 | +0.0023 | +0.0000 | +0 | +0.1113 |
| 2026 | 52.46% | 52.46% | +0.00 | 0.3967 | 0.3836 | -0.0131 | -0.0153 | -0.0176 | +0.0000 | +0 | -0.2633 |

- Mean paired difference (4B − 3A): accuracy **-3.28 pp** (std 7.43, range -16.40 to +1.64), correct samples -2.00, global macro-F1 **-0.0369** (std 0.0673), active macro-F1 -0.0430, precision -0.0394, recall -0.0282, validation loss +0.1339.
- Positive accuracy difference in 1/5 seeds, negative in 2, tie in 2. Positive macro-F1 difference in 1/5 seeds. Positive on both metrics in 1/5 seeds.

## 6. Prediction-level comparison

### Per seed

| Seed | Corrected by temporal | Harmed by temporal | Prediction changed | Prediction unchanged |
|---:|---:|---:|---:|---:|
| 42 | 3 | 2 | 10 | 51 |
| 7 | 0 | 10 | 27 | 34 |
| 21 | 1 | 2 | 8 | 53 |
| 123 | 2 | 2 | 10 | 51 |
| 2026 | 3 | 3 | 17 | 44 |

### Corrected or harmed clips per seed

| Seed | Corrected clips | Harmed clips |
|---:|---|---|
| 42 | `cold_4`, `outside_3`, `room_3` | `congratulations_4`, `difference_4` |
| 7 | none | `bad_4`, `cold_4`, `difference_4`, `got_hurt_4`, `hate_it`, `mean_4`, `sorry_hear_4`, `take_care_4`, `very_happy_3`, `welcome_4` |
| 21 | `i_am_crying_4` | `fever_4`, `heart_4` |
| 123 | `cold_4`, `time_4` | `food_3`, `worry_3` |
| 2026 | `beautiful_3`, `favour_4`, `outside_3` | `cold_4`, `congratulations_4`, `food_3` |

### Across all five seeds

- Category counts: `{'no_directional_change': 23, 'consistently_misclassified_by_both_all_five_seeds': 17, 'mixed_or_partial': 21}`.
- Consistently improved in all five seeds: **0** (none).
- Consistently harmed in all five seeds: **0** (none).
- Consistently misclassified by both configurations in all five seeds: **17**.
- Corrected in at least one seed: **7**.
- Harmed in at least one seed: **15**.
- Both corrected in some seed and harmed in another: **1** (`cold_4`).

Category definitions:
- `consistently_improved_all_five_seeds`: 3A wrong and 4B correct in all five seeds.
- `consistently_harmed_all_five_seeds`: 3A correct and 4B wrong in all five seeds.
- `consistently_misclassified_by_both_all_five_seeds`: 3A wrong and 4B wrong in all five seeds.
- `mixed_or_partial`: any other clip with at least one correction or harm in some seed.
- `no_directional_change`: no seed has a correction or harm (correctness unchanged in all seeds).

### Clips with any correction or harm across seeds

| Clip ID | True class | 3A correct seeds | 4B correct seeds | Corrected seeds | Harmed seeds | Category |
|---|---|---:|---:|---|---|---|
| `bad_4` | you are bad | 3 | 2 | none | 7 | mixed_or_partial |
| `beautiful_3` | This place is beautiful | 0 | 1 | 2026 | none | mixed_or_partial |
| `cold_4` | i am feeling cold | 3 | 3 | 42, 123 | 7, 2026 | mixed_or_partial |
| `congratulations_4` | congratulations | 4 | 2 | none | 42, 2026 | mixed_or_partial |
| `difference_4` | it does not make any difference to me | 4 | 2 | none | 42, 7 | mixed_or_partial |
| `favour_4` | do me a favour | 0 | 1 | 2026 | none | mixed_or_partial |
| `fever_4` | i am suffering from fever | 5 | 4 | none | 21 | mixed_or_partial |
| `food_3` | had your food | 3 | 1 | none | 123, 2026 | mixed_or_partial |
| `got_hurt_4` | i got hurt | 5 | 4 | none | 7 | mixed_or_partial |
| `hate_it` | i do not like it | 3 | 2 | none | 7 | mixed_or_partial |
| `heart_4` | do not take it to the heart | 5 | 4 | none | 21 | mixed_or_partial |
| `i_am_crying_4` | i am crying | 4 | 5 | 21 | none | mixed_or_partial |
| `mean_4` | i do not mean it | 4 | 3 | none | 7 | mixed_or_partial |
| `outside_3` | shall we go outside | 1 | 3 | 42, 2026 | none | mixed_or_partial |
| `room_3` | He is going into the room | 2 | 3 | 42 | none | mixed_or_partial |
| `sorry_hear_4` | i am so sorry to hear that | 5 | 4 | none | 7 | mixed_or_partial |
| `take_care_4` | take care of yourself | 5 | 4 | none | 7 | mixed_or_partial |
| `time_4` | let him take time | 4 | 5 | 123 | none | mixed_or_partial |
| `very_happy_3` | i am very happy | 5 | 4 | none | 7 | mixed_or_partial |
| `welcome_4` | you are welcome | 5 | 4 | none | 7 | mixed_or_partial |
| `worry_3` | do not worry | 4 | 3 | none | 123 | mixed_or_partial |

Full per-sample records for all 61 clips are in the JSON artifact.

## 7. Scientific interpretation

1. **Does Experiment 4B outperform Experiment 3A on average?** No: the five-seed mean paired difference (4B minus 3A) is -3.28 pp accuracy and -0.0369 global macro-F1.

2. **Does temporal speed scaling improve performance consistently across seeds?** No. Experiment 4B improves accuracy in 1/5 seeds (decreases in 2, ties in 2) and improves global macro-F1 in 1/5 seeds; it improves both in 1/5 seeds. The direction is not consistent across seeds.

3. **What is the mean paired difference?** Mean paired difference (4B minus 3A) across five seeds: accuracy -3.28 pp, correct samples -2.00, global macro-F1 -0.0369, active macro-F1 -0.0430, validation loss +0.1339.

4. **How much seed-to-seed variability exists in each group?** Baseline 3A accuracy 54.76% ± 2.20% (range 52.46%–57.38%), macro-F1 0.4124 ± 0.0215. Temporal 4B accuracy 51.48% ± 6.92% (range 39.34%–55.74%), macro-F1 0.3755 ± 0.0612.

5. **Which validation samples benefit consistently?** Consistently improved in all five seeds: 0 clip(s) (none). Samples corrected in at least one seed: 7.

6. **Which samples are consistently harmed?** Consistently harmed in all five seeds: 0 clip(s) (none). Samples harmed in at least one seed: 15. Samples with both correction and harm across seeds: 1 (cold_4).

7. **Does temporal augmentation deserve to remain optional?** Yes, temporal speed scaling may remain an optional, disabled-by-default configuration, but the evidence does not establish a reliable average benefit. The paired direction varies by seed and the five-seed mean difference is small relative to seed variability.

8. **What should the next experiment investigate?** Investigate data/model limitations first: the dataset has one training clip per signer per class at most (1-5 clips per class) and validation has 61 clips from one signer. Do not add a new augmentation or tune hyperparameters from this result; prioritise cross-signer data coverage, multi-seed validation reliability, and error analysis on the clips wrong in both configurations.

## 8. Limitations

- Validation has 61 samples from one signer (Signer 6); one clip changes accuracy by about 1.64 percentage points.
- Five seeds are small; no statistical significance test was run and no significance is claimed.
- Seed-level standard deviation describes training-seed sensitivity on Signer 6 only; it is not evidence of generalization to unseen signers.
- Early stopping uses the same Signer 6 split that is reported, so best-checkpoint metrics are optimistic.
- Fresh seed-42 baseline may differ from the archived Experiment 3A result because of environment/library details; recorded explicitly in original_exp3a_reference_check.
- Temporal speed scaling changes both model training randomness (augmentation seed draws) and data; matched seeds control initial RNG streams but do not make the two training trajectories identical.
- PYTHONHASHSEED is set after interpreter start and torch deterministic algorithms are not enabled.
- Training durations come from captured training logs.

## 9. Recommendation

Investigate data/model limitations first: the dataset has one training clip per signer per class at most (1-5 clips per class) and validation has 61 clips from one signer. Do not add a new augmentation or tune hyperparameters from this result; prioritise cross-signer data coverage, multi-seed validation reliability, and error analysis on the clips wrong in both configurations.

## 10. Execution record and tests

- `scripts/train_gru.py (existing, unmodified) for seeds 42, 7, 21, 123, 2026 with augmentations disabled`
- `scripts/evaluate_exp5c_matched_comparison.py (new evaluation/diagnostic script)`
- Each new checkpoint's saved metrics were independently reproduced on Signer 6 validation.
- JSON was parsed successfully after generation.
- Existing shared training, model, augmentation and dataset code was not modified.
