# SignBridge AI — Experiment 4C: Combined Spatial and Temporal Augmentation

**Document ID:** `docs/combined-augmentation-experiment-report.md`
**Milestone:** Experiment 4C (spatial jitter and temporal speed scaling together)
**Date:** December 2026
**Status:** Complete — single controlled run
**Primary control:** Experiment 3A (`models/checkpoints/exp3_dropout_04/best_gru_model.pt`)
**Spatial reference:** Experiment 4A (`models/checkpoints/exp4a_spatial_jitter/best_gru_model.pt`)
**Temporal reference:** Experiment 4B (`models/checkpoints/exp4b_temporal_speed_scaling/best_gru_model.pt`)
**Checkpoint:** `models/checkpoints/exp4c_combined_augmentation/best_gru_model.pt`
**Safety status:** Signer 7 was not opened. Earlier checkpoints were loaded read-only.

---

## 1. Experiment objective

Test whether applying Experiment 4A spatial coordinate jitter and Experiment 4B temporal speed scaling to the same training samples improves Signer 6 sentence classification beyond either technique alone.

This is one seed and one validation signer. It is not a claim about statistical significance or about Signer 7.

## 2. Design and implementation

Design review: `docs/combined-augmentation-design-review.md`. Verdict: no data-integrity blocker. The existing training wrapper already composes the two transforms, so no new augmentation was added.

On each training sample, in this order:

1. Copy the source arrays.
2. Spatial jitter (`σ = 0.01`, clipped to `±0.03`) with seed `(42 + idx * 7919 + epoch * 104729) % (2**31 - 1)`.
3. Temporal nearest-neighbour resampling with an independent seed `(42 + idx * 1299709 + epoch * 15485863 + 17) % (2**31 - 1)` and speed factor in `[0.90, 1.10]`.

Spatial runs first so each original frame is jittered once, and temporal resampling then copies whole frames. Endpoints stay pinned, order stays chronological, and indicator channels stay attached to the same frame. Validation is the raw Signer 6 dataset. Both flags still default to off. Spatial-only and temporal-only paths are unchanged.

## 3. Dataset splits

| Split | Signers | Usable samples | Role in this run |
|---|---|---:|---|
| Train | 1–5 | 298 | Both augmentations applied in memory |
| Validation | 6 | 61 (61 active classes) | Unaugmented. Checkpoint selection and the reported metrics |
| Test | 7 | not read | Not opened |

Preflight counted signer ids `{1,2,3,4,5}` on train (57 + 63 + 60 + 58 + 60) and `{6}` on validation. The evaluation script refused any signer id other than `6`.

## 4. Configuration

Non-augmentation settings match the saved Experiment 4B config: seed 42, input 229, hidden 128, 1 bidirectional layer, dropout 0.4, mean pooling, batch 16, AdamW learning rate 0.001, weight decay 0.0001, 100 epochs, patience 10, gradient clip 1.0, minimum frames 10, `label_key=sentence_text`, suitability filter on, device CPU.

The only intentional differences from Experiment 4B are:

- `augmentation_enabled`: `False` → `True`
- `augmentation_sigma`: `0.005` (unused while spatial was off) → `0.01`
- `checkpoint_dir`: `models/checkpoints/exp4c_combined_augmentation`

`augmentation_clip_sigma` stays `3.0`, so the absolute clip is `±0.03`. Temporal range stays `[0.90, 1.10]`.

Command:

```powershell
backend\.venv\Scripts\python.exe scripts/train_gru.py `
  --epochs 100 --batch-size 16 --lr 0.001 --weight-decay 0.0001 `
  --hidden-dim 128 --num-layers 1 --dropout 0.4 --pooling-strategy mean `
  --patience 10 --seed 42 --device cpu `
  --data-dir data/processed/isl_csltr_tensors_v2 `
  --checkpoint-dir models/checkpoints/exp4c_combined_augmentation `
  --model-name best_gru_model.pt `
  --augment-spatial --augment-sigma 0.01 --augment-clip-sigma 3.0 `
  --augment-temporal --temporal-min-speed 0.90 --temporal-max-speed 1.10
```

Startup log:

- `[AUGMENTATION] Spatial jitter active on training split: sigma=0.01, clip=+/-3.0*sigma`
- `[AUGMENTATION] Temporal speed scaling active on training split: range=[0.9, 1.1], min_frames=10`
- Training samples 298, validation samples 61, 71 classes

## 5. Test results

Executed with `backend\.venv\Scripts\python.exe`:

- Focused combined suite `backend/tests/test_combined_augmentation.py`: **18 passed, 0 failed, 0 skipped** in 4.81s.
- Offline ML / preprocessing / augmentation suite (those 18 tests plus the six existing offline files): **161 passed, 0 failed, 0 skipped** in 13.51s.
  - `test_combined_augmentation.py`: 18
  - `test_temporal_augmentation.py`: 44
  - `test_data_augmentation.py`: 21
  - `test_ml_components.py`: 11
  - `test_pooling_strategies.py`: 11
  - `test_attention_pooling.py`: 12
  - `test_preprocessing.py`: 44

Not executed, and not counted as passed:

- `backend/tests/test_archive_downloader.py` (10 tests, network-dependent)
- `backend/tests/test_health.py` (4 tests)

`py_compile` passed for the new Python files.

## 6. Training

Checkpoint selection is the same rule as Experiments 3A, 4A, and 4B: the best validation 71-class macro-F1, first strict improvement kept.

- Best epoch: **39**
- Early stopping: halted at epoch **49** after 10 epochs without a macro-F1 improvement
- Duration: **375.28 seconds**
- At epoch 39: train loss 1.4059, train accuracy 70.47%, validation loss **2.2811**, validation accuracy **52.46%**, validation macro-F1 **0.3826**
- At epoch 49 (not the selected checkpoint): train loss 0.7985, train accuracy 83.89%, validation loss 2.147, validation accuracy 49.18%, validation macro-F1 0.3498

Saved under `models/checkpoints/exp4c_combined_augmentation/`: `best_gru_model.pt` (epoch 39 weights, config, and `best_val_metrics`), `label_mapping.json`, `training_config.json`, `training_history.json`.

## 7. Best-checkpoint validation (Signer 6)

`scripts/evaluate_exp4c_validation.py --duration-sec 375.28` reloaded `best_gru_model.pt` and reproduced the checkpoint metrics:

| Check | Checkpoint | Reloaded | Result |
|---|---:|---:|---|
| Validation loss | 2.2811 | 2.2811 | Pass |
| Accuracy | 0.5246 | 0.5246 | Pass |
| Macro-F1 | 0.3826 | 0.3826 | Pass |

- Accuracy: **52.46% (32 / 61)**
- Global 71-class macro-F1: **0.3826**
- Active-class macro-F1 (61 classes): **0.4454**
- Macro precision: **0.3549**
- Macro recall: **0.4507**
- Validation loss: **2.2811**
- Unique predicted classes: **41 / 71**
- Misclassified validation clips: **29**

The confusion matrix and per-class metrics are in `reports/combined_augmentation_results.json`. These figures are the epoch-39 checkpoint, not epoch 49.

## 8. Comparison

All four columns are best-checkpoint metrics. Final-epoch rows are not mixed in.

| Metric | Exp 3A | Exp 4A | Exp 4B | Exp 4C |
|---|---:|---:|---:|---:|
| Accuracy | 52.46% (32/61) | 52.46% (32/61) | 54.10% (33/61) | 52.46% (32/61) |
| Global macro-F1 | 0.3826 | 0.3850 | 0.3920 | 0.3826 |
| Active macro-F1 | 0.4454 | 0.4481 | 0.4563 | 0.4454 |
| Macro precision | 0.3549 | 0.3596 | 0.3620 | 0.3549 |
| Macro recall | 0.4507 | 0.4507 | 0.4648 | 0.4507 |
| Validation loss | 2.2791 | 2.2795 | 2.1377 | 2.2811 |
| Unique predicted classes | 41 | 41 | 41 | 41 |
| Best epoch | 39 | 39 | 44 | 39 |
| Training duration | 328.99s | 284.36s | 366.54s | 375.28s |

Deltas for 4C minus each reference:

| Versus | Accuracy | Correct samples | Macro-F1 | Active F1 | Precision | Recall | Val loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3A | 0.00 pp | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0020 |
| 4A | 0.00 pp | 0 | −0.0024 | −0.0027 | −0.0047 | 0.0000 | +0.0016 |
| 4B | −1.64 pp | −1 | −0.0094 | −0.0109 | −0.0071 | −0.0141 | +0.1434 |

### Prediction changes

- Versus Experiment 3A: **0** of 61 predictions changed. The selected 4C model assigns the same class as 3A on every validation clip.
- Versus Experiment 4A: **1** change, and it is wrong-to-wrong. `truth_3` (`tell me truth`) moves from `do not make me angry` to `i am suffering from fever`. Correct count stays 32.
- Versus Experiment 4B: **10** changes (2 wrong-to-right, 3 right-to-wrong, 5 wrong-to-wrong), net **−1** correct sample.
  - Wrong → right relative to 4B: `congratulations_4`, `difference_4` (these were the two 4B regressions).
  - Right → wrong relative to 4B: `cold_4`, `outside_3`, `room_3` (these were the three 4B gains).

Top predicted class remains `you can do it` with 5 predictions.

## 9. Interpretation

The two augmentations do not look complementary on this seed. Stacking `σ = 0.01` jitter on top of `±10%` speed scaling removed the only net gain Experiment 4B had: Signer 6 accuracy goes back from 33/61 to 32/61, and every discrete prediction matches the unaugmented Experiment 3A checkpoint. Macro-F1, active F1, precision, and recall match 3A exactly. Validation loss is 0.002 higher than 3A.

Against spatial jitter alone, accuracy is tied and macro-F1 is slightly lower. One clip changes label and both labels are wrong, so that difference is not an accuracy result.

One validation sample is 1.64 percentage points. The entire 4B-versus-4C accuracy gap is that one sample. With `N = 61` and one seed, that is the resolution of the split, not evidence of a stable interaction.

Overfitting is still present. By epoch 49, training accuracy is 83.89% while validation accuracy is 49.18% and validation macro-F1 is 0.3498, below the epoch-39 checkpoint. The lower final-epoch loss (2.147 versus 2.2811) was not used for model selection.

## 10. Limitations

1. Signer 6 has 61 samples. A one-sample change is the smallest accuracy step the split can show.
2. One seed (42). No variance estimate and no significance test.
3. Signer 7 was not evaluated. This run says nothing about the held-out signer.
4. Experiment 4A and 4B durations in the table are the previously recorded wall-clock figures. The 4C duration, 375.28s, is the printed training duration for this run.
5. Identical argmax predictions can still hide small logit differences. Here the loss gap versus 3A is 0.002, in the worse direction.

## 11. Recommendation

**DO NOT RETAIN** the combined spatial-plus-temporal setting.

It did not improve on Experiment 3A, it was slightly worse than Experiment 4A on macro-F1, and it was worse than Experiment 4B on every reported validation metric. The implementation itself did not show a data-integrity failure: source tensors stay immutable, validation stays clean, and Signer 7 stays unread. That safety does not make the stacked recipe worth keeping.

Leave both augmentations **disabled by default**. Do not enable either augmentation globally from this run.
