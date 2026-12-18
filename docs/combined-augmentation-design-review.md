# SignBridge AI — Experiment 4C: Combined Augmentation Design Review

**Document ID:** `docs/combined-augmentation-design-review.md`
**Milestone:** Experiment 4C — Spatial jitter plus temporal speed scaling
**Date:** December 2026
**Status:** APPROVED FOR ONE CONTROLLED RUN (reuse existing composition; no new transform)
**Primary control:** Experiment 3A (`models/checkpoints/exp3_dropout_04/`)
**Spatial reference:** Experiment 4A (`models/checkpoints/exp4a_spatial_jitter/`)
**Temporal reference:** Experiment 4B (`models/checkpoints/exp4b_temporal_speed_scaling/`)
**New checkpoint directory:** `models/checkpoints/exp4c_combined_augmentation/`
**Dataset protection:** Signer 7 (`data/processed/isl_csltr_tensors_v2/test/`) is not opened.

---

## 1. Verdict

No correctness or data-integrity blocker. The training wrapper already applies spatial jitter and temporal speed scaling together, only on the training split, with independent seeds. Experiment 4C reuses that path. It does not add a new augmentation, and it does not change the default-off settings or the Experiment 4A / 4B single-flag behavior.

## 2. How the two augmentations are combined

`AugmentedLandmarkDataset.__getitem__` already does the following when `is_training` is true:

1. Copy `features` and `presence_mask` out of the cached sample.
2. If spatial jitter is enabled, apply `SpatialJitterAugmenter` to that copy.
3. If temporal speed scaling is enabled, apply `TemporalSpeedScaleAugmenter` to the result of step 2.

`train.py` builds both augmenters whenever either flag is on, and sets each `enabled` flag from `TrainingConfig`. Experiment 4C turns both flags on:

- Spatial: `sigma=0.01`, `clip_sigma=3.0` (absolute clip `±0.03`).
- Temporal: speed factor uniform in `[0.90, 1.10]`, `min_frames=10`.

Either flag can stay off. `TrainingConfig.augmentation_enabled` and `TrainingConfig.temporal_augmentation_enabled` both remain `False` by default. The CLI switches are `store_true`.

## 3. Execution order

Spatial jitter runs first. Temporal resampling runs second.

That order is the one already implemented, and it is the appropriate one:

- Jitter is applied once on the original time base. Each source frame receives a single bounded noise draw.
- Temporal resampling then copies whole frames. Repeated frames created by a slower speed stay identical to each other, so the temporal step still does not interpolate coordinates or invent a new observation.
- Missing-landmark zeros and the four indicator channels are decided by the spatial rules on the original frame, then copied with that frame. Indicator alignment cannot drift between the feature tail `[225:229]` and `presence_mask`.

Reversing the order would put independent jitter on duplicated frames and would weaken the whole-frame copy contract. This experiment does not reverse the order.

Single-technique runs are unaffected by order. Spatial-only never calls the temporal augmenter. Temporal-only never calls the spatial augmenter. Those paths stay the Experiment 4A and 4B paths.

## 4. Independent deterministic seeds

The two random streams do not share a NumPy generator and do not consume each other's draws.

- Spatial: `(base_seed + idx * 7919 + epoch * 104729) % (2**31 - 1)`
- Temporal: `(base_seed + idx * 1299709 + epoch * 15485863 + 17) % (2**31 - 1)`

Both depend only on `(base_seed, sample index, epoch)`. DataLoader worker order does not change them. The temporal speed draw does not depend on whether spatial jitter ran first, so a combined sample and a temporal-only sample for the same index and epoch select the same frame indices.

`train.py` calls `set_epoch(epoch)` at the start of each epoch, including epoch 1. `set_seed(42)` still covers Python, NumPy, and PyTorch for the optimizer and shuffle, matching Experiments 3A, 4A, and 4B.

## 5. Source immutability and missing landmarks

The wrapper copies the dataset arrays before either augmenter runs. Each augmenter returns a new array (`np.copy`) and does not write into its input.

Spatial jitter:

- Leaves `[225:229]` unchanged.
- Skips a frame entirely when `m_norm == 0`.
- Leaves a hand or pose slice at its original zeros when that articulator's indicator is 0.
- Clips noise to `± clip_sigma * sigma`.

Temporal resampling:

- Selects monotonic nearest-neighbour indices.
- Pins index 0 and index `T - 1`.
- Copies the whole selected frame, including indicators.
- Does not interpolate, reverse, or shuffle.
- Leaves sequences shorter than `min_frames` at their original length.

Original `.npz` tensors are only read through `ISLLandmarkDataset`.

## 6. Validation and test isolation

`train.py` wraps `train_dataset` only. The validation loader is the raw `ISLLandmarkDataset` for `data/processed/isl_csltr_tensors_v2/validation` (Signer 6). The test directory is never passed to a dataset constructor.

If a caller still builds `AugmentedLandmarkDataset(..., is_training=False)`, `__getitem__` returns a copy and skips both augmenters. If `is_training=True` and any path segment is `test`, the constructor raises `RuntimeError` before any sample is yielded.

Signer 7 files are not listed, loaded, or evaluated.

## 7. Interaction check

| Interaction | Result |
|---|---|
| Spatial noise consumed by the temporal RNG | No. Separate seeds and separate `default_rng` instances. |
| Temporal resampling applied to indicators independently of coordinates | No. Whole-frame index. |
| Jitter on a missing articulator | No. Spatial rules still see the original indicators before resampling. |
| Length change fed into the collator | Already supported. `SequenceBatchCollator` pads variable `T`. |
| Enabling both changes spatial-only or temporal-only seeds | No. Each seed formula is unchanged, and the inactive augmenter is not called. |
| Defaults flipped on for later training | No. Both config defaults and both CLI flags stay off unless set for this run. |

## 8. Risks of stacking both perturbations

The two effects are small individually (`σ=0.01` and `±10%` tempo) but they stack on every training sample, every epoch. Experiment 4A did not gain a net correct validation sample. Experiment 4B gained one net sample on `N=61` and still overfit by the final epoch. Combining them can:

- Move the early-stopping epoch without a real accuracy gain.
- Increase the train/validation gap, because training sequences are both noisier and a different length from the clean validation sequences.
- Make a one-sample swing look like complementarity when it is a single-seed path change.

Those are scientific risks, not data-integrity blockers. The run stays one seed, one new checkpoint directory, and validation macro-F1 checkpointing, same as 3A, 4A, and 4B.

## 9. Fair comparison

| Item | 3A | 4A | 4B | 4C |
|---|---|---|---|---|
| Architecture | 1-layer Bi-GRU, hidden 128, mean pool, dropout 0.4 | same | same | same |
| Optimizer | AdamW `lr=0.001`, `wd=0.0001`, clip 1.0, seed 42 | same | same | same |
| Epochs / patience / batch | 100 / 10 / 16 | same | same | same |
| Train / val | Signers 1–5 / Signer 6 | same | same | same |
| Spatial | off | on, `σ=0.01`, clip `±0.03` | off | on, same as 4A |
| Temporal | off | off | on, `[0.90, 1.10]` | on, same as 4B |
| Checkpoint rule | best validation macro-F1 | same | same | same |

Deltas use those best checkpoints. Final-epoch metrics are reported beside them and are not substituted. No significance claim and no Signer 7 claim follows from this single run.
