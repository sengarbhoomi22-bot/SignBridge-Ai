# SignBridge AI — Experiment 5B: Multi-Seed Robustness Evaluation

**Reference:** Experiment 4B seed 42 (existing checkpoint, read-only)  
**New runs:** seeds 7, 21, 123, 2026 (Experiment 4B configuration)  
**Validation:** Signer 6 only (61 samples, 61 active classes)  
**Signer 7 (test):** not accessed, not loaded, not evaluated  
**Machine-readable results:** `reports/exp5b_multi_seed_results.json`

---

## 1. Experimental configuration and seed list

- Model: 1-layer bidirectional GRU, hidden 128, mean pooling, dropout 0.4.
- Optimizer: AdamW, lr=0.001, weight decay=0.0001, batch size 16, max epochs 100, patience 10, gradient clip 1.0.
- Loss: unweighted CrossEntropyLoss. Checkpoint selection: validation global 71-class macro-F1 (first strict improvement).
- Temporal speed scaling enabled, range [0.90, 1.10]. Spatial augmentation disabled. No interpolation or frame reversal.
- Minimum sequence length 10. Same processed tensor dataset and filtering as Experiment 4B.
- New run configs were verified identical to the Experiment 4B config except `seed` and `checkpoint_dir`.
- Seeds evaluated: **42 (existing reference), 7, 21, 123, 2026**. Only seeds 7, 21, 123, 2026 were newly trained.

### Randomness control
- Python random: random.seed(seed) in set_seed
- NumPy random: np.random.seed(seed) in set_seed
- PyTorch CPU: torch.manual_seed(seed) in set_seed
- PyTorch CUDA: torch.cuda.manual_seed_all + cudnn deterministic flags when CUDA is available (not used; device=cpu)
- DataLoader shuffling: train DataLoader shuffle=True uses global torch RNG seeded by torch.manual_seed(seed); validation shuffle=False
- Augmentation sampling: temporal speed scaling uses deterministic per-sample/per-epoch seeds derived from base_seed=config.seed; independent of worker ordering
- Model initialization: model is constructed after set_seed(seed) and before training; PyTorch initializer draws come from the seeded global torch RNG
- Limitation: PYTHONHASHSEED is assigned inside the running process after interpreter start, so it does not change the current process hash seed; code paths rely on sorted file discovery and seeded torch/NumPy generators. torch.use_deterministic_algorithms is not enabled; device is CPU with num_workers=0.

## 2. Data isolation confirmation
- Training: Signers 1-5 (existing processed tensors; 298 usable samples).
- Validation: Signer 6 (61 usable samples, 61 active classes).
- Test: Signer 7 — not accessed, not loaded, not evaluated.
- Validation signer IDs observed: `6`.
- No original tensor or existing checkpoint was modified. Each new run wrote to its own `models/checkpoints/exp5b_seed<seed>/` directory.

## 3. Per-seed metrics (best checkpoint, Signer 6)

| Seed | Best epoch | Stopping epoch | Duration (s) | Val loss | Accuracy | Correct / 61 | Global macro-F1 | Active macro-F1 | Macro precision | Macro recall | Unique predicted classes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 44 | 54 | 366.54 | 2.1377 | 54.10% | 33 / 61 | 0.3920 | 0.4563 | 0.3620 | 0.4648 | 41 |
| 7 | 25 | 35 | 164.01 | 2.8759 | 39.34% | 24 / 61 | 0.2700 | 0.3142 | 0.2457 | 0.3380 | 34 |
| 21 | 70 | 80 | 375.02 | 2.2108 | 55.74% | 34 / 61 | 0.4049 | 0.4713 | 0.3781 | 0.4789 | 38 |
| 123 | 53 | 63 | 297.23 | 2.1724 | 55.74% | 34 / 61 | 0.4272 | 0.4973 | 0.4089 | 0.4789 | 42 |
| 2026 | 50 | 60 | 282.28 | 2.1319 | 52.46% | 32 / 61 | 0.3836 | 0.4465 | 0.3585 | 0.4507 | 39 |

Every seed's recomputed metrics matched the metrics saved inside its checkpoint. Seed 42 also matched the existing Experiment 4B artifact.

## 4. Aggregate metrics

| Group | Accuracy | Global macro-F1 | Active macro-F1 | Validation loss |
|---|---|---|---|---|
| Five seeds (42, 7, 21, 123, 2026) | 51.48% ± 6.92% (min 39.34%, max 55.74%) | 0.3755 ± 0.0612 (min 0.2700, max 0.4272) | 0.4371 ± 0.0713 (min 0.3142, max 0.4973) | 2.3057 ± 0.3203 (min 2.1319, max 2.8759) |
| Four new seeds (7, 21, 123, 2026) | 50.82% ± 7.81% (min 39.34%, max 55.74%) | 0.3714 ± 0.0699 (min 0.2700, max 0.4272) | 0.4323 ± 0.0814 (min 0.3142, max 0.4973) | 2.3478 ± 0.3536 (min 2.1319, max 2.8759) |
| Seed 42 reference | 54.10% | 0.3920 | 0.4563 | 2.1377 |
| Exp 3A control (single seed 42) | 52.46% | 0.3826 | 0.4454 | 2.2791 |

Standard deviations are sample standard deviations (n−1). The validation set has only 61 samples, so one sample changes accuracy by about 1.64 percentage points. Standard deviation across seeds describes seed sensitivity on Signer 6 only; it is not generalization across unseen signers.

## 5. Comparison against Experiment 3A and Experiment 4B seed 42

- Seeds exceeding the single-seed 3A control on accuracy: **3 of 5**.
- Seeds exceeding 3A on global macro-F1: **4 of 5**; on both: **3 of 5**.
- Experiment 3A has only a seed-42 result, so this is not a matched multi-seed comparison.

| Seed | Accuracy delta vs 3A (pp) | Correct sample delta | Macro-F1 delta | Active-F1 delta | Loss delta |
|---:|---:|---:|---:|---:|---:|
| 42 | +1.64 | +1 | +0.0094 | +0.0109 | -0.1414 |
| 7 | -13.12 | -8 | -0.1126 | -0.1312 | +0.5968 |
| 21 | +3.28 | +2 | +0.0223 | +0.0259 | -0.0683 |
| 123 | +3.28 | +2 | +0.0446 | +0.0519 | -0.1067 |
| 2026 | +0.00 | +0 | +0.0010 | +0.0011 | -0.1472 |

- Seed 42 ranks **3 of 5** on accuracy and **3 of 5** on macro-F1.
- Seed 42 minus five-seed mean: accuracy +2.62 pp, macro-F1 +0.0165.

## 6. Prediction stability analysis

- Correct in every seed: **16**.
- Correct in at least one seed: **44**.
- Wrong in every seed: **17**.
- Samples whose predicted class changes across seeds: **44**.
- Samples whose correctness changes across seeds: **28**.
- Samples with identical predicted class in all five seeds: **17**.
- Mean per-sample majority prediction agreement: **0.7049**; mean pairwise prediction agreement: **0.5328**.

### Pairwise prediction agreement (fraction of 61 samples with same predicted class)

| Seed | 42 | 7 | 21 | 123 | 2026 |
|---:|---:|---:|---:|---:|---:|
| 42 | 1.0000 | 0.5246 | 0.5738 | 0.6393 | 0.6557 |
| 7 | 0.5246 | 1.0000 | 0.3934 | 0.4918 | 0.4262 |
| 21 | 0.5738 | 0.3934 | 1.0000 | 0.5410 | 0.5082 |
| 123 | 0.6393 | 0.4918 | 0.5410 | 1.0000 | 0.5738 |
| 2026 | 0.6557 | 0.4262 | 0.5082 | 0.5738 | 1.0000 |

### Samples whose prediction changes across seeds

| Clip ID | True class | Seed 42 | Seed 7 | Seed 21 | Seed 123 | Seed 2026 | Correct count |
|---|---|---|---|---|---|---|---:|
| `abuse_3` | do not abuse him | why are you crying | do not make me angry | do not abuse him | which collegeschool are you from | which collegeschool are you from | 1 |
| `agree_4` | i do not agree | i am tired | i am tired | it does not make any difference to me | it does not make any difference to me | i am feeling bored | 0 |
| `angry_4` | why are you angry | try to understand | do not make me angry | try to understand | do not make me angry | try to understand | 0 |
| `bad_4` | you are bad | you can do it | you can do it | you are bad | you are bad | you are good | 2 |
| `beautiful_3` | This place is beautiful | i do not mean it | let him take time | i do not mean it | i am fine. thank you sir | This place is beautiful | 1 |
| `become_4` | what do you want to become | i somehow got to know about it | i somehow got to know about it | he is on the way | i somehow got to know about it | i somehow got to know about it | 0 |
| `cold_4` | i am feeling cold | i am feeling cold | i got hurt | i am feeling cold | i am feeling cold | i got hurt | 3 |
| `congratulations_4` | congratulations | you are good | congratulations | you are good | congratulations | you are good | 2 |
| `crying_4` | why are you crying | which collegeschool are you from | it does not make any difference to me | it does not make any difference to me | i promise | serve the food | 0 |
| `dare_4` | how dare you | This place is beautiful | which collegeschool are you from | i do not mean it | it does not make any difference to me | This place is beautiful | 0 |
| `difference_4` | it does not make any difference to me | do not be stubborn | do not be stubborn | it does not make any difference to me | it does not make any difference to me | i do not agree | 2 |
| `disappointed_4` | why are you disappointed | i somehow got to know about it | you can do it | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | 0 |
| `enjoy_2` | i enjoyed a lot | He is going into the room | This place is beautiful | prepare the bed | This place is beautiful | i am feeling bored | 0 |
| `favour_4` | do me a favour | can i help you | can i help you | i promise | can i help you | do me a favour | 1 |
| `fever_4` | i am suffering from fever | i am suffering from fever | i am suffering from fever | tell me truth | i am suffering from fever | i am suffering from fever | 4 |
| `fine_thank_4` | i am fine. thank you sir | This place is beautiful | which collegeschool are you from | it does not make any difference to me | it does not make any difference to me | He is going into the room | 0 |
| `food_3` | had your food | how can i trust you | you can do it | had your food | how can i trust you | how can i trust you | 1 |
| `friend_3` | he she is my friend | we are all with you | i promise | you are welcome | can i help you | do me a favour | 0 |
| `got_hurt_4` | i got hurt | i got hurt | do not hurt me | i got hurt | i got hurt | i got hurt | 4 |
| `happen` | what happened | i am fine. thank you sir | try to understand | it does not make any difference to me | i am fine. thank you sir | i am fine. thank you sir | 0 |
| `hate_it` | i do not like it | try to understand | you can do it | try to understand | i do not like it | i do not like it | 2 |
| `heart_4` | do not take it to the heart | do not take it to the heart | do not take it to the heart | do not be stubborn | do not take it to the heart | do not take it to the heart | 4 |
| `help_4` | can i help you | i promise | i do not mean it | i do not mean it | i promise | i promise | 0 |
| `leave_4` | when will the train leave | i am very happy | i am fine. thank you sir | how dare you | i am very happy | when will the train leave | 1 |
| `mean_4` | i do not mean it | i do not mean it | prepare the bed | i do not mean it | He is going into the room | i do not mean it | 3 |
| `need_something_2` | do you need something | do you need something | do you need something | do you need something | do you need something | it does not make any difference to me | 4 |
| `outside_3` | shall we go outside | shall we go outside | This place is beautiful | shall we go outside | i am sitting in the class | shall we go outside | 3 |
| `pour_4` | pour some more water into the glass | you are welcome | it does not make any difference to me | it does not make any difference to me | i am fine. thank you sir | i am fine. thank you sir | 0 |
| `promise_4` | i promise | i promise | i promise | i do not mean it | i promise | i promise | 4 |
| `room_3` | He is going into the room | He is going into the room | This place is beautiful | He is going into the room | He is going into the room | shall we go outside | 3 |
| `serve_4` | serve the food | i promise | i promise | are you free today | let him take time | i promise | 0 |
| `shirt_4` | wear the shirt | wear the shirt | wear the shirt | wear the shirt | wear the shirt | i am feeling bored | 4 |
| `softly_4` | speak softly | you can do it | you can do it | you are good | he is on the way | you are good | 0 |
| `sorry_hear_4` | i am so sorry to hear that | i am so sorry to hear that | take care of yourself | i am so sorry to hear that | i am so sorry to hear that | i am so sorry to hear that | 4 |
| `stubborn_4` | do not be stubborn | do not be stubborn | do not be stubborn | are you free today | do not be stubborn | do not be stubborn | 4 |
| `take_care_4` | take care of yourself | take care of yourself | you can do it | take care of yourself | take care of yourself | take care of yourself | 4 |
| `tired_4` | i am tired | i am feeling bored | i am feeling bored | i am feeling bored | He is going into the room | i am feeling bored | 0 |
| `train_4` | he came by train | why are you angry | do not make me angry | which collegeschool are you from | why are you angry | which collegeschool are you from | 0 |
| `trust_4` | how can i trust you | how can i trust you | try to understand | it does not make any difference to me | it does not make any difference to me | i do not agree | 1 |
| `truth_3` | tell me truth | do not make me angry | tell me truth | tell me truth | tell me truth | i am suffering from fever | 3 |
| `very_happy_3` | i am very happy | i am very happy | i promise | i am very happy | i am very happy | i am very happy | 4 |
| `way_3` | he is on the way | you can do it | you can do it | he is on the way | you can do it | you can do it | 1 |
| `welcome_4` | you are welcome | you are welcome | he came by train | you are welcome | you are welcome | you are welcome | 4 |
| `worry_3` | do not worry | do not worry | you are good | do not worry | how can i trust you | do not worry | 3 |

## 7. Persistent-error findings (26 clips from Experiment 5A)

- Previous persistent errors: **26**.
- Still wrong in all five seeds: **17**.
- Correct in at least one seed: **9**.
- Wrong in all five seeds but not in the previous 26: **0** (none).
- Distribution of correct-seed count among the 26: `{'0': 17, '1': 6, '2': 2, '3': 1}`.

Persistent-error clips that become correct in at least one seed:

| Clip ID | True class | Correct seeds | Predictions by seed |
|---|---|---:|---|
| `abuse_3` | do not abuse him | 1 | 42: why are you crying; 7: do not make me angry; 21: do not abuse him; 123: which collegeschool are you from; 2026: which collegeschool are you from |
| `bad_4` | you are bad | 2 | 42: you can do it; 7: you can do it; 21: you are bad; 123: you are bad; 2026: you are good |
| `beautiful_3` | This place is beautiful | 1 | 42: i do not mean it; 7: let him take time; 21: i do not mean it; 123: i am fine. thank you sir; 2026: This place is beautiful |
| `favour_4` | do me a favour | 1 | 42: can i help you; 7: can i help you; 21: i promise; 123: can i help you; 2026: do me a favour |
| `food_3` | had your food | 1 | 42: how can i trust you; 7: you can do it; 21: had your food; 123: how can i trust you; 2026: how can i trust you |
| `hate_it` | i do not like it | 2 | 42: try to understand; 7: you can do it; 21: try to understand; 123: i do not like it; 2026: i do not like it |
| `leave_4` | when will the train leave | 1 | 42: i am very happy; 7: i am fine. thank you sir; 21: how dare you; 123: i am very happy; 2026: when will the train leave |
| `truth_3` | tell me truth | 3 | 42: do not make me angry; 7: tell me truth; 21: tell me truth; 123: tell me truth; 2026: i am suffering from fever |
| `way_3` | he is on the way | 1 | 42: you can do it; 7: you can do it; 21: he is on the way; 123: you can do it; 2026: you can do it |

## 8. Scientific interpretation

1. **Does Experiment 4B consistently outperform the earlier mean-pooling control?** No consistent outperformance: 3/5 seeds exceed Experiment 3A on accuracy and 4/5 exceed it on global macro-F1 (3/5 on both). Experiment 3A is a single seed-42 reference, so a matched multi-seed 3A comparison is absent.

2. **How much does performance vary across seeds?** Across five seeds, accuracy range is 39.34%–55.74% (range 16.40 pp, sample std 6.92 pp; one clip = 1.64 pp). Global macro-F1 range is 0.2700–0.4272 (range 0.1572, sample std 0.0612).

3. **Are the same validation samples consistently misclassified?** 17 of 61 clips are wrong in all five seeds; 26 were the previous persistent errors, and 17 of those 26 are still wrong in all five seeds. 16 clips are correct in all five seeds.

4. **Does the seed-42 improvement remain representative?** Seed 42 ranks 3 of 5 on accuracy and 3 of 5 on macro-F1 (accuracy 54.10%, macro-F1 0.3920 vs five-seed mean 51.48% and 0.3755). Seed 42 is not the top seed and sits within the multi-seed spread.

5. **Is temporal speed scaling worth retaining as an optional technique?** Retain temporal speed scaling only as an optional, disabled-by-default technique. The five-seed mean is 51.48% accuracy and 0.3755 macro-F1 vs 3A's single-seed 52.46% and 0.3826. The evidence is inconclusive because seed variation and the lack of a multi-seed 3A control prevent attributing the seed-42 gain to temporal augmentation.

6. **Should we proceed to another model experiment or investigate data/model limitations first?** Investigate data/model limitations first and run a matched multi-seed evaluation of the Experiment 3A control before another model experiment. Do not introduce new augmentation or hyperparameter changes from this result.

## 9. Limitations

- Validation has 61 samples from one signer (Signer 6); one clip changes accuracy by about 1.64 percentage points.
- There are five seeds for Experiment 4B but only one seed (42) for the Experiment 3A control; comparison to 3A is not a matched multi-seed comparison.
- Standard deviation across seeds describes training-seed sensitivity on Signer 6 only. It is not evidence of generalization across unseen signers.
- No statistical significance test was run; five seeds and 61 validation samples are small.
- Confidence values are uncalibrated softmax scores.
- One run per new seed; early stopping is driven by the same validation split used for evaluation, so reported best-checkpoint metrics are optimistic.
- PYTHONHASHSEED is set after interpreter start and torch deterministic algorithms are not enabled; reproducibility is limited to the current CPU, single-worker setup.
- Training durations come from the existing 4B summary for seed 42 and from captured training logs for the new runs.

## 10. Recommendation

Investigate data/model limitations first and run a matched multi-seed evaluation of the Experiment 3A control before another model experiment. Do not introduce new augmentation or hyperparameter changes from this result.

## 11. Execution record and tests

- `scripts/train_gru.py (existing, unmodified) for seeds 7, 21, 123, 2026`
- `scripts/evaluate_exp5b_robustness.py (new evaluation/diagnostic script)`
- Each new checkpoint's saved metrics were independently reproduced on Signer 6 validation.
- JSON was parsed successfully after generation.
- No broad test suite was run; existing training, model, augmentation and dataset code was not modified.
