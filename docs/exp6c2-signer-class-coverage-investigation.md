# Experiment 6C.2 - Signer and Class Coverage Investigation

**Status:** Read-only metadata and saved-aggregate investigation

## Executive findings

- The usable training inventory is **298 clips, 26,775 frames, and 71 exact sentence classes** from Signers 1-5.
- Clip counts are close across signers, but frame contributions differ more because sequence durations vary; Signer 2 supplies the smallest frame share and Signer 5 the largest.
- Class support is incomplete for some labels: two classes have one signer, six have two, and nine have three. Forty-one classes have one clip from each of all five signers.
- Every observed signer-class cell contains at most one clip. Thus class coverage is directly limited by signer coverage, and within-signer style/session variation cannot be estimated.
- Signer 6 validation has 61 usable clips over 61 classes; no validation class is absent from training, while 10 training classes have no validation support.
- Corrected Experiment 6B shows a descriptive performance range across held-out Signers 1-5. The lowest fold has two held-out classes absent from its development vocabulary, but another low-performing fold has complete class vocabulary; coverage alone does not explain the outcomes.

**Conclusion:** Clip-count signer imbalance is small, but temporal exposure is uneven and class-by-signer support is incomplete. Five training signers are not enough to establish general cross-signer reliability. These are descriptive findings, not proof that imbalance caused low performance.

## Scope, definitions, and safeguards

Only metadata from the explicit `train` and `validation` directories was read. The saved corrected Experiment 6B JSON was used only for protocol and aggregate fold fields; no prediction arrays were opened or recomputed. No feature tensors, models, or checkpoints were loaded, and no training or inference was performed. Validation labels were used only to measure coverage, not to tune a model.

A usable training clip follows the existing dataset loader's `qc_pass`, `suitability_for_training`, minimum-frame, and nonempty-label filters; the frame threshold is 10. Usable validation metadata follows `qc_pass`, verified-signer, minimum-frame, and nonempty-label filters. Frame counts here use `frames_extracted` metadata. Labels are exact `sentence_text.strip()` strings; the existing encoder does not case-normalize them. QC duration bounds are 30-160 frames inclusive.

Sources: [dataset loader](../backend/app/ml/dataset.py#L79), [label encoder](../backend/app/ml/labels.py#L20), [preprocessing duration bounds](../scripts/preprocess_isl_csltr.py#L63), [QC duration check](../scripts/preprocess_isl_csltr.py#L574), and [corrected Experiment 6B results](../reports/exp6b_corrected_loso_results.json).

## Signer distribution and QC exclusions

The clip share and frame share use the usable training set as their respective denominators. Sequence-length quartiles use linear interpolation over metadata frame counts.

| Signer | Raw metadata clips | Usable clips | Clip share | Total frames | Frame share | Length min | P25 | Median | Mean | P75 | Max | Classes covered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61 | 57 | 19.1% | 4,399 | 16.4% | 50 | 75 | 75 | 77.18 | 75 | 150 | 57 |
| 2 | 70 | 63 | 21.1% | 3,849 | 14.4% | 50 | 50 | 50 | 61.10 | 75 | 125 | 63 |
| 3 | 62 | 60 | 20.1% | 6,156 | 23.0% | 54 | 89 | 100 | 102.60 | 117.25 | 149 | 60 |
| 4 | 58 | 58 | 19.5% | 5,733 | 21.4% | 51 | 78.25 | 95.50 | 98.84 | 112.50 | 160 | 58 |
| 5 | 66 | 60 | 20.1% | 6,638 | 24.8% | 69 | 94.75 | 107 | 110.63 | 122 | 158 | 60 |

Clip counts range from 57 to 63 (max/min 1.11), whereas frame shares range from 14.4% to 24.8%. The latter reflects differing durations and is not by itself evidence of a training bug or a causal signer effect. The training dataset samples clips, not individual frames, as examples.

| Signer | Raw clips | QC pass | QC excluded | Short (<30 frames) | Long (>160 frames) | Usable |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 61 | 57 | 4 | 4 | 0 | 57 |
| 2 | 70 | 63 | 7 | 6 | 1 | 63 |
| 3 | 62 | 60 | 2 | 0 | 2 | 60 |
| 4 | 58 | 58 | 0 | 0 | 0 | 58 |
| 5 | 66 | 60 | 6 | 0 | 6 | 60 |

Across Signers 1-5, 317 metadata records yielded 298 usable clips. All 19 QC exclusions were duration-bound failures under the existing 30-160-frame rule; no other QC-failure category was present in the metadata. These exclusions are part of the observed data-selection process.

## Class coverage and signer-by-class matrix

Training contains 71 exact label strings and 298 clips (4.20 clips/class on average; median 5). A class is called balanced here only when all five signers are represented and the maximum-minus-minimum signer clip count is at most one. This operational definition does not imply equal signing-style diversity.

The table is the full class-by-signer matrix (transpose orientation: class rows, signer columns), with per-class totals and validation support.

| Sentence class | S1 | S2 | S3 | S4 | S5 | Train clips | Train signers | Validation clips | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| He is going into the room | 0 | 1 | 1 | 0 | 0 | 2 | 2 | 1 | limited (2 signers) |
| This place is beautiful | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| are you free today | 1 | 0 | 1 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| are you hiding something | 0 | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 1 signer |
| can i help you | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| comb your hair | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| congratulations | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| do me a favour | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| do not abuse him | 1 | 1 | 1 | 0 | 0 | 3 | 3 | 1 | limited (3 signers) |
| do not be stubborn | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| do not hurt me | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| do not make me angry | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| do not take it to the heart | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| do not worry | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| do you need something | 1 | 1 | 0 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| go and sleep | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| had your food | 0 | 1 | 1 | 0 | 0 | 2 | 2 | 1 | limited (2 signers) |
| he came by train | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| he is on the way | 0 | 0 | 1 | 0 | 1 | 2 | 2 | 1 | limited (2 signers) |
| he she is my friend | 1 | 1 | 0 | 0 | 1 | 3 | 3 | 1 | limited (3 signers) |
| how are things | 1 | 0 | 0 | 0 | 1 | 2 | 2 | 0 | limited (2 signers) |
| how can i trust you | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| how dare you | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am afraid of that | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am crying | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am feeling bored | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am feeling cold | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am fine. thank you sir | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am in dilemma what to do | 1 | 1 | 0 | 1 | 0 | 3 | 3 | 0 | limited (3 signers) |
| i am sitting in the class | 1 | 1 | 1 | 1 | 0 | 4 | 4 | 0 | 4 of 5 signers |
| i am so sorry to hear that | 0 | 0 | 1 | 1 | 0 | 2 | 2 | 1 | limited (2 signers) |
| i am suffering from fever | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am tired | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i am very happy | 1 | 1 | 1 | 0 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| i do not agree | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i do not like it | 1 | 0 | 1 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| i do not mean it | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i enjoyed a lot | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i got hurt | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i like you i love you | 0 | 1 | 0 | 0 | 1 | 2 | 2 | 0 | limited (2 signers) |
| i promise | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| i somehow got to know about it | 1 | 0 | 1 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| i was stopped by some one | 0 | 1 | 0 | 1 | 1 | 3 | 3 | 0 | limited (3 signers) |
| it does not make any difference to me | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| let him take time | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| pour some more water into the glass | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| prepare the bed | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| serve the food | 1 | 1 | 1 | 1 | 0 | 4 | 4 | 1 | 4 of 5 signers |
| shall we go outside | 0 | 1 | 0 | 1 | 1 | 3 | 3 | 1 | limited (3 signers) |
| speak softly | 0 | 1 | 1 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| take care of yourself | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| tell me truth | 1 | 1 | 1 | 0 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| try to understand | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| turn on light turn off light | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| we are all with you | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 0 | all 5; balanced |
| wear the shirt | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| what did you tell him | 1 | 1 | 0 | 0 | 1 | 3 | 3 | 1 | limited (3 signers) |
| what do you want to become | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| what happened | 0 | 1 | 0 | 1 | 1 | 3 | 3 | 1 | limited (3 signers) |
| what have you planned for your career | 0 | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 1 signer |
| when will the train leave | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| which collegeschool are you from | 1 | 1 | 1 | 1 | 0 | 4 | 4 | 0 | 4 of 5 signers |
| why are you angry | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| why are you crying | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| why are you disappointed | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| you are bad | 0 | 0 | 1 | 1 | 1 | 3 | 3 | 1 | limited (3 signers) |
| you are good | 1 | 0 | 1 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| you are welcome | 0 | 1 | 1 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |
| you can do it | 1 | 1 | 1 | 1 | 1 | 5 | 5 | 1 | all 5; balanced |
| you do anything, i do not care | 1 | 1 | 1 | 0 | 0 | 3 | 3 | 0 | limited (3 signers) |
| you need a medicine, take this one | 0 | 1 | 1 | 1 | 1 | 4 | 4 | 1 | 4 of 5 signers |

Class-count histogram (number of classes by training-clip count): 1 clip(s): 2, 2 clip(s): 6, 3 clip(s): 9, 4 clip(s): 13, 5 clip(s): 41.
Distinct-signer histogram: 1 signer(s): 2 class(es), 2 signer(s): 6 class(es), 3 signer(s): 9 class(es), 4 signer(s): 13 class(es), 5 signer(s): 41 class(es).

There are 298 observed cells and 57 missing cells in the 355-cell matrix. The 2 one-signer classes are: `are you hiding something`, `what have you planned for your career`. The two single-signer classes are both represented only by Signer 2. 41 classes meet the defined all-five balanced criterion. No signer contributes more than one clip to any exact class.

## Signer-class interaction

| Signer | Usable clips | Distinct classes | Classes absent for signer | Matrix row total |
|---|---:|---:|---:|---:|
| 1 | 57 | 57 | 14 | 57 |
| 2 | 63 | 63 | 8 | 63 |
| 3 | 60 | 60 | 11 | 60 |
| 4 | 58 | 58 | 13 | 58 |
| 5 | 60 | 60 | 11 | 60 |

Signer counts are relatively even, and each represented class cell is one clip. The main interaction is therefore missing coverage rather than repeated clips from a dominant signer: some classes are absent for one or more signers, and Signer 2 uniquely supplies two classes. Equal clip counts do not measure variation in signing style, session, or within-signer repeatability.

## Signer 6 validation coverage

Validation metadata contains 66 records, of which 61 pass the existing filters. It covers 61 classes, with 0 labels absent from training and 10 training labels absent from validation. These are coverage counts only; no validation scores were used.

Validation classes absent from training: None.

Training classes absent from validation: `are you hiding something`, `how are things`, `i am in dilemma what to do`, `i am sitting in the class`, `i like you i love you`, `i was stopped by some one`, `we are all with you`, `what have you planned for your career`, `which collegeschool are you from`, `you do anything, i do not care`.

All validation classes have one usable clip in the metadata. Lack of validation support for a training class is not the same as lack of training support: the absent-validation list includes classes that are present in training, including the two Signer-2-only labels.

Validation QC exclusions:

| Signer | Raw metadata clips | QC pass | QC excluded | Short (<30 frames) | Long (>160 frames) | Usable |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 66 | 61 | 5 | 0 | 5 | 61 |

## Corrected Experiment 6B fold comparison

This section uses only saved corrected-6B protocol and aggregate fields. Metrics are not recomputed from predictions. Each outer-fold aggregate sums five seed runs; `unique clips` comes from permitted training metadata, while evaluation-slot denominators count one clip again for each seed. Seed mean and sample SD are shown separately from pooled accuracy.

| Fold / held-out signer | Development classes | Dev support histogram (signers: classes) | Held-out unique clips / classes | Shared / unseen unique clips | Evaluation slots full/shared/unseen | Full accuracy mean +/- SD; pooled | Shared accuracy mean +/- SD; pooled | Shared active macro-F1 mean +/- SD |
|---|---:|---|---:|---:|---|---|---|---|
| 1 / 1 | 71/71 | 0:0, 1:3, 2:10, 3:14, 4:44 | 57 / 57 | 57 / 0 | 285/285/0 | 10.88% +/- 3.37%; 31/285 = 10.88% | 10.88% +/- 3.37%; 31/285 = 10.88% | 7.51% +/- 2.80% |
| 2 / 2 | 69/71 | 0:2, 1:3, 2:11, 3:10, 4:45 | 63 / 63 | 61 / 2 | 315/305/10 | 9.21% +/- 1.33%; 29/315 = 9.21% | 9.51% +/- 1.37%; 29/305 = 9.51% | 5.96% +/- 1.19% |
| 3 / 3 | 71/71 | 0:0, 1:6, 2:5, 3:18, 4:42 | 60 / 60 | 60 / 0 | 300/300/0 | 23.00% +/- 9.67%; 69/300 = 23.00% | 23.00% +/- 9.67%; 69/300 = 23.00% | 16.59% +/- 9.88% |
| 4 / 4 | 71/71 | 0:0, 1:3, 2:10, 3:15, 4:43 | 58 / 58 | 58 / 0 | 290/290/0 | 24.48% +/- 5.37%; 71/290 = 24.48% | 24.48% +/- 5.37%; 71/290 = 24.48% | 17.63% +/- 4.85% |
| 5 / 5 | 71/71 | 0:0, 1:5, 2:9, 3:13, 4:44 | 60 / 60 | 60 / 0 | 300/300/0 | 16.67% +/- 5.27%; 50/300 = 16.67% | 16.67% +/- 5.27%; 50/300 = 16.67% | 11.41% +/- 3.78% |

Fold 2 (Signer 2) has two held-out classes absent from its four-signer development set; its two unseen unique clips account for ten unseen evaluation slots across five seeds. Fold 2 is the lowest-performing fold, which is consistent with a possible coverage contribution but does not establish one. Fold 1 is also low-performing despite all 71 classes being present in development. Folds 3 and 4 have complete development vocabulary and higher scores, while Fold 5 has complete vocabulary and intermediate performance. The five-fold pattern is not a causal or statistically reliable test of coverage effects.

## Scientific interpretation and limitations

- **Signer clip imbalance:** small in usable clip counts (57-63), so the data are not dominated by one signer by clip count.
- **Temporal exposure imbalance:** meaningful in total frames (frame shares 14.4%-24.8%); clip-count balance does not equal frame-count balance.
- **Class imbalance:** present as uneven support (one to five clips/class), though 41/71 classes have five clips and the mean is about 4.2.
- **Class diversity across signers:** incomplete for 30/71 classes; 17 have at most three signers, and two have only one.
- **Cross-signer sufficiency:** limited. Five training signers support a descriptive nested LOSO estimate but not a stable claim about the broader signer population.
- **Data collection limitation:** there is at most one usable clip in each signer-class cell, preventing estimation of within-signer repeatability or style diversity.
- **QC selection:** duration-bound failures remove 19 training records and five validation records; excluded clips may not be exchangeable with retained clips.
- **Confounding:** outer-fold scores combine signer identity, class coverage, sequence length, and seed variation; no causal attribution is possible.

## Evidence-backed recommendations and next experiment

1. Collect more independent signers and distribute each target sentence across signers. Prioritize the two single-signer and six two-signer classes.
2. Collect repeated clips across sessions for each signer-class pair. This is necessary to separate signer variation from within-signer and session variation.
3. Monitor both clip shares and frame shares during collection and training. Do not automatically rebalance or exclude signers based only on these descriptive totals.
4. **Recommended next experiment:** after coverage expansion, pre-register a coverage-controlled nested cross-signer comparison. Require at least four independent signers per target class and repeated clips where feasible; compare the current collection protocol with the expanded cohort under identical folds, seeds, and epoch selection. Keep the validation signer out of tuning and reserve new signers for external confirmation.

## Limitations and access record

This was a metadata-only inventory and aggregate-results review. It did not load landmark arrays, labels from any other partition, predictions, checkpoints, or models; it did not train or run inference. Signer 7 and the prohibited partition were not accessed. Existing Experiment 6B aggregates are system-level descriptive results, not independent samples of new signers. The class matrix measures count coverage, not signing-style diversity.

Machine-readable counts and verification flags: [JSON report](../reports/exp6c2_signer_class_coverage.json).
