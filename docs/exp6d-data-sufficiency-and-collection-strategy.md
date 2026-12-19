# Experiment 6D - Data Sufficiency and Collection Strategy

**Status:** Read-only planning analysis based on saved Experiment 6C.2 results

## Executive summary

**Observed:** The permitted training set has 298 usable recordings across 71 classes and Signers 1-5. Signer clip counts are close (57-63), while frame shares range from 14.4% to 24.8%. Forty-one classes have one recording from each of all five signers; 17 classes have only two or three signers, and two are represented only by Signer 2. Each observed signer-class cell has one usable recording.

**Interpretation:** Clip-count imbalance is not the main observed coverage gap. The stronger limitations are incomplete class-by-signer coverage, one recording per represented cell, uneven frame exposure, and only five independent training signers. These facts do not prove that coverage caused the low corrected-6B performance or that collecting more data will automatically improve it.

**Planning status:** All target numbers and collection priorities below are proposals, not scientifically established thresholds.

## Scope and evidence

This analysis used only the saved [Experiment 6C.2 JSON](../reports/exp6c2_signer_class_coverage.json) and its cited [coverage report](./exp6c2-signer-class-coverage-investigation.md). It did not read raw dataset files, feature arrays, prediction arrays, models, or checkpoints. The [Experiment 6C.1 report](./exp6c1-landmark-representation-investigation.md) found that descriptive input statistics do not isolate predictive contribution. The [corrected Experiment 6B report](./exp6b-corrected-cross-signer-report.md) supplies system-level generalization context, not a causal explanation.

Current-data values are facts reported in 6C.2. Interpretations and collection/evaluation recommendations are labeled separately. Coverage targets are explicitly marked as proposals.

## Current dataset sufficiency

### Signer contributions

| Signer | Usable recordings | Distinct classes | Total frames | Clip share | Frame share |
|---|---:|---:|---:|---:|---:|
| 1 | 57 | 57 | 4,399 | 19.1% | 16.4% |
| 2 | 63 | 63 | 3,849 | 21.1% | 14.4% |
| 3 | 60 | 60 | 6,156 | 20.1% | 23.0% |
| 4 | 58 | 58 | 5,733 | 19.5% | 21.4% |
| 5 | 60 | 60 | 6,638 | 20.1% | 24.8% |

Signer 1 contributes the fewest distinct classes (57); Signer 4 is next (58). Signer 2 has the fewest frames (3,849) despite the most clips, while Signer 5 has the largest frame share. These are inventory differences, not proof of signer dominance in model updates or prediction errors.

### Class support

| Current usable recordings per class | Number of classes | Distinct signer coverage | Number of classes |
|---:|---:|---:|---:|
| 1 | 2 | 1 signer(s) | 2 |
| 2 | 6 | 2 signer(s) | 6 |
| 3 | 9 | 3 signer(s) | 9 |
| 4 | 13 | 4 signer(s) | 13 |
| 5 | 41 | 5 signer(s) | 41 |

The two one-signer classes are `are you hiding something`, `what have you planned for your career`. Both currently have Signer 2 as their only contributor. Six additional classes have two signers and nine have three. Forty-one classes have five signers, one recording each. Across all classes there are 57 unfilled cells in the 5-by-71 signer-class matrix.

### Recording repeats and missing combinations

The saved 6C.2 matrix has a maximum of 1 usable recording per signer-class cell. Thus every currently represented signer-class combination has only one usable take; repeatability within a signer cannot be estimated. A repeat take is useful within-signer evidence, but it does not substitute for a new signer.

The per-class plan below lists every missing current signer ID and the number of additional distinct signer placements needed for each proposed target. These counts are class-cell gaps, not a count of unique people to recruit; a recruited signer can cover many classes.

## Per-class collection-priority plan

**Proposed target definitions:** at least 3 distinct signers (initial floor), at least 4 (preferred target), and all 5 current training signers (aspirational completion target). These are planning targets only; they are not proven scientific thresholds. New signers beyond the current five are still needed for a stronger external evaluation.

| Sentence class | Current recordings | Current signers | Current recordings by signer (S1-S5) | Missing existing signers | Additional signers to >=3 | To >=4 | To all 5 | Proposed priority | Reason |
|---|---:|---:|---|---|---:|---:|---:|---|---|
| He is going into the room | 2 | 2 | S1=0, S2=1, S3=1, S4=0, S5=0 | 1, 4, 5 | 1 | 2 | 3 | P1 - high | Only two training signers are represented; one additional independent signer would reach the proposed three-signer floor. |
| This place is beautiful | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| are you free today | 4 | 4 | S1=1, S2=0, S3=1, S4=1, S5=1 | 2 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| are you hiding something | 1 | 1 | S1=0, S2=1, S3=0, S4=0, S5=0 | 1, 3, 4, 5 | 2 | 3 | 4 | P0 - highest | Only one training signer is represented; recruit at least two additional independent signers for the proposed three-signer floor. |
| can i help you | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| comb your hair | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| congratulations | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| do me a favour | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| do not abuse him | 3 | 3 | S1=1, S2=1, S3=1, S4=0, S5=0 | 4, 5 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| do not be stubborn | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| do not hurt me | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| do not make me angry | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| do not take it to the heart | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| do not worry | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| do you need something | 4 | 4 | S1=1, S2=1, S3=0, S4=1, S5=1 | 3 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| go and sleep | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| had your food | 2 | 2 | S1=0, S2=1, S3=1, S4=0, S5=0 | 1, 4, 5 | 1 | 2 | 3 | P1 - high | Only two training signers are represented; one additional independent signer would reach the proposed three-signer floor. |
| he came by train | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| he is on the way | 2 | 2 | S1=0, S2=0, S3=1, S4=0, S5=1 | 1, 2, 4 | 1 | 2 | 3 | P1 - high | Only two training signers are represented; one additional independent signer would reach the proposed three-signer floor. |
| he she is my friend | 3 | 3 | S1=1, S2=1, S3=0, S4=0, S5=1 | 3, 4 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| how are things | 2 | 2 | S1=1, S2=0, S3=0, S4=0, S5=1 | 2, 3, 4 | 1 | 2 | 3 | P1 - high | Only two training signers are represented; one additional independent signer would reach the proposed three-signer floor. |
| how can i trust you | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| how dare you | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am afraid of that | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am crying | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am feeling bored | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am feeling cold | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am fine. thank you sir | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am in dilemma what to do | 3 | 3 | S1=1, S2=1, S3=0, S4=1, S5=0 | 3, 5 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| i am sitting in the class | 4 | 4 | S1=1, S2=1, S3=1, S4=1, S5=0 | 5 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| i am so sorry to hear that | 2 | 2 | S1=0, S2=0, S3=1, S4=1, S5=0 | 1, 2, 5 | 1 | 2 | 3 | P1 - high | Only two training signers are represented; one additional independent signer would reach the proposed three-signer floor. |
| i am suffering from fever | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am tired | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i am very happy | 4 | 4 | S1=1, S2=1, S3=1, S4=0, S5=1 | 4 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| i do not agree | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i do not like it | 4 | 4 | S1=1, S2=0, S3=1, S4=1, S5=1 | 2 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| i do not mean it | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i enjoyed a lot | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i got hurt | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i like you i love you | 2 | 2 | S1=0, S2=1, S3=0, S4=0, S5=1 | 1, 3, 4 | 1 | 2 | 3 | P1 - high | Only two training signers are represented; one additional independent signer would reach the proposed three-signer floor. |
| i promise | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| i somehow got to know about it | 4 | 4 | S1=1, S2=0, S3=1, S4=1, S5=1 | 2 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| i was stopped by some one | 3 | 3 | S1=0, S2=1, S3=0, S4=1, S5=1 | 1, 3 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| it does not make any difference to me | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| let him take time | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| pour some more water into the glass | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| prepare the bed | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| serve the food | 4 | 4 | S1=1, S2=1, S3=1, S4=1, S5=0 | 5 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| shall we go outside | 3 | 3 | S1=0, S2=1, S3=0, S4=1, S5=1 | 1, 3 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| speak softly | 4 | 4 | S1=0, S2=1, S3=1, S4=1, S5=1 | 1 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| take care of yourself | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| tell me truth | 4 | 4 | S1=1, S2=1, S3=1, S4=0, S5=1 | 4 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| try to understand | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| turn on light turn off light | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| we are all with you | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| wear the shirt | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| what did you tell him | 3 | 3 | S1=1, S2=1, S3=0, S4=0, S5=1 | 3, 4 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| what do you want to become | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| what happened | 3 | 3 | S1=0, S2=1, S3=0, S4=1, S5=1 | 1, 3 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| what have you planned for your career | 1 | 1 | S1=0, S2=1, S3=0, S4=0, S5=0 | 1, 3, 4, 5 | 2 | 3 | 4 | P0 - highest | Only one training signer is represented; recruit at least two additional independent signers for the proposed three-signer floor. |
| when will the train leave | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| which collegeschool are you from | 4 | 4 | S1=1, S2=1, S3=1, S4=1, S5=0 | 5 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| why are you angry | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| why are you crying | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| why are you disappointed | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| you are bad | 3 | 3 | S1=0, S2=0, S3=1, S4=1, S5=1 | 1, 2 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| you are good | 4 | 4 | S1=1, S2=0, S3=1, S4=1, S5=1 | 2 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| you are welcome | 4 | 4 | S1=0, S2=1, S3=1, S4=1, S5=1 | 1 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |
| you can do it | 5 | 5 | S1=1, S2=1, S3=1, S4=1, S5=1 | none | 0 | 0 | 0 | P4 - maintain / repeat | All five existing training signers are represented; prioritize independent repeat takes and new-signer coverage rather than counting a same-signer repeat as new signer diversity. |
| you do anything, i do not care | 3 | 3 | S1=1, S2=1, S3=1, S4=0, S5=0 | 4, 5 | 0 | 1 | 2 | P2 - medium | Three signers meet the proposed initial floor but not the proposed four-signer coverage target. |
| you need a medicine, take this one | 4 | 4 | S1=0, S2=1, S3=1, S4=1, S5=1 | 1 | 0 | 0 | 1 | P3 - coverage completion | Four signers are represented; one missing existing-signer cell remains for the proposed all-five target. |

The priority tiers are proposed collection triage: P0 one-signer classes; P1 two-signer classes; P2 three-signer classes; P3 four-signer classes; P4 maintain/repeat classes already covered by all five. Proposed gap totals are 10 signer-class placements to reach the three-signer floor, 27 to reach four, and 57 to fill all five existing signer cells. A placement is not a unique participant count.

## Corrected Experiment 6B context

The saved corrected-6B aggregates report pooled shared accuracy 250/1480 (0.1689) and pooled full accuracy 250/1490 (0.1678). These are system-level descriptive results and do not show that coverage caused the errors.

The 6C.2 fold summary shows the lowest performance for Signer 2, whose fold had two classes missing from its development vocabulary. Signer 1's fold was also low despite complete development vocabulary. This pattern is insufficient to attribute performance to class coverage alone.

## Proposed recording collection strategy

Every item in this section is a **proposal**, not an observed dataset property or proven performance intervention.

- **PROPOSAL - Signer recruitment and class scheduling:** Recruit new consenting signers beyond Signers 1-5, and collect multiple target classes from each participant using a balanced, randomized schedule. Where feasible, fill missing cells for existing signers as a separate task.
- **PROPOSAL - Capture conditions:** Use a documented baseline camera position, framing, resolution, and frame rate that keeps both hands and upper body visible. Introduce planned lighting and background variation across multiple signers rather than confounding each condition with a single signer.
- **PROPOSAL - Natural signing variation:** Collect independent natural takes with comfortable variation in pace and phrasing, and record take/session context. Avoid prompting artificial exaggeration or treating repeated takes as signer diversity.
- **PROPOSAL - Quality control:** Retain the existing QC baseline for the next collection wave, document every pass/fail reason, verify signer and sentence labels, review hand/pose coverage, and preserve excluded-record counts. Do not silently relax QC to meet quotas.
- **PROPOSAL - Consent and privacy:** Obtain explicit informed consent for capture, storage, research use, and retention; use pseudonymous signer IDs; restrict raw-video access; keep identity keys separate; and provide a documented withdrawal and deletion workflow.
- **PROPOSAL - Metadata and duplicate prevention:** Record canonical class ID and exact label, pseudonymous signer ID, consent attestation, session/take IDs, timestamp, device/camera setup, frame rate, resolution, capture conditions, take order, self-reported pace when feasible, QC metrics/reasons, and file checksum. Check IDs and hashes for exact duplicates and review suspected near-duplicates before assignment.

### Proposed future evaluation design

- **PROPOSED - Development:** use designated development signers, including the current training cohort and additional recruits. Run nested signer-level evaluation and keep all learned preprocessing and selection inside development folds.
- **PROPOSED - Validation:** reserve at least two separate signers for predeclared model selection; collect class coverage before tuning and freeze the pipeline afterward.
- **PROPOSED - External evaluation:** reserve at least five new, completely unseen signers with multiple recordings per target class. Do not use the prohibited existing partition or any signer from development/validation for this external cohort.
- **PROPOSED - Analysis:** report per-signer results and uncertainty over signers. Seeds and clips from one signer do not count as independent signer replications.
- **PROPOSED - Vocabulary:** ensure each target class is represented in development; report any class without training support separately rather than silently treating it as closed-set.

All cohort sizes and recording counts in this design are **proposed planning targets**, not validated minima.

## Proposed data-readiness checklist

| Status | Criterion | Proposed measurable target |
|---|---|---|
| PROPOSED_TARGET | Training signer coverage | At least 3 distinct training signers per class; target 4, with all five existing signers as an aspirational coverage goal. |
| PROPOSED_TARGET | Within-signer replication | At least 2 independent usable takes per signer-class cell where feasible; these do not increase the distinct-signer count. |
| PROPOSED_TARGET | Validation coverage | At least 2 validation signers and 2 usable recordings per target class per signer, with no development/evaluation signer overlap. |
| PROPOSED_TARGET | External evaluation | At least 5 entirely unseen evaluation signers, each covering all target classes with repeated recordings where feasible. |
| PROPOSED_TARGET | Recording quality and provenance | Complete consent and metadata for every clip; pass documented QC or retain an explicit exclusion reason; unique clip/session IDs and duplicate checks. |
| PROPOSED_TARGET | Split isolation and reproducibility | Signer-disjoint, versioned split manifests; frozen class vocabulary; recorded code/config/data-manifest hashes; predeclared selection and reporting rules. |

## Final recommendations

1. **PROPOSAL:** Resolve the two single-signer and six two-signer classes first, while ensuring new signers record across many classes.
2. **PROPOSAL:** Recruit additional independent signers and fill signer-class coverage before adding many repeats to already covered cells.
3. **PROPOSAL:** Collect repeated takes and sessions after signer coverage improves, to measure within-signer and capture-condition variation.
4. **PROPOSAL:** Start the next model experiment only after coverage, consent, QC, duplicate checks, and signer-disjoint split manifests meet the readiness checklist.

### Strengths and limits

- **Observed strengths:** five-signer training inventory; close clip counts; 41 classes covered once by each signer; a complete class-by-signer count matrix and QC summary.
- **Observed limitations:** 17 classes have at most three signers; two have one signer; all represented cells have a single usable recording; Signer 6 validation is one signer with 61 active classes; frame contribution is uneven.
- **Interpretive limit:** signer counts cannot reveal signing-style, dialect, demographic, or within-person variation. The current fold evidence is descriptive and confounded.
- **PROPOSAL before the next model experiment:** agree the coverage plan with ISL experts and data stewards, obtain consent, collect/quality-check the prioritized signer-class cells, freeze signer-disjoint manifests, and meet the proposed readiness criteria. More recordings alone do not guarantee better generalization.

## Scientific limitations and access record

All current statistics were inherited from the saved 6C.2 JSON; no raw metadata was reread for this planning analysis. No landmark arrays, prediction arrays, models, or checkpoints were loaded. No training, inference, or hyperparameter experiment was run. The prohibited partition and Signer 7 were not accessed. Proposed targets are decision aids to make the next collection wave measurable; they must not be presented as empirically established accuracy thresholds.

Machine-readable plan: [Experiment 6D JSON](../reports/exp6d_data_sufficiency_and_collection_strategy.json).
