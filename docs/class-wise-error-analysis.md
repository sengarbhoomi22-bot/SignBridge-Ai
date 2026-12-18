# SignBridge AI — Phase 5.1: Class-wise Error Analysis

**Primary checkpoint:** `models/checkpoints/exp4b_temporal_speed_scaling/best_gru_model.pt`  
**Evaluated split:** Signer 6 validation only (61 samples, 61 active classes)  
**Train metadata used:** Signers 1–5 only  
**Signer 7 (test):** not accessed, not loaded, not evaluated  
**Machine-readable results:** `reports/class_wise_error_analysis.json`

---

## 1. Data sources and split isolation

- Predictions were recomputed deterministically on `data\processed\isl_csltr_tensors_v2\validation` for Experiments 3A, 4A, 4B and 4C checkpoints (loaded read-only).
- Validation signer IDs observed: `6`.
- Train and validation supports come from the existing `reports/class_coverage_summary.json`; only its `train` and `validation` fields were used.
- Existing result artifacts were used for cross-checking, not overwritten: `temporal_speed_scaling_results.json` (4B), `spatial_augmentation_results.json` (4A), `combined_augmentation_results.json` (4C plus 3A aggregate metrics).
- No model was trained. No checkpoint or original tensor was modified. No existing report was overwritten.
- Test partition (Signer 7) was not touched.

## 2. Overall validation metrics (best checkpoints, Signer 6)

| Experiment | Accuracy | Correct / 61 | Global 71-class macro-F1 | Active-class macro-F1 | Macro precision | Macro recall | Validation loss | Unique predicted classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Experiment 3A — Dropout Regularization (primary control) | 52.46% | 32 / 61 | 0.3826 | 0.4454 | 0.3549 | 0.4507 | 2.2791 | 41 |
| Experiment 4A — Spatial Coordinate Jitter (sigma=0.01) | 52.46% | 32 / 61 | 0.3850 | 0.4481 | 0.3596 | 0.4507 | 2.2795 | 41 |
| Experiment 4B — Temporal Speed Scaling ([0.90, 1.10]) | 54.10% | 33 / 61 | 0.3920 | 0.4563 | 0.3620 | 0.4648 | 2.1377 | 41 |
| Experiment 4C — Combined Spatial + Temporal Augmentation | 52.46% | 32 / 61 | 0.3826 | 0.4454 | 0.3549 | 0.4507 | 2.2811 | 41 |

### Reproduction cross-checks

- Experiment 4B matched `reports/temporal_speed_scaling_results.json`: accuracy, macro-F1, active-class macro-F1, precision, recall, loss, per-class metrics, confusion matrix, and misclassified clip set.
- Experiments 4A and 4C matched their existing per-class metrics and validation summaries. Experiment 3A matched the aggregate metrics stored in the 4C comparison block (3A has no standalone per-class artifact).

## 3. Class-wise performance (Experiment 4B)

- **Zero validation support:** 10 classes (not evaluable on Signer 6).
- **Validation support but zero recall:** 28 classes.
- **Exactly one validation sample:** 61 classes (all active classes).
- **Multiple validation samples:** 0 classes.
- **Correctly recalled classes:** 33 of 61 active classes.

Each active class has support = 1, so its precision/recall/F1 is a single-clip indicator, not a stable estimate.

### Zero validation support classes (10)

- `are you hiding something`
- `how are things`
- `i am in dilemma what to do`
- `i am sitting in the class`
- `i like you i love you`
- `i was stopped by some one`
- `we are all with you`
- `what have you planned for your career`
- `which collegeschool are you from`
- `you do anything, i do not care`

### Active classes with zero recall (28)

- `This place is beautiful`
- `can i help you`
- `congratulations`
- `do me a favour`
- `do not abuse him`
- `had your food`
- `he came by train`
- `he is on the way`
- `he she is my friend`
- `how dare you`
- `i am fine. thank you sir`
- `i am tired`
- `i do not agree`
- `i do not like it`
- `i enjoyed a lot`
- `it does not make any difference to me`
- `pour some more water into the glass`
- `serve the food`
- `speak softly`
- `tell me truth`
- `what did you tell him`
- `what do you want to become`
- `what happened`
- `when will the train leave`
- `why are you angry`
- `why are you crying`
- `why are you disappointed`
- `you are bad`

### Correctly recalled classes (33)

- `He is going into the room`
- `are you free today`
- `comb your hair`
- `do not be stubborn`
- `do not hurt me`
- `do not make me angry`
- `do not take it to the heart`
- `do not worry`
- `do you need something`
- `go and sleep`
- `how can i trust you`
- `i am afraid of that`
- `i am crying`
- `i am feeling bored`
- `i am feeling cold`
- `i am so sorry to hear that`
- `i am suffering from fever`
- `i am very happy`
- `i do not mean it`
- `i got hurt`
- `i promise`
- `i somehow got to know about it`
- `let him take time`
- `prepare the bed`
- `shall we go outside`
- `take care of yourself`
- `try to understand`
- `turn on light turn off light`
- `wear the shirt`
- `you are good`
- `you are welcome`
- `you can do it`
- `you need a medicine, take this one`

### Full per-class table (71 classes, sorted by class ID)

| ID | Class | Train support | Val support | Correct | Incorrect | Precision | Recall | F1 | Category |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | He is going into the room | 2 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 1 | This place is beautiful | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 2 | are you free today | 4 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 3 | are you hiding something | 1 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 4 | can i help you | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 5 | comb your hair | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 6 | congratulations | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 7 | do me a favour | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 8 | do not abuse him | 3 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 9 | do not be stubborn | 5 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 10 | do not hurt me | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 11 | do not make me angry | 5 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 12 | do not take it to the heart | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 13 | do not worry | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 14 | do you need something | 4 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 15 | go and sleep | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 16 | had your food | 2 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 17 | he came by train | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 18 | he is on the way | 2 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 19 | he she is my friend | 3 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 20 | how are things | 2 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 21 | how can i trust you | 5 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 22 | how dare you | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 23 | i am afraid of that | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 24 | i am crying | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 25 | i am feeling bored | 5 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 26 | i am feeling cold | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 27 | i am fine. thank you sir | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 28 | i am in dilemma what to do | 3 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 29 | i am sitting in the class | 4 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 30 | i am so sorry to hear that | 2 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 31 | i am suffering from fever | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 32 | i am tired | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 33 | i am very happy | 4 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 34 | i do not agree | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 35 | i do not like it | 4 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 36 | i do not mean it | 5 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 37 | i enjoyed a lot | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 38 | i got hurt | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 39 | i like you i love you | 2 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 40 | i promise | 5 | 1 | 1 | 0 | 0.3333 | 1.0000 | 0.5000 | one_validation_sample |
| 41 | i somehow got to know about it | 4 | 1 | 1 | 0 | 0.3333 | 1.0000 | 0.5000 | one_validation_sample |
| 42 | i was stopped by some one | 3 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 43 | it does not make any difference to me | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 44 | let him take time | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 45 | pour some more water into the glass | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 46 | prepare the bed | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 47 | serve the food | 4 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 48 | shall we go outside | 3 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 49 | speak softly | 4 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 50 | take care of yourself | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 51 | tell me truth | 4 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 52 | try to understand | 5 | 1 | 1 | 0 | 0.3333 | 1.0000 | 0.5000 | one_validation_sample |
| 53 | turn on light turn off light | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 54 | we are all with you | 5 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 55 | wear the shirt | 5 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |
| 56 | what did you tell him | 3 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 57 | what do you want to become | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 58 | what happened | 3 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 59 | what have you planned for your career | 1 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 60 | when will the train leave | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 61 | which collegeschool are you from | 4 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 62 | why are you angry | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 63 | why are you crying | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 64 | why are you disappointed | 5 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 65 | you are bad | 3 | 1 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 | validation_support_zero_recall, one_validation_sample |
| 66 | you are good | 4 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 67 | you are welcome | 4 | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 | one_validation_sample |
| 68 | you can do it | 5 | 1 | 1 | 0 | 0.2000 | 1.0000 | 0.3333 | one_validation_sample |
| 69 | you do anything, i do not care | 3 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | zero_validation_support |
| 70 | you need a medicine, take this one | 4 | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | one_validation_sample |

## 4. Confusion analysis (Experiment 4B)

- Misclassified validation clips: **28 / 61**.
- Because each active class has one validation clip, every misclassified actual class appears once. The 'most frequently confused actual classes' are therefore the 28 misclassified classes listed below, each with count 1.

### Incorrect predicted classes (false-positive targets)

| Predicted class | False-positive count |
|---|---:|
| you can do it | 4 |
| try to understand | 2 |
| i somehow got to know about it | 2 |
| This place is beautiful | 2 |
| i promise | 2 |
| why are you crying | 1 |
| i am tired | 1 |
| i do not mean it | 1 |
| you are good | 1 |
| which collegeschool are you from | 1 |
| do not be stubborn | 1 |
| He is going into the room | 1 |
| can i help you | 1 |
| how can i trust you | 1 |
| we are all with you | 1 |
| i am fine. thank you sir | 1 |
| i am very happy | 1 |
| you are welcome | 1 |
| i am feeling bored | 1 |
| why are you angry | 1 |
| do not make me angry | 1 |

### Overpredicted classes (predicted count > validation support)

| Class | Train support | Val support | Predicted | Excess | TP | FP | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| you can do it | 5 | 1 | 5 | 4 | 1 | 4 | 0.2000 |
| i promise | 5 | 1 | 3 | 2 | 1 | 2 | 0.3333 |
| i somehow got to know about it | 4 | 1 | 3 | 2 | 1 | 2 | 0.3333 |
| try to understand | 5 | 1 | 3 | 2 | 1 | 2 | 0.3333 |
| He is going into the room | 2 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| This place is beautiful | 5 | 1 | 2 | 1 | 0 | 2 | 0.0000 |
| do not be stubborn | 5 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| do not make me angry | 5 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| how can i trust you | 5 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| i am feeling bored | 5 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| i am very happy | 4 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| i do not mean it | 5 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| you are good | 4 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| you are welcome | 4 | 1 | 2 | 1 | 1 | 1 | 0.5000 |
| we are all with you | 5 | 0 | 1 | 1 | 0 | 1 | 0.0000 |
| which collegeschool are you from | 4 | 0 | 1 | 1 | 0 | 1 | 0.0000 |

- Classes never predicted by 4B: **30**.
- Classes predicted at most once: **57**.

### Actual-to-predicted confusion pairs with sample ID and confidence

| Actual class | Predicted class | Count | Clip ID | Confidence (4B) | True-class probability |
|---|---|---:|---|---:|---:|
| This place is beautiful | i do not mean it | 1 | `beautiful_3` | 0.2958 | 0.0618 |
| can i help you | i promise | 1 | `help_4` | 0.3229 | 0.0118 |
| congratulations | you are good | 1 | `congratulations_4` | 0.1514 | 0.0893 |
| do me a favour | can i help you | 1 | `favour_4` | 0.3599 | 0.1713 |
| do not abuse him | why are you crying | 1 | `abuse_3` | 0.1647 | 0.0063 |
| had your food | how can i trust you | 1 | `food_3` | 0.1666 | 0.0670 |
| he came by train | why are you angry | 1 | `train_4` | 0.2821 | 0.0396 |
| he is on the way | you can do it | 1 | `way_3` | 0.3098 | 0.1865 |
| he she is my friend | we are all with you | 1 | `friend_3` | 0.1397 | 0.0174 |
| how dare you | This place is beautiful | 1 | `dare_4` | 0.4069 | 0.0057 |
| i am fine. thank you sir | This place is beautiful | 1 | `fine_thank_4` | 0.3466 | 0.0165 |
| i am tired | i am feeling bored | 1 | `tired_4` | 0.2472 | 0.1477 |
| i do not agree | i am tired | 1 | `agree_4` | 0.1695 | 0.0177 |
| i do not like it | try to understand | 1 | `hate_it` | 0.3882 | 0.1629 |
| i enjoyed a lot | He is going into the room | 1 | `enjoy_2` | 0.2420 | 0.0042 |
| it does not make any difference to me | do not be stubborn | 1 | `difference_4` | 0.2414 | 0.1075 |
| pour some more water into the glass | you are welcome | 1 | `pour_4` | 0.1826 | 0.0165 |
| serve the food | i promise | 1 | `serve_4` | 0.2481 | 0.0005 |
| speak softly | you can do it | 1 | `softly_4` | 0.1698 | 0.0248 |
| tell me truth | do not make me angry | 1 | `truth_3` | 0.4349 | 0.0658 |
| what did you tell him | you can do it | 1 | `tell_him_3` | 0.2621 | 0.0676 |
| what do you want to become | i somehow got to know about it | 1 | `become_4` | 0.4622 | 0.0031 |
| what happened | i am fine. thank you sir | 1 | `happen` | 0.1868 | 0.0160 |
| when will the train leave | i am very happy | 1 | `leave_4` | 0.2223 | 0.0439 |
| why are you angry | try to understand | 1 | `angry_4` | 0.2003 | 0.0469 |
| why are you crying | which collegeschool are you from | 1 | `crying_4` | 0.2133 | 0.0157 |
| why are you disappointed | i somehow got to know about it | 1 | `disappointed_4` | 0.4272 | 0.0244 |
| you are bad | you can do it | 1 | `bad_4` | 0.2428 | 0.0662 |

Gesture similarity is not inferred from class names.

## 5. Training support comparison

- Active classes evaluated: 61; all have one validation sample: True.
- Classes with zero usable training examples: **0** (all 71 classes have at least 1 training sample).
- Validation classes absent from training: **0**.
- Training classes absent from validation: **10**.

| Training support | Classes in validation | Correct | Incorrect | Sample accuracy | Mean val F1 | Mean val recall |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 2 | 2 | 50.00% | 0.4167 | 0.5000 |
| 3 | 6 | 1 | 5 | 16.67% | 0.1667 | 0.1667 |
| 4 | 11 | 7 | 4 | 63.64% | 0.5000 | 0.6364 |
| 5 | 40 | 23 | 17 | 57.50% | 0.4917 | 0.5750 |

- Train support ≤ 2: 4 active classes, 2 correct (50.00%).
- Train support ≥ 3: 57 active classes, 31 correct (54.39%).
- Descriptive association (not causal, n=61): Pearson r(train support, correct) = 0.1417, Spearman = 0.1241; Pearson r(train support, val F1) = 0.1394.

## 6. Experiment-level prediction comparison (3A, 4A, 4B, 4C)

- Corrected by temporal augmentation (wrong in 3A, 4A and 4C; correct in 4B): **3** sample(s).
  - `cold_4` (`i am feeling cold`): 3A `i got hurt`, 4A `i got hurt`, 4C `i got hurt` → 4B `i am feeling cold` (confidence 0.2895).
  - `outside_3` (`shall we go outside`): 3A `i am fine. thank you sir`, 4A `i am fine. thank you sir`, 4C `i am fine. thank you sir` → 4B `shall we go outside` (confidence 0.2115).
  - `room_3` (`He is going into the room`): 3A `do you need something`, 4A `do you need something`, 4C `do you need something` → 4B `He is going into the room` (confidence 0.2382).
- Introduced by temporal augmentation (correct in 3A, 4A and 4C; wrong in 4B): **2** sample(s).
  - `congratulations_4` (`congratulations`): 3A `congratulations`, 4A `congratulations`, 4C `congratulations` → 4B `you are good` (confidence 0.1514).
  - `difference_4` (`it does not make any difference to me`): 3A `it does not make any difference to me`, 4A `it does not make any difference to me`, 4C `it does not make any difference to me` → 4B `do not be stubborn` (confidence 0.2414).
- Persistent errors in all four experiments: **26** samples.
- Persistent errors with identical prediction in all four: **21** samples.
- Samples with unstable predictions across experiments: **10**.

### Samples whose prediction changed across experiments

| Clip ID | True class | 3A prediction | 4A prediction | 4B prediction | 4C prediction | Correct pattern (3A/4A/4B/4C) |
|---|---|---|---|---|---|---|
| `angry_4` | why are you angry | do not make me angry | do not make me angry | try to understand | do not make me angry | N/N/N/N |
| `cold_4` | i am feeling cold | i got hurt | i got hurt | i am feeling cold | i got hurt | N/N/Y/N |
| `congratulations_4` | congratulations | congratulations | congratulations | you are good | congratulations | Y/Y/N/Y |
| `crying_4` | why are you crying | do you need something | do you need something | which collegeschool are you from | do you need something | N/N/N/N |
| `difference_4` | it does not make any difference to me | it does not make any difference to me | it does not make any difference to me | do not be stubborn | it does not make any difference to me | Y/Y/N/Y |
| `happen` | what happened | i am feeling cold | i am feeling cold | i am fine. thank you sir | i am feeling cold | N/N/N/N |
| `outside_3` | shall we go outside | i am fine. thank you sir | i am fine. thank you sir | shall we go outside | i am fine. thank you sir | N/N/Y/N |
| `pour_4` | pour some more water into the glass | i am fine. thank you sir | i am fine. thank you sir | you are welcome | i am fine. thank you sir | N/N/N/N |
| `room_3` | He is going into the room | do you need something | do you need something | He is going into the room | do you need something | N/N/Y/N |
| `truth_3` | tell me truth | i am suffering from fever | do not make me angry | do not make me angry | i am suffering from fever | N/N/N/N |

### Persistent errors across all four experiments

| Clip ID | True class | 3A prediction | 4A prediction | 4B prediction | 4C prediction | 4B confidence |
|---|---|---|---|---|---|---:|
| `abuse_3` | do not abuse him | why are you crying | why are you crying | why are you crying | why are you crying | 0.1647 |
| `agree_4` | i do not agree | i am tired | i am tired | i am tired | i am tired | 0.1695 |
| `angry_4` | why are you angry | do not make me angry | do not make me angry | try to understand | do not make me angry | 0.2003 |
| `bad_4` | you are bad | you can do it | you can do it | you can do it | you can do it | 0.2428 |
| `beautiful_3` | This place is beautiful | i do not mean it | i do not mean it | i do not mean it | i do not mean it | 0.2958 |
| `become_4` | what do you want to become | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | 0.4622 |
| `crying_4` | why are you crying | do you need something | do you need something | which collegeschool are you from | do you need something | 0.2133 |
| `dare_4` | how dare you | This place is beautiful | This place is beautiful | This place is beautiful | This place is beautiful | 0.4069 |
| `disappointed_4` | why are you disappointed | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | i somehow got to know about it | 0.4272 |
| `enjoy_2` | i enjoyed a lot | He is going into the room | He is going into the room | He is going into the room | He is going into the room | 0.2420 |
| `favour_4` | do me a favour | can i help you | can i help you | can i help you | can i help you | 0.3599 |
| `fine_thank_4` | i am fine. thank you sir | This place is beautiful | This place is beautiful | This place is beautiful | This place is beautiful | 0.3466 |
| `food_3` | had your food | how can i trust you | how can i trust you | how can i trust you | how can i trust you | 0.1666 |
| `friend_3` | he she is my friend | we are all with you | we are all with you | we are all with you | we are all with you | 0.1397 |
| `happen` | what happened | i am feeling cold | i am feeling cold | i am fine. thank you sir | i am feeling cold | 0.1868 |
| `hate_it` | i do not like it | try to understand | try to understand | try to understand | try to understand | 0.3882 |
| `help_4` | can i help you | i promise | i promise | i promise | i promise | 0.3229 |
| `leave_4` | when will the train leave | i am very happy | i am very happy | i am very happy | i am very happy | 0.2223 |
| `pour_4` | pour some more water into the glass | i am fine. thank you sir | i am fine. thank you sir | you are welcome | i am fine. thank you sir | 0.1826 |
| `serve_4` | serve the food | i promise | i promise | i promise | i promise | 0.2481 |
| `softly_4` | speak softly | you can do it | you can do it | you can do it | you can do it | 0.1698 |
| `tell_him_3` | what did you tell him | you can do it | you can do it | you can do it | you can do it | 0.2621 |
| `tired_4` | i am tired | i am feeling bored | i am feeling bored | i am feeling bored | i am feeling bored | 0.2472 |
| `train_4` | he came by train | why are you angry | why are you angry | why are you angry | why are you angry | 0.2821 |
| `truth_3` | tell me truth | i am suffering from fever | do not make me angry | do not make me angry | i am suffering from fever | 0.4349 |
| `way_3` | he is on the way | you can do it | you can do it | you can do it | you can do it | 0.3098 |

## 7. Scientific interpretation

### 7.1 Which classes are most difficult?

On Experiment 4B, 28 of 61 active validation classes were misclassified (recall 0), and 10 classes had zero validation support and could not be evaluated. Because each active class has one clip, difficulty is observed as single-clip failure, not a repeated failure rate.

### 7.2 Are errors concentrated in a small number of classes?

By actual class, no: the 28 errors are spread across 28 distinct actual classes, each appearing once. On the predicted side, false positives concentrate somewhat into a few classes (top target list in §4), but each target still receives only a small count.

### 7.3 Is class imbalance a plausible contributing factor?

Training support is mildly imbalanced (1–5 clips per class). The support-group table in §5 shows whether low-support classes performed worse. Because each class has one validation clip and the number of low-support active classes is small, this dataset cannot separate an imbalance effect from single-sample variance. Treat the association as a weak, non-causal signal only.

### 7.4 Does temporal augmentation help particular classes?

Relative to 3A/4A/4C, 4B corrected 3 clip(s) and introduced 2 new error(s), for a net +1 correct clip. These are individual clips, not stable class-level gains. The evidence does not show a class-wide benefit.

### 7.5 Which errors persist across all experiments?

26 of 61 clips were wrong in all four experiments; 21 had the identical wrong prediction in all four. This set is the strongest candidate for input-level diagnosis.

### 7.6 What should Experiment 5 investigate?

The evidence supports (a) a controlled multi-seed check of the 4B result on Signer 6, because the +1 clip margin is at the split's resolution floor and only one seed exists; and (b) input-level diagnosis of the persistent errors (sequence length, hand presence, feature distributions) before designing any new augmentation. The diagnostic evidence does not justify a new augmentation technique or class-weight change. Signer 7 should stay sealed until final model selection.

## 8. Limitations

- Validation has 61 samples from one signer (Signer 6), and each active class has exactly one validation sample. Per-class precision, recall and F1 are therefore not stable estimates.
- Ten of the 71 classes have zero validation support; their per-class recall and F1 are 0 by construction, which caps global 71-class macro-F1 at 61/71.
- Confidence values are uncalibrated softmax maximum probabilities (and true-class probabilities) from the saved checkpoints.
- Each experiment uses a single random seed (42). No multi-seed variance or statistical significance test was run.
- One sample corresponds to 1.64 percentage points of accuracy. Differences of one or two samples are at the resolution floor of this validation split.
- Training-support associations are descriptive correlations over 61 classes with one sample each; they do not establish causation.
- Gesture similarity is not inferred from sentence text or class names.

## 9. Evidence-based recommendations

- Treat the Experiment 4B lead (+1 correct sample vs 3A/4A/4C) as provisional: run a controlled multi-seed evaluation on Signer 6 only before promoting it.
- Prioritize analysis of the persistent errors (wrong in 3A, 4A, 4B and 4C) using input-level diagnostics (sequence length, hand presence, feature distributions) rather than adding a new augmentation blindly.
- Do not tune class weights from this split: imbalance is mild (1-5 training samples per class) and the 1-2 sample classes have no validation presence.
- Keep Signer 7 sealed until model selection is complete.

## 10. Execution record

- `scripts/class_wise_error_analysis.py (new; read-only inference on Signer 6 validation with saved 3A/4A/4B/4C checkpoints; writes new JSON and Markdown artifacts only)`
