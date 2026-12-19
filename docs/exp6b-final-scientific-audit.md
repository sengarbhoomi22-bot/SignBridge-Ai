# Experiment 6B Final Scientific Audit

**Scope:** Read-only audit of the corrected nested LOSO implementation, saved results, run manifests, checkpoint metadata, and report. No training, inference, dataset-directory inspection, or access to Signer 7 or the test partition was performed.

## 1. Protocol audit — PASS

Evidence from [the corrected evaluator](../scripts/exp6b_corrected_loso_evaluation.py):

- `_inner_data` (lines 136-166) builds each inner training set from the three development signers, validates on the fourth, checks disjoint paths and signer identities, fits `LabelEncoder` on inner training labels only, and filters out-of-vocabulary validation samples before constructing the closed-set validation dataset.
- `_validate_inner_checkpoint` (lines 175-253) checks the saved encoder, config, validation history, best epoch and checkpoint score against that split. The audited 100 inner manifests each identify the expected three training signers and one inner validation signer; none includes its outer signer.
- `_derive_selection_rule` (lines 307-320) requires four unique inner runs, computes their median selected epoch, and rounds half epochs upward with `floor(median + 0.5)`. All 25 outer records reproduce this rule from their four inner epochs.
- `_train_fixed_epochs` (lines 374-445) seeds and constructs a new classifier, uses only its supplied training dataset, and saves training-only history without validation metrics. `_run_corrected_fold` (lines 489-550) supplies all four development signers, validates the outer checkpoint, and calls `_evaluate_outer` only after training or loading that final outer checkpoint. Accepted outer checkpoints are distinct from all inner checkpoints.

## 2. Data and vocabulary isolation — NOT VERIFIED

Evidence available without opening dataset partitions:

- All 25 outer manifests name the expected held-out signer and its other four development signers. All 100 inner manifests have the expected three training signers and one validation signer. Saved outer predictions contain only the matching held-out signer (Signers 1-5).
- Inner checkpoint label mappings match their checkpoint classes and class counts. The union of the five folds' saved outer training vocabularies is 71 classes. Code fits inner encoders from `train_samples` and outer encoders from the four development signers' `train_samples`; outer unseen labels are not added to model vocabularies.
- `_evaluate_outer` (lines 447-477) separates shared and unseen samples; all recorded unseen outer clips are counted incorrect in full accuracy. The source input path is the training split, and the original safety guard checks the training path and command-line arguments for test/Signer 7 references.

**Unverified by design:** The audit did not enumerate or inspect any dataset directory or sample metadata. Therefore it cannot independently prove which files were physically present in the training directory during the completed run, or certify historical non-access of Signer 7/test data from filesystem-level evidence. The JSON's `signer_7_accessed: false` and `test_partition_accessed: false` fields are recorded assertions, not independent access logs. No prohibited data was accessed for this audit.

## 3. Metric and aggregate audit — FAIL (undefined empty-group accuracy)

An independent plain-Python recomputation from the saved per-clip predictions, without model inference, matched the JSON exactly for:

- Full and shared accuracy; full, shared, and unseen macro/active precision, recall and F1; and per-class precision, recall, F1 and support.
- All 25 per-run metrics, all 5 per-fold aggregates, all 5 per-seed aggregates, the fold-macro summaries, and all 3 comparisons with the original Experiment 6B.
- Pooled shared accuracy: **250/1,480 = 0.1689**. Pooled full accuracy: **250/1,490 = 0.1678**. The first denominator excludes the 10 unseen-class clips; the second includes them. These pooled figures are distinct from the equal-weight fold-macro means (shared accuracy **0.1691**, shared active macro-F1 **0.1182**, full accuracy **0.1685**).

Every inner-result line and every outer, fold-aggregate, seed-aggregate and comparison row in [the Markdown report](./exp6b-corrected-cross-signer-report.md) matches its JSON source.

**Discrepancy:** Twenty of the 25 outer runs have zero unseen samples. Their per-run unseen accuracy is serialized as `0.0000`, and their zero-denominator entries feed unseen-accuracy summaries. Accuracy for an empty evaluation set is undefined, not zero. The pooled unseen result of 0/10 is defined; the 20 empty-run values are not. The report/JSON should represent empty groups as N/A (or null) and exclude them from means. This affects unseen-class reporting, not the verified pooled shared/full accuracies or their denominators.

## 4. Reproducibility and artifact audit — PASS

- Verified **100 inner manifests** and **25 outer manifests**. All **125 checkpoint paths, 125 config paths and 125 result-manifest paths** are unique; no inner checkpoint path overlaps an outer checkpoint path.
- Each referenced checkpoint, config, history and manifest exists. Inner checkpoint epoch/score agrees with its validation history; encoder mappings agree with checkpoint classes. Outer checkpoint epoch/config/classes agree with the fixed-duration training record, and outer histories contain training-only fields. No accepted final record points to an inner checkpoint.
- The corrected result JSON reports 100/100 inner and 25/25 outer runs. Its per-run manifests and aggregate values were independently compared with the persisted results.
- Protected original Experiment 6B and Experiment 6A files were unchanged relative to the prior recorded audit hashes. Their normalized text also matches Git `HEAD`; raw worktree hash differences are line-ending normalization. Current worktree hashes:
  - `reports/exp6b_loso_results.json`: `AC62EFA3CD17D3C33B5F8DD10993AFFD713CB4E3D0528CFC3C2099EBD438F078`
  - `docs/exp6b-cross-signer-generalization-report.md`: `67ED5C229EF7258D439467227020BA57ADC1AADC0D32D474CAC0E996CF9FCEA9`
  - `scripts/exp6b_loso_evaluation.py`: `0DE26FC20A2DA0A8F66A86A74ED83AE313C23E1D012BDD0CDC9550B1D5D66484`
  - `reports/exp6a_diagnostic_summary.json`: `E88A7F268BA66E737CA84E585000B82CF4A9F5F63EA5828EC71FC1BBC0350C46`
  - `docs/exp6a-data-model-diagnostic-report.md`: `8785FED2B1A914F0A34E44378D7516429A6B493A511F7193A23AA345FF339C13`

## 5. Git audit — PASS

Immediately before creating this audit file, `git status --porcelain=v2 --untracked-files=all`, tracked and cached diff-name checks were empty. Nothing was staged, and `git diff --check` exited 0. No unrelated worktree changes were present. This audit document is the only file created by this audit; after creation it is expected to appear as one untracked file. No staging, commit, push or reset was performed.

## Remaining scientific limitations

- Only five signers are represented; each outer fold has four development signers and four inner validation choices.
- Inner best epochs are noisy estimates from small signer-specific validation sets. Their median and half-up rounding are a training-duration convention, not a statistically optimal duration.
- Class coverage and signer identity are confounded; per-class/per-signer observations are sparse, and seed repeats do not add independent signers.
- The original Experiment 6B used outer-signer validation for checkpoint selection/early stopping. The corrected-vs-original comparison changes the protocol, is descriptive, and is not a significance or causal claim.
- File-level historical non-access of Signer 7/test data remains unverified because this audit did not inspect those data or enumerate data directories.

## Final recommendation — NOT READY TO COMMIT

The nested protocol, saved artifacts, computable metrics, aggregates, and report-to-JSON values pass the checks described above. Do not treat unseen accuracy as zero for runs with no unseen samples; correct that reporting/aggregation defect before committing. Also retain the explicit NOT VERIFIED status for historical Signer 7/test non-access unless non-invasive execution evidence becomes available.
