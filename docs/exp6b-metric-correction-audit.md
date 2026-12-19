# Experiment 6B Metric-Correction Audit

**Audit date:** 2026-12-19
**Scope:** Read-only verification of the zero-sample unseen-metric correction. This audit used the corrected results JSON, saved predictions, evaluator source, Markdown report, and the pre-correction results JSON from `HEAD`. No model was loaded or run; no dataset, Signer 7, or test data was accessed.

## Verdicts

| # | Check | Verdict | Evidence |
|---:|---|---|---|
| 1 | Exactly the three intended existing files were modified | **PASS** | `git diff --name-only` listed only [the corrected report](./exp6b-corrected-cross-signer-report.md), [the results JSON](../reports/exp6b_corrected_loso_results.json), and [the evaluator](../scripts/exp6b_corrected_loso_evaluation.py). The historical audit was already untracked and was not edited. This new audit is an additional untracked deliverable. |
| 2 | Exactly 20 of 25 outer runs have no unseen samples | **PASS** | Parsed all 25 run records; 20 have `unseen_samples == 0`, and five have unseen samples. |
| 3 | Seven unseen metric fields are null in all 20 empty runs | **PASS** | Checked accuracy, macro precision/recall/F1, and active macro precision/recall/F1 in every empty run: all 140 scalar values are JSON null. Their `per_class` maps are empty. |
| 4 | Five non-empty runs retain correct unseen metrics | **PASS** | Independently recomputed all seven metrics and per-class counts from each run's saved unseen prediction subset. All five stored results match. Each has two unseen samples and zero correct predictions, so measured zero is appropriate. |
| 5 | All saved prediction arrays match `HEAD` | **PASS** | Compared all 25 complete prediction arrays between the working JSON and `git show HEAD:reports/exp6b_corrected_loso_results.json`; each is identical. |
| 6 | Shared/full per-run metrics and per-class counts match `HEAD` | **PASS** | Exact comparison of every run's complete `shared_metrics` and `full_metrics` objects, including per-class values and supports, found no changes. Their correct counts also match. |
| 7 | Pooled shared accuracy is unchanged | **PASS** | Recomputed from saved predictions: **250 / 1480 = 0.1689**. |
| 8 | Pooled full accuracy is unchanged | **PASS** | Recomputed from saved predictions: **250 / 1490 = 0.1678**. |
| 9 | Unseen aggregates omit undefined observations and report valid counts | **PASS** | Independently recomputed per-fold, per-seed, and overall summaries. Each of the seven metrics reports valid observations: Fold 1/3/4/5 = 0; Fold 2 = 5; each seed = 1; overall = 5. Empty summaries have null mean/SD/min/max; sample SD is null with one valid observation. Pooled unseen accuracy remains measured at 0/10 = 0.0000. |
| 10 | Markdown distinguishes N/A from measured zero | **PASS** | All 20 empty-run table rows show N/A; all five observed-run rows show 0.0000. The report explains that N/A means no unseen samples and distinguishes it from evaluated samples with no correct predictions. Aggregate sections include valid counts. |
| 11 | Evaluator compiles | **PASS** | Python `compile(source, filename, "exec")` completed successfully without writing bytecode. |
| 12 | `git diff --check` | **PASS** | Command completed successfully with no whitespace errors. |
| 13 | No files are staged | **PASS** | `git diff --cached --name-only` returned no paths. |

## Earlier failed verification commands

The failed commands were verification-script or invocation mistakes, not defects in the saved experiment results:

- The first evaluator import failed with `ModuleNotFoundError` because the `scripts` directory was not on that command's Python import path. It stopped before doing work or writing files.
- An initial aggregate comparison indexed every `overall_25_runs` item as if it were a nested group. That aggregate is a single summary object, so the checker raised `TypeError` before the JSON update.
- Early aggregate assertions incorrectly expected `valid_observations` in existing full/shared summaries and in full/shared fold-macro summaries. That count is required for unseen aggregates, not those unchanged summaries; the checker therefore rejected a schema difference unrelated to the correction.
- Early JSON diff-scope checks used incorrect path depths for nested aggregate fields and the differently shaped overall aggregate. They falsely flagged allowed unseen-aggregate changes. The corrected scope check passed: 382 intended JSON leaf changes, including 140 run-level unseen scalar values, with no out-of-scope JSON changes.
- This audit's first custom whitespace check found trailing Markdown hard-break spaces in this new audit document. They were removed; the document whitespace check and `git diff --check` then passed. No existing project file was affected.

Those attempts did not write the results or report. The later corrected transformation and independent checks passed. No actual project defect remains in the audited correction.

## Limitations

- Verification is limited to the saved results, saved predictions, evaluator source, report, and Git baseline. It does not rerun training or inference, load checkpoints, or inspect datasets.
- Because Signer 7 and test data were explicitly excluded, this audit does not independently establish any historical claim about whether they were accessed during earlier work.
- The five non-empty unseen groups all have zero observed correct predictions; the zero is a measured score, not an undefined metric.
- This metric correction does not change the underlying small-signer-sample and class-coverage limitations documented in the experiment report.

## Git state and recommendation

Immediately before creating this audit, the tracked modified paths were exactly the three intended files listed in check 1. `git diff --cached --name-only` was empty. The pre-existing [historical audit](./exp6b-final-scientific-audit.md) remained untracked and untouched. This audit document is a new, separate untracked file; no existing audit document was changed.

**Recommendation: READY TO COMMIT** the three intended correction files, subject to the repository's normal review. No files were staged, committed, or pushed as part of this audit.
