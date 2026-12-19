# Experiment 6F — Attention Pooling vs. Masked Mean Pooling

**Status:** Protocol documented; implementation and tests not yet reviewed; **training has not started**.

## Research question and hypothesis

Does masked temporal attention pooling improve cross-signer sentence classification over the existing masked mean pooling when the Bi-GRU, input features, training configuration, signer splits, seeds, and selection protocol are controlled?

The null working position is that no improvement is assumed. The prior Signer 6 attention result is lower than mean pooling, but it is not a corrected cross-signer comparison.

## Pre-run protocol

This study will reproduce the corrected nested LOSO protocol documented in [Experiment 6B](./exp6b-corrected-cross-signer-report.md):

- Outer folds hold out each of Signers 1–5 once. The other four signers form the development set.
- Within each outer fold and seed, each development signer is the inner validation signer once; the remaining three development signers train that inner run.
- Each inner label encoder is fitted only on its training signers. Inner validation samples with labels outside that encoder are excluded from closed-set validation checkpoint selection.
- Select each inner run's best epoch independently by validation macro-F1. Use the median of the four epochs, rounded to the nearest integer with exact halves rounded up.
- Train a fresh model on all four outer development signers for that predetermined number of epochs. Do not use the outer signer for selection, stopping, duration, or thresholds. Evaluate it only after final training.
- Use seeds `42, 7, 21, 123, 2026`: 100 inner and 25 outer runs per arm, 250 planned fits total. No folds or seeds will be silently omitted.
- Load only the training partition. Signer 6 is not required by this protocol; Signer 7 and all test-partition files remain prohibited.
- Run one CPU training process at a time. Check available resources before the full run and preserve each verified completion for safe resumption.

## Proposed implementation and pooling-only confirmation

The existing [`SignBridgeGRUClassifier`](../backend/app/ml/models/gru_classifier.py) already implements both strategies. Both arms will use:

- Input dimension 229, hidden size 128 per direction, one bidirectional GRU layer, 256D contextual frame outputs, and the same classifier head.
- The same valid sequence lengths, packed-sequence processing, missing-landmark indicators, training data, and no augmentation.
- The saved Experiment 3A configuration for optimizer, learning rate, batch size, loss, dropout, weight decay, early-stopping metric/patience, and maximum epochs. Only the pooling setting changes; output paths are isolated by arm/fold/seed.

**Control:** for contextual GRU states \(h_{b,t} \in \mathbb{R}^{256}\), average only valid frames:

\[
z_b^{mean} = \frac{1}{L_b}\sum_{t=0}^{L_b-1}h_{b,t}.
\]

**Attention arm:** add only the trainable scalar scorer \(e_{b,t}=w^\top h_{b,t}+c\), where \(w\in\mathbb{R}^{256}\), and use:

\[
\tilde e_{b,t} =
\begin{cases}
e_{b,t}, & t < L_b\\
-\infty, & t \ge L_b
\end{cases},
\qquad
\alpha_{b,t}=\operatorname{softmax}_{t}(\tilde e_{b,t}),
\qquad
z_b^{attn}=\sum_t \alpha_{b,t}h_{b,t}.
\]

The implementation uses PyTorch's numerically stable softmax after masking padded logits to negative infinity. Padded positions must have exactly zero weight; valid weights must sum to 1 within floating-point tolerance. Both pooled vectors have dimension 256 and enter the unchanged classifier.

**Initialization pairing safeguard:** the current class creates the attention scorer before the classifier. Therefore, simply setting the same seed in both arms would shift the initial classifier weights in the attention arm. The new experiment script will create the canonical mean model from each run's seed, copy its shared projection/GRU/classifier initial parameters into the attention model, initialize only the scorer from a forked RNG, and restore the canonical RNG state before training. This makes all shared starting weights and the subsequent data-shuffle/dropout RNG stream match while leaving the production model and inference code unchanged. The script and tests must assert that:

1. Both model configurations differ only in `pooling_strategy` after output paths are normalized.
2. The attention model has exactly the additional scorer parameters; every other state-dict key and initial tensor matches the control.
3. The classifier receives a 256D pooled representation in both arms.
4. No production model, inference, dataset, or default augmentation setting is changed.

If these assertions or any data-isolation assertion fails, stop before training and document the failure.

## Outputs and resume safety

- Final report: `docs/exp6f-attention-vs-mean-pooling.md`
- Final aggregate JSON: `reports/exp6f_attention_vs_mean_results.json`
- Reproducible runner: `scripts/exp6f_attention_vs_mean_evaluation.py`
- Focused pooling tests: `backend/tests/test_attention_pooling.py` and experiment-runner tests as needed.
- Checkpoints and per-run manifests use new, separate `models/checkpoints/exp6f_mean/` and `models/checkpoints/exp6f_attention/` roots. No Experiment 6B artifact is reused as a checkpoint or overwritten.
- Each complete inner/outer run is persisted independently. A run counts as complete only after its config, contiguous history, checkpoint metadata, split/encoder information, and result manifest validate. Invalid partial artifacts are preserved and a new attempt path is used.
- Global progress manifests remain explicitly `in_progress` until both arms have 100 verified inner and 25 verified outer runs. Final results/report are generated only after both arms pass audit.

## Metrics and diagnostics

Report pooled shared-class accuracy (primary paired comparison), pooled full-class accuracy, active-class macro-F1, per-fold and per-seed summaries, per-outer-signer results, supported per-class metrics, prediction counts/support, and consistent training/inference wall times. Include paired attention-minus-mean differences by fold/seed and equal-weight signer summaries. Five signers—not 25 fold/seed rows or individual clips—are the independent generalization units; no significance claim is planned.

For attention, summarize valid-frame entropy, effective attended frame count, maximum weight, top-frame mass, and these distributions by held-out signer. Also verify zero padded-frame weights and unit valid-frame sums. Treat attention patterns as descriptive, not evidence of semantic focus.

## Pre-training gate

**Training is not authorized by this protocol note alone.** Before launching the 250 fits, inspect the completed runner and tests; verify split/data-path guards, arm/config and initialization assertions, unique output paths, resumption validation, and all required masking tests. Run only the focused unit/regression tests first. If any mismatch with the corrected 6B method or any accidental access outside Signers 1–5 is found, stop and report it rather than changing the design silently.
