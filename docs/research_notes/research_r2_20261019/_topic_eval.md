# Research brief R2-EVAL: a quality instrument that resolves small deltas between ~10-80M English LMs

## Owner request (verbatim, 2026-10-19)
"Where are we on doing these two things, maximally benefiting from state of the art and existing publications and open source
initiatives rather than just rebuilding from your intrinsic knowledge? - Try distillation from a larger teacher model. - Build a
better benchmark than MC600, which it judges too noisy for these deltas."

## Problem
Current gates: fixed validation NLL (1,024 sequences, seed 1996) and MC600 (600 multiple-choice items mostly from ARC-Easy;
acc_norm ~0.28-0.31 vs chance ~0.245; standard error ~0.019). Decisions like model A vs B = -0.030 (95% CI [-0.060, +0.002]) stay
unresolved. We need deltas of ~0.01-0.03 NLL-equivalent resolved, and an instrument that also tracks knowledge and instruction
following, not just fluency.

## Questions
1. Harnesses that score a custom PyTorch LM with a custom tokenizer by log-likelihood (lm-evaluation-harness custom LM API, BabyLM
   evaluation pipeline (latest edition), OLMES, LightEval, others): integration cost, 128-token context handling, byte-normalised
   scoring.
2. Tasks and datasets informative at 10-100M parameters (above chance) that resolve small deltas: minimal-pair suites (BLiMP and
   successors, EWoK and similar), factual cloze probes (LAMA/T-REx successors for causal LMs, BEAR or newer), LAMBADA-style cloze,
   stratified perplexity / bits-per-byte suites (Paloma or newer), small-model knowledge sets, instruction-following sets usable at
   this scale. For each: item count, license, published scores for ~10-100M models (with source), estimated standard error at our scale.
3. Signal-to-noise methodology: published work on benchmark variance across seeds and checkpoints, signal-to-noise ratios,
   paired tests, item-response-theory or other item weighting, and how to pick metrics that rank models consistently early in
   training. Turn it into a concrete acceptance test for our runs (we have only a single seed of our main baseline; multi-seed
   replicates exist only for smaller 1B-token recipes).
4. Contamination checking of candidate items against a multi-billion-token training corpus (n-gram overlap; existing tools).
5. What to build vs adopt, and a minimal v2 of our instrument given what v1 already has (BLiMP 67k pairs, 648-item answer-span
   cloze set short of a 5k-item target, val bits-per-byte, paired bootstrap).

## Context (may read)
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_eval_instrument_v1_receipt_v1.md`,
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-15_published_slm_eval_suite_review.md`.

## Excluded (do not open)
`2026-10-19_eval_instrument_upstream_survey_v1.md` (Tensor64 docs/research_notes).
