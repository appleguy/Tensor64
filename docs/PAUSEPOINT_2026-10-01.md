# Tensor64 pause point — TinyStories adaptation, 2026-10-01

This is a resume handoff before the macOS update reboot. Project files, checkpoints, emulator outputs, and generated evaluation data used in this phase are on `/Volumes/NVM/AI Coding Projects/Tensor64` or its ignored `eval_outputs/` directory on NVM.

## State at pause

- TinyStories training, evaluation, data preparation, and sample-generation jobs have ended. The Ares v1.4.8 process remains open on the TinyStories ROM after its autorun decode, so the generated result screen is available for the user to inspect. Ares reported successful completion of 100 tokens.
- CPU snapshots during this work stayed below the requested 70% aggregate threshold; no sampled interval showed sustained aggregate CPU above that limit for 30 seconds. Apple MLX GPU was used for training.
- The current ROM is `benchmarks/n64/tensor64_prompt_demo.z64`, SHA-256 `c7cd5b4529e3dd1c799bc5a5dce62577e7c83864e3dc4e3094e04efa51fac761`. The preserved identical copy is under `benchmarks/n64/results/`.
- The default seed-42 ROM/pack remains preserved in the N64 results directory. The current ROM uses the 100.48M-token TinyStories-adapted seed-44 hybrid INT8 pack.
- Changes remain uncommitted; no push was performed in this work phase. Review `git status --short` before resuming.

## Latest decoding experiment

Added a fixed nine-prompt continuation set at `experiments/miniature/prompts/continuation-eval-v1.jsonl` (three prompts each at 3, 8, and 16 words) and a summary script at `experiments/miniature/summarize_samples.py`. Each run has 18 continuations (9 prompts × 2 sampling seeds), with 100 generated tokens each, from the same 50M hybrid seed-42 checkpoint and top-k 40 / temperature 0.8 settings.

| Host decoding option | Unique-token fraction | Repeated-bigram fraction | Repeated-trigram fraction |
| --- | ---: | ---: | ---: |
| Top-k baseline | 0.6033 | 0.1308 | 0.0465 |
| Trigram no-repeat | 0.6250 | 0.0836 | 0 |

No-repeat trigram decoding eliminates repeated trigrams by construction and modestly improves these repetition measures. The text is still incoherent. Treat it as an opt-in decoding experiment, not a model-quality fix or a proven improvement to user experience.

Outputs and summaries are in the NVM `eval_outputs/miniature/quality-iterations/` directory:

- `continuation-eval-v1-hybrid42-topk40-t08-2seeds.jsonl`
- `continuation-eval-v1-topk-summary.json`
- `continuation-eval-v1-hybrid42-topk40-t08-norepeat3-2seeds.jsonl`
- `continuation-eval-v1-norepeat3-summary.json`

The generation script records prompt-set hash, category, token IDs, and sampling config. The prompt list is frozen for follow-up comparisons.

## Established evidence and caveats

- The matched dense-vs-hybrid, seed-42 experiment used 49,999,872 training tokens and the same data, context, batch, optimizer, and schedule. Dense FP32 validation/test losses were 3.969823 / 3.963573; hybrid was 3.948806 / 3.945825. This is a small one-seed advantage, and the hybrid has 3.47% more total parameters. It is provisional evidence for the demo, not an architecture lock. Samples from both remain incoherent.
- Hybrid INT8 preserved the measured quality closely. The packed model is 2,073,808 bytes.
- An Ares v1.4.8 native macOS ARM64 smoke run generated 100 tokens from the 3-word prompt using an 8 MiB memory configuration. Guest-counter estimate was about 0.294 guest seconds/token (13.53M CP0 ticks forward, 264K selection); this is an emulator counter estimate, not physical-console timing or performance-approximate simulation. Controller input is unverified.
- Full smoke report and raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-hybrid-seed42-50m-3word-8m-2026-10-01.md` and matching `.log`. The matching `-partial.log` is a failed/retried partial attempt and should not be treated as a completed run.
- TinyStories adaptation report: `docs/TINYSTORIES_ADAPTATION_2026-10-01.md`. The N64 INT8 validation penalty is only +0.000510 NLL, but the sampled output still drifts and is contradictory. Ares completed a 100-token autorun using the TinyStories checkpoint; its log and report are in `benchmarks/n64/results/` under `...tinystories-seed0044-3word-8m-2026-10-01`.
- GPT-6.1 Sol Medium reviewed the TinyStories evidence. It recommends freezing this checkpoint and measuring three decoding settings on 50 new validation-story openings plus the existing nine prompts before choosing more training. If coherence remains poor, inspect teacher output on the same prompts and run a small matched-compute distillation pilot. Sol did not recommend Astra for this empirical step.
- Detailed architecture/quality discussion: `docs/PHASE1_QUALITY_ITERATION_2026-10-01.md`; earlier checkpoint comparison: `docs/PHASE0_CHECKPOINT_SAMPLE_COMPARISON_2026-10-01.md`.

## Resume plan

1. Inspect `git status`, confirm NVM data/checkpoints, and decide whether to commit/push the accumulated research artifacts.
2. Review the new TinyStories sample set with the recommended blind rubric. Generate the controlled greedy / top-k 40 temperature 0.6 / top-k 40 temperature 0.8 comparison on 50 uninspected validation openings and the existing nine prompts, then report adherence, character continuity, contradictions, repetition, and episode coherence.
3. If suitable prompts plus decoding yield coherent episodes, focus the product on story continuation and study story-boundary/objective refinements. If not, inspect teacher samples on that same prompt set and run a small matched-compute distillation pilot.
4. Keep the current architecture and N64 deployment shape provisional. Ask GPT-6.1 Sol Medium to review any consequential change; Astra is not currently warranted.
5. Keep the CPU guard: avoid sustained aggregate CPU above 70% for more than 30 seconds. GPU training is allowed. Keep checkpoints, datasets, logs, and outputs on NVM.

Open product choice for the next evaluation: should the first useful behavior emphasize general continuation, N64 dialogue, or a few curated examples? The current set mixes these types and is useful for regression, but it does not establish a single product target.
