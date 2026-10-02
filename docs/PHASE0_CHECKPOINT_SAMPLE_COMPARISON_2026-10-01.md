# Tensor64 full-checkpoint sample comparison

**Date:** 2026-10-01

**Purpose:** Compare qualitative continuations from all six frozen, full-budget miniature checkpoints under a shared sampling setup. This is a supplement to the validation/test loss comparison in [`PHASE0_MINIATURE_RESULTS.md`](PHASE0_MINIATURE_RESULTS.md), not a checkpoint-ranking metric.

## Protocol

- Checkpoints: dense GQA and short-convolution + periodic GQA, seeds 42, 43, and 44; each trained for 10,000,384 tokens.
- Prompts: the fixed 3-, 8-, and 16-word prompts from [`PHASE0_GENERATED_SAMPLES.md`](PHASE0_GENERATED_SAMPLES.md).
- Decode: 100 new tokens, top-k categorical sampling, temperature 0.8, top-k 40. Each paired architecture comparison at the same training seed uses the same sampler seed for a given prompt.
- Tokenizer: the same pinned 8,192-entry byte-level BPE used for training and N64 fixtures.

The complete 18 records, including checkpoint hashes and all three prompts, are stored locally on NVM at `/Volumes/NVM/AI Coding Projects/Tensor64/eval_outputs/miniature/full/generated-samples-all6-2026-10-01.jsonl`. Checkpoints and generated records are ignored by Git; the selected excerpts below preserve a compact reviewable comparison.

## Three-word prompt excerpts

Each excerpt is the beginning of the 100-token continuation for `In 1945 Japan`.

| Variant | Seed | Continuation excerpt |
|---|---:|---|
| Dense GQA | 42 | `, while the ERA was forced to compete against the team. In 2006, the HGLNB was selected as the club's all-star team...` |
| Dense GQA | 43 | `) in the region. The new station and the first was made to the US to the United States. The main town is a small section...` |
| Dense GQA | 44 | `, but not as the two membership of the state's highest-grossing. = = = Billy = = = On the night of May 22...` |
| Shortconv + periodic GQA | 42 | `State (US 27). During the same year, the Baptist Service (US $103,000) had a total of $15,000 vehicles...` |
| Shortconv + periodic GQA | 43 | `(2004) in the country, and it was in the United States and the New York State Service...` |
| Shortconv + periodic GQA | 44 | `. After a day of age, Upper United States became a member of the United States Army of the United States...` |

The excerpts above are lightly normalized for readability: byte-level tokenizer spacing around punctuation and WikiText markers such as `@-@` were rendered as ordinary punctuation. The source JSONL contains the exact tokenizer-decoded strings.

Across all six checkpoints, the sampled text has WikiText-like article formatting and fragments, with corrupted entities, incoherent transitions, and occasional repetition. Training-seed variation is substantial; these excerpts do not show a reliable qualitative winner. The held-out loss comparison is the stronger evidence: the hybrid has lower test loss than its dense pair at each of the three seeds, while the validation-best hybrid seed is 42. See the results report for the full metrics and limits.

As a small repetition diagnostic, I re-encoded each rendered continuation with the pinned tokenizer and measured (a) unique-token fraction and (b) duplicate occurrences of token trigrams divided by all trigram positions, averaged over the three prompts:

| Variant | Seed | Unique-token fraction | Repeated-trigram fraction |
|---|---:|---:|---:|
| Dense GQA | 42 | 0.714 | 0.003 |
| Dense GQA | 43 | 0.578 | 0.096 |
| Dense GQA | 44 | 0.575 | 0.072 |
| Shortconv + periodic GQA | 42 | 0.643 | 0.054 |
| Shortconv + periodic GQA | 43 | 0.701 | 0.007 |
| Shortconv + periodic GQA | 44 | 0.554 | 0.076 |

These counts depend on the prompts, decoded sample, and tokenizer re-encoding; they measure local repetition only, not coherence or usefulness. The variation does not support choosing an architecture or seed by sample statistics.

## Implications for the emulator demo

The interactive ROM now defaults to seeded top-k 40 sampling at temperature 0.8; the non-interactive decoder fixtures retain greedy argmax for deterministic numerical and token-parity captures. The original [greedy Ares smoke output](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-smoke-hybrid-seed42-3word-8m-2026-10-01.md) repeated a phrase much more visibly than these top-k samples. Sampling is an output-behavior experiment, separate from model-quality changes: it can reduce an argmax loop, but cannot repair the base model's limited language quality. The 50M sampled N64 smoke capture and exact decoded sample are in the [quality-iteration report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-hybrid-seed42-50m-3word-8m-2026-10-01.md).

The sample comparison used this command from the project root:

```sh
.venv/bin/python experiments/miniature/generate_samples.py \
  --data-dir data/miniature/data \
  --run-root eval_outputs/miniature/full \
  --variants dense_gqa shortconv_periodic_gqa \
  --seeds 42 43 44 \
  --output eval_outputs/miniature/full/generated-samples-all6-2026-10-01.jsonl
```
