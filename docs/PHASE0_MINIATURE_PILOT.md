# Tensor64 Phase 0 — matched miniature pilot

**Date:** 2026-09-30

**Status:** first paired seed completed; preliminary result only; no architecture selected.
**Source revision:** [`bacee7e`](https://github.com/appleguy/Tensor64/commit/bacee7e9c57c364ba0c3dbdf0411def8013afe86)

## Result

Two width-128, six-layer causal LMs were trained on the same native Apple MLX GPU, WikiText split, byte-level BPE tokenizer, seed, and saved sequence schedule. Both saw 1,998,848 training tokens. The short-convolution/periodic-GQA model finished with validation loss lower by 0.09736 nats/token and bits per UTF-8 byte lower by 0.03517 than dense GQA.

| Variant | Parameters | FP16 state estimate at context 128 | Valid loss (nats/token) | Valid bits/UTF-8-byte | Perplexity |
|---|---:|---:|---:|---:|---:|
| Dense GQA | 1,934,976 | 196,608 B (192 KiB) | 5.37133 | 1.94061 | 215.15 |
| Shortconv + periodic GQA | 2,002,048 | 67,584 B (66 KiB) | 5.27397 | 1.90543 | 195.19 |

The hybrid's estimated state is 2.91× smaller, while its total parameter count is 3.47% higher. These are model-shape and dtype estimates, not measured N64 memory or runtime. The result is one short seed and validation metric on WikiText; it does not establish a quality ranking, general language ability, quantization retention, or N64 performance. Test was not evaluated.

GPT-6.1 Sol Medium reviewed the pilot and recommends prioritizing the hybrid for the next comparison while retaining dense GQA as the paired baseline. The gap appears at both the 500-step and final checks, but the review emphasizes that one seed does not establish an architecture advantage. This is a comparison of the two specified configurations at equal presented-token budget, not a parameter-controlled causal estimate of the mixer choice.

Validation trajectory:

| Steps | Tokens seen | Dense loss | Hybrid loss |
|---:|---:|---:|---:|
| 0 | 0 | 8.99642 | 8.99753 |
| 500 | 1,024,000 | 5.55669 | 5.46284 |
| 976 | 1,998,848 | 5.37133 | 5.27397 |

The small initial loss difference and later shared-schedule improvement are consistent with a promising hybrid candidate, but one seed cannot separate architecture effects from initialization and training variation. Dense GQA remains the control; this pilot does not change the open architecture shortlist.

## Frozen pilot protocol and provenance

- Dataset: `Salesforce/wikitext`, raw `wikitext-103-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Tokenizer: byte-level BPE, vocabulary 8,192, trained only on train rows. One LF is appended to each Parquet text row. Exact decode round-trip passed; token-string byte counts summed exactly to reconstructed UTF-8 input for all three splits.
- Split sizes: train 137,672,163 tokens; validation 287,493 tokens; test 328,768 tokens. Evaluation predicts positions 1 through end, so each validation run scores 287,492 targets and 1,148,007 target bytes.
- Train schedule: seed 42, PCG64 start schedule, batch 16, context 128, AdamW, peak LR `1e-3`, 100-step warmup then cosine decay, weight decay `0.1`. Both variants used schedule SHA-256 `0f4f7a880645e92505f95716c99de25ed74ed6161d1b56fc3a4bd22831507fdd`.
- Validation policy: every next-token target is scored once in non-overlapping blocks of up to 128; each block's input begins at its preceding token. Test evaluation is held back.
- Runtime: native macOS/arm64, Python 3.14.7, MLX 0.32.1, NumPy 2.5.3, Tokenizers 0.23.2, PyArrow 25.0.1, MLX GPU device.
- Data manifest SHA-256: `f646d42e4fe9004b0c2217d3ee1474cecf975fc9e745efb1e8c846f0ef0348ef`.
- Tokenizer SHA-256: `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`.
- Train token-array SHA-256: `f93826094ca067bf417669ec05920f393ceb6760fed5a8f70a9c39f6744fc9d8`.
- Dense checkpoint SHA-256: `ef20410d75940e140be6937ac7b512b263f8c71b6d350255944a059066907a52`.
- Hybrid checkpoint SHA-256: `5d8e6714e872e6f6aa5798d703b2ba9829936cb38e7e868e95649d4c8801122c`.

Raw data, checkpoints, schedules, and full logs remain local and ignored by Git. The data and run scripts are in [`experiments/miniature/`](../experiments/miniature/); use the manifest and checkpoint hashes above to match this record.

## Interpretation and next gate

This is a near-equal-total-parameter mixer-family comparison, not a matched-compute or equal-mixer-parameter comparison. The hybrid has 7.6% more non-embedding parameters and 22.7% more mixer parameters. Its better pilot validation loss cannot be assigned solely to the convolution/attention mix.

The frozen follow-up is three paired seeds (42, 43, 44), each at 4,883 steps or 10,000,384 presented tokens per model. These are fresh runs: the pilot optimizer state and 976-step cosine schedule are not extended. Keep model dimensions, tokenizer, training hyperparameters, and evaluation policy fixed; retain the 100-step warmup and cosine schedule to the 4,883-step endpoint. Report the three paired validation differences, their mean, and spread without a strong significance claim. The models have unequal mixer capacity, so the result remains conditional on these configurations and this common schedule. Freeze the comparison and validation-based selection rule before evaluating test. Continue to keep architecture choice open until quality, quantization retention, memory/traffic, and physical N64 calibration are considered together.
