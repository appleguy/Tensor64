# Tensor64 Phase 0 — matched miniature results

**Date:** 2026-09-30

**Status:** three paired full runs, held-out test, and fixed weight-only INT8/INT4 retention evaluations complete; hybrid advances provisionally to packed-weight N64 feasibility with dense GQA retained as control; no production architecture selected.

**Source revisions:** [pilot trainer `bacee7e`](https://github.com/appleguy/Tensor64/commit/bacee7e9c57c364ba0c3dbdf0411def8013afe86), [full trainer `3f7bf9d`](https://github.com/appleguy/Tensor64/commit/3f7bf9dd23c2285da5cd0e3961234f3e71f15d7b), [checkpoint evaluator `3d415e2`](https://github.com/appleguy/Tensor64/commit/3d415e2), [frozen per-row quantizer `a39eb81`](https://github.com/appleguy/Tensor64/commit/a39eb81)

## Seed-42 pilot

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

## Frozen protocol and provenance

- Dataset: `Salesforce/wikitext`, raw `wikitext-103-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Tokenizer: byte-level BPE, vocabulary 8,192, trained only on train rows. One LF is appended to each Parquet text row. Exact decode round-trip passed; token-string byte counts summed exactly to reconstructed UTF-8 input for all three splits.
- Split sizes: train 137,672,163 tokens; validation 287,493 tokens; test 328,768 tokens. Evaluation predicts positions 1 through end, so each validation run scores 287,492 targets and 1,148,007 target bytes.
- Full train schedule: three fresh paired seeds (42, 43, 44), each with 4,883 steps, batch 16, context 128, AdamW, peak LR `1e-3`, 100-step warmup and cosine decay to step 4,883, weight decay `0.1`, FP32 parameters/training, no gradient clipping. Weight decay applies to all parameter tensors. Each pair shares its PCG64 sequence-start schedule; schedule SHA-256 values are in the machine-readable [results record](research/miniature-results-2026-09-30.json).
- Validation policy: every next-token target is scored once in non-overlapping blocks of up to 128; each block's input begins at its preceding token. Test was evaluated only after all six final checkpoints existed and validation results were recorded.
- Runtime: native macOS/arm64, Python 3.14.7, MLX 0.32.1, NumPy 2.5.3, Tokenizers 0.23.2, PyArrow 25.0.1, MLX GPU device.
- Data manifest SHA-256: `f646d42e4fe9004b0c2217d3ee1474cecf975fc9e745efb1e8c846f0ef0348ef`.
- Tokenizer SHA-256: `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`.
- Train token-array SHA-256: `f93826094ca067bf417669ec05920f393ceb6760fed5a8f70a9c39f6744fc9d8`.
- Dense checkpoint SHA-256: `ef20410d75940e140be6937ac7b512b263f8c71b6d350255944a059066907a52`.
- Hybrid checkpoint SHA-256: `5d8e6714e872e6f6aa5798d703b2ba9829936cb38e7e868e95649d4c8801122c`.

The full-run and evaluator hashes, all six checkpoint hashes, paired seeds, schedule hashes, and per-seed validation/test metrics are recorded in [machine-readable results](research/miniature-results-2026-09-30.json). Full per-seed quantization output and derived summaries are in the [machine-readable quantization record](research/miniature-quantization-results-2026-09-30.json). The evaluation scripts strict-load each final checkpoint and verify its hash and tokenizer identity before scoring.

Raw data, checkpoints, schedules, and full logs remain local and ignored by Git. The data and run scripts are in [`experiments/miniature/`](../experiments/miniature/); use the manifest and checkpoint hashes above to match this record.

## Three-seed full comparison

All metrics are means across three seeds; parentheses show sample standard deviation. Paired differences are `dense − hybrid`, so a positive value favors the hybrid. Per-seed outcomes are shown below the aggregate table.

| Split and metric | Dense GQA | Shortconv + periodic GQA | Paired difference |
|---|---:|---:|---:|
| Validation loss (nats/token) | 4.51566 (0.00946) | 4.44606 (0.01292) | +0.06960 (0.01950) |
| Validation bits/UTF-8-byte | 1.63146 (0.00342) | 1.60632 (0.00467) | +0.02515 (0.00704) |
| Test loss (nats/token) | 4.52541 (0.01181) | 4.45382 (0.00866) | +0.07159 (0.01707) |
| Test bits/UTF-8-byte | 1.66132 (0.00433) | 1.63504 (0.00318) | +0.02628 (0.00627) |

| Seed | Validation loss: dense / hybrid | Test loss: dense / hybrid |
|---:|---:|---:|
| 42 | 4.51246 / 4.43595 | 4.52094 / 4.44630 |
| 43 | 4.50821 / 4.46061 | 4.51649 / 4.46329 |
| 44 | 4.52631 / 4.44161 | 4.53880 / 4.45187 |

The hybrid has lower validation and test loss in all three pairs. Its mean held-out test loss is about 1.58% lower; the paired improvement varies by seed, and three pairs are too few for a strong significance claim. Perplexity and bits per byte are transformations of the same token-level losses, not separate replications.

GPT-6.1 Sol Medium reviewed both the pilot and full-pair summaries. It recommends advancing this hybrid configuration as the provisional lead for quantization and N64 feasibility work, with dense GQA retained as the control. This is evidence about the two tested configurations under the fixed WikiText/token budget/evaluation setup—not a general architecture claim or proof that the mixer change alone caused the gain.

## Weight-only quantization retention

The frozen per-row quantizer was run on validation first and then, unchanged, on held-out test. Every rank-2 weight tensor was quantized per output row; one-dimensional RMSNorm vectors and row scales remain FP32. INT8 uses symmetric codes `[-127,127]`, INT4 uses `[-7,7]`, and both use max-absolute row scaling with ties-to-even rounding. Evaluation dequantizes weights and keeps all activations and computation in FP32 on MLX. Thus this measures weight-only quality retention and estimated weight payload, not integer inference, bit-exact N64 behavior, latency, or total resident memory.

Values below are mean NLL across three seeds. FP32 columns show sample standard deviation across seeds in parentheses; quantized columns show mean NLL and the mean same-checkpoint increase over FP32, with the sample SD of that paired increase in parentheses.

| Split | Variant | FP32 NLL | INT8 NLL (mean Δ from FP32) | INT4 NLL (mean Δ from FP32) |
|---|---|---:|---:|---:|
| Validation | Dense GQA | 4.51566 (0.00946) | 4.51575 (+0.00009 ± 0.00005) | 4.55463 (+0.03897 ± 0.00130) |
| Validation | Shortconv + periodic GQA | 4.44606 (0.01292) | 4.44612 (+0.00006 ± 0.00008) | 4.48692 (+0.04087 ± 0.00234) |
| Test | Dense GQA | 4.52541 (0.01181) | 4.52546 (+0.00005 ± 0.00006) | 4.56543 (+0.04002 ± 0.00196) |
| Test | Shortconv + periodic GQA | 4.45382 (0.00866) | 4.45391 (+0.00009 ± 0.00003) | 4.49516 (+0.04133 ± 0.00373) |

Estimated weight payload is 1,997,312 B (INT8) and 1,030,656 B (INT4) for dense GQA; for the hybrid it is 2,068,480 B (INT8) and 1,068,544 B (INT4). These estimates include byte-aligned packed rows, FP32 row scales, and the unquantized FP32 norm vectors. They exclude code, activations, recurrent/KV state, scratch, allocator overhead, and other runtime memory.

The hybrid's paired dense-minus-hybrid mean test advantage is +0.07159 nats/token in FP32, +0.07155 in INT8, and +0.07027 in INT4; every seed pair favors the hybrid in all three formats. INT4 retains about 98.2% of the FP32 mean test gap, while adding roughly 0.04 nats/token to both configurations. This is three paired seeds from one short-context WikiText setup, with unequal mixer parameter counts; it does not establish general architecture superiority. GPT-6.1 Sol Medium reviewed the distilled results and recommends advancing the hybrid provisionally to packed-weight N64 feasibility while retaining dense as the control. It judged Astra unnecessary for this gate; new implementation and hardware evidence are the limiting factors.

## Interpretation and next gate

This is a near-equal-total-parameter configuration comparison, not a matched-compute or equal-mixer-parameter comparison. The hybrid has 3.47% more total parameters, 7.57% more non-embedding parameters, and 22.74% more mixer parameters. Its lower losses cannot be assigned solely to the convolution/attention mix. The estimated 65.6% smaller recurrent/KV state excludes weights, temporary activations, code, and measured runtime cost.

Representative packed-weight SwiGLU FFN traces from all six miniature checkpoints and deterministic quantization edge fixtures completed at 4 MiB and 8 MiB under Ares; each map processed 1,152 records with zero dot mismatches and zero fixture mismatches or emulator warnings. The one-format resident-buffer gate now also passes for a frozen hybrid seed-42 INT8 pack. Its [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-4m-2026-10-01.md) and [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-8m-2026-10-01.md) capture the exact pack, ROM, logs, and remaining system heap. This is a planned workspace reservation under Ares, not a decoder allocation peak or physical hardware measurement. Next: build the prompt-to-token hybrid decoder and compare its logits/output against the host INT8 reference, with dense GQA as control. Physical N64+Expansion Pak+SummerCart64 calibration is still required. These results do not remove the limited corpus/seed evidence or justify a final architecture/runtime choice.
