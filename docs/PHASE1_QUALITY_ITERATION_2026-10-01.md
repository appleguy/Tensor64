# Tensor64 phase 1 quality iteration

**Date:** 2026-10-01  
**Purpose:** Compare the six frozen 10M-token checkpoints, train a longer same-shape candidate, then run a matched longer-budget dense control and integrate the provisional candidate into the N64 prompt demo.

## Current model configuration

The provisional demo checkpoint is `shortconv_periodic_gqa`, seed 42, trained from scratch for 49,999,872 tokens. Its host model has 2,002,048 parameters, vocabulary 8,192, width 128, six layers, four query heads / two KV heads, FFN width 256, context 128, and convolution kernel 3. The layer sequence is convolution, convolution, attention, convolution, attention, convolution. Training used FP32 parameters, MLX GPU, batch size 16, peak learning rate 0.001, 100 warmup steps, weight decay 0.1, and a cosine schedule over 24,414 steps. Training inputs, schedule, checkpoints, samples, and evaluation outputs are on the NVM volume.

The N64 demo pack stores rank-2 weights as symmetric per-row INT8 with FP32 scales and leaves rank-1 normalization tensors in FP32. Its 52 tensors occupy 2,073,808 bytes including metadata and alignment. This is weight-only quantization; N64 arithmetic uses the implementation's current INT8/FP32 paths, not the MLX weight-only evaluation's dequantized FP32 compute.

## Matched training-budget comparison

Both 50M runs are fresh seed-42 runs with the same dataset, tokenizer, batch schedule, batch size, context, number of steps, and optimizer/schedule settings. The schedule hash and `train.py` / `model.py` source hashes match. They have different parameter counts: dense GQA has 1,934,976 parameters; the hybrid has 2,002,048 (3.47% more), so this compares two model configurations, not only mixer type. The hybrid and dense schedule hash is `a1c6a06fcc99ab8bf0ca025ee1ae47e147a37ffc1acc88920540a22d18bd7219`.

| Configuration | Parameters | Training tokens | Validation NLL | Test NLL | Test perplexity |
|---|---:|---:|---:|---:|---:|
| Dense GQA, seed 42 | 1,934,976 | 49,999,872 | 3.969823 | 3.963573 | 52.645 |
| Shortconv + periodic GQA, seed 42 | 2,002,048 | 49,999,872 | **3.948806** | **3.945825** | **51.719** |

The hybrid test advantage is 0.017748 nats/token, about 1.8% lower perplexity. It survives INT8 weight-only quantization: test NLL is 3.945775 hybrid versus 3.963566 dense. INT4 test NLL is 4.034513 hybrid (+0.088688 versus its FP32 result) and 4.055962 dense (+0.092389). INT8 is therefore the current compact demo format; this result does not settle the final N64 quantization/runtime implementation.

The matched validation checkpoints show both models improve throughout this budget:

| Tokens seen | Dense GQA validation NLL | Hybrid validation NLL |
|---:|---:|---:|
| 0 | 8.99642 | 8.99753 |
| 8.19M | 4.54508 | 4.47847 |
| 16.38M | 4.30993 | 4.26903 |
| 24.58M | 4.16413 | 4.14878 |
| 32.77M | 4.06215 | 4.04447 |
| 40.96M | 3.99115 | 3.96995 |
| 49.15M | 3.96982 | 3.94882 |
| 50.00M | 3.96982 | 3.94881 |

The three-seed 10M comparison also favored the hybrid, but the 50M gap is modest and this longer comparison has only one paired seed. Continue treating the hybrid as the practical demo choice, not a settled architecture winner. Both variants' sampled output remains incoherent despite improved loss.

The exact paired 100-token host samples are retained on NVM at `/Volumes/NVM/AI Coding Projects/Tensor64/eval_outputs/miniature/quality-iterations/generated-samples-both-architectures-seed42-49999872-2026-10-01.jsonl`. For the 3-word prompt, the dense sample begins “In 1945 Japan, and the United States. … Hurricane Pelagas …”; the hybrid sample begins “In 1945 Japan, the United States, and the Australian Revolutionary War …”. These demonstrate article-like fragments, not useful text generation.

The earlier six-checkpoint comparison is in [`PHASE0_CHECKPOINT_SAMPLE_COMPARISON_2026-10-01.md`](PHASE0_CHECKPOINT_SAMPLE_COMPARISON_2026-10-01.md); overall miniature loss results are in [`PHASE0_MINIATURE_RESULTS.md`](PHASE0_MINIATURE_RESULTS.md).

## N64 integration and timing capture

The default interactive build now uses the 50M hybrid seed-42 INT8 pack and the matching 8,192-token tokenizer. Ares v148, native macOS/arm64 build, Expansion Pak / 8 MiB RDRAM:

- Loaded and validated the 2,073,808-byte model pack and all 52 tensor records.
- Reported requested live model/state memory of 2,289,776 bytes and 4,975,256 bytes free after decoding.
- Completed 100 top-k sampled tokens for `In 1945 Japan`; token IDs reproduce the logged FNV-1a hash `0962366d` when decoded offline with the pinned tokenizer.
- Mean decoder forward time was 13,532,891 CP0 ticks/token; token selection averaged 263,613 ticks, 1.95% of forward time. At the logger's 46.875 MHz guest counter, this is approximately 0.289 guest seconds for forward execution, or 0.294 including selection.

The captured N64 continuation begins “In 1945 Japan 's Isthmi Jamaica, which was based on the Chinese's mainland of the U.S. Navy. The war has a number of UNRA @-@ based …”. The 100-token decode completes, but the text is still incoherent. Counter-derived guest seconds are promising relative to the approximate 10-second target, but they are not calibrated physical-console throughput or full application latency; prefill, display work, longer histories, and actual hardware remain to measure.

See the [Ares sampled smoke report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-hybrid-seed42-50m-3word-8m-2026-10-01.md) and [raw capture log](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-hybrid-seed42-50m-3word-8m-2026-10-01.log). The smoke used autorun; controller input is not yet verified.

## Review and next phase

GPT-6.1 Sol Medium reviewed the 50M results and the matched dense control. Its conclusion: use the hybrid as the provisional demo model because of its modest held-out advantage, lower state cost, and completed N64 integration; do not call architecture selection final. A second paired seed is needed before any consequential architecture commitment. The review also recommends addressing usefulness before model scale:

1. Freeze a broader evaluation set and define the intended behavior, then inspect examples across prompt types and sampling seeds.
2. Test one deliberate data or training-recipe improvement at fixed shape and budget, using validation for iteration and reserving a fresh test set for a later final gate.
3. Before making an architecture commitment, run a second paired dense/hybrid seed at equal budget.
4. Diagnose INT4's larger penalty before choosing it over INT8 for deployment.
5. Keep the native macOS/NVM workflow and monitor machine-wide CPU during long runs. The two GPU training runs observed here stayed well under the user's 70% sustained CPU ceiling.

No parameter-scale increase or architecture lock-in was made in this phase. A higher-reasoning/Astra review is not yet warranted; the missing evidence is a controlled usefulness/data experiment and a replicated architecture pair.
