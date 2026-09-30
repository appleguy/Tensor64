# Tensor64 Phase 0 — first architecture report

**Updated:** 2026-09-30  
**Status:** evidence synthesis in progress; no target architecture or inference runtime selected.

## Current state

- `appleguy/Tensor64` is a private, non-fork GitHub repository. The initial brief and research log are committed. Config snapshots and this report are the next checkpoint.
- Development host: native macOS/arm64 on an M2 Ultra Mac Pro. Ares is installed, and the official libdragon MIPS GCC toolchain has finished building natively at `/Users/tech/.local/share/n64-toolchain`. The libdragon SDK integration and first ROM benchmarks are still pending. Ares is the functional/emulator-counter environment, not a source of silicon-calibrated wall-clock speed.
- The first x86-emulated container build failed inconsistently during compilation and has been stopped. No findings from that build are treated as measurements.
- HF model API metadata and publicly readable configs are pinned in [`model_configs/manifest.json`](research/model_configs/manifest.json). Raw config access is gated for several Meta/Google candidates, but their model cards expose useful architecture and evaluation information.

## What the N64 and SummerCart64 actually provide

The N64 has a 93.75 MHz VR4300, 4 MiB base RDRAM or 8 MiB with Expansion Pak, and an RSP with a vector unit organized as eight 16-bit lanes plus only 4 KiB DMEM and 4 KiB IMEM. The RSP must use DMA to move model tiles between RDRAM and local memory. That favors small, regular tiles and makes CPU/RSP data ownership, DMA, and synchronization part of each kernel's cost. See the [Nintendo 64 Programming Manual](https://ultra64.ca/files/documentation/nintendo/Nintendo_64_Programming_Manual_NU6-06-0030-001G_HQ.pdf) and [libdragon RSP DMA documentation](https://libdragon.dev/ref/rsp_8h.html).

SummerCart64 has 64 MiB SDRAM, 14 MiB of ROM-mapped flash, and an SD-card interface advertised at a peak of about 23.8 MiB/s. Its N64-side `SD_READ` command accepts a cartridge PI address and sector count; the documentation describes reading SD sectors into flashcart memory. Therefore, a model larger than the cart's resident SDRAM window can be paged into a rolling cartridge window. This addresses **total model capacity**, not **decode bandwidth**: active weights still have to reach the N64/RDRAM/RSP for each generated token unless a useful layer or block can remain cached. The 23.8 MiB/s figure is the SD/USB peak, not measured end-to-end inference throughput or the cartridge PI DMA rate. See [SummerCart64 memory map](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/01_memory_map.md), [N64 command protocol](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/02_n64_commands.md), and [hardware features](https://summercart64.dev/features.html).

An ideal packed 4-bit dense model moves `P/2` bytes of weights per decode token if all its active weights are fetched once per token. At the **advertised SD peak**, lower-bound SD time would be:

| Active parameters | Ideal INT4 bytes/token | SD-peak lower bound/token |
|---:|---:|---:|
| 5M | 2.5 MB | 0.10 s |
| 10M | 5 MB | 0.20 s |
| 25M | 12.5 MB | 0.51 s |
| 100M | 50 MB | 2.02 s |
| 230M | 115 MB | 4.64 s |

These are deliberately only byte-rate bounds. They assume perfect packing, no scale/metadata overhead, no latency, and the peak SD rate for every layer. They do **not** model SC64 SDRAM-to-N64 PI timing. A ROM-level benchmark can measure Ares' emulated PI path; a real SummerCart64 run is still required to establish the physical SD and PI paths.

### Can an emulator predict N64 performance?

**CEN64 is the closest cycle-model candidate; there is not yet a validated end-to-end performance simulator for this project.** CEN64 describes its goal as register-transfer-level, cycle-accurate N64 emulation, and its VR4300 implementation is worth evaluating for selected CPU/core timing cross-checks. That claim alone does not establish timing fidelity for a particular inference kernel or DMA schedule. At pinned commit [`e0641c8`](https://github.com/n64dev/cen64/tree/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076), the PI controller says it defers actual byte movement and copies the whole DMA only at completion; its DMA counter uses `bytes_to_copy / 2 + 100` with the comment “Assume ~2 bytes/clock?”. The inspected RI/RDRAM paths perform direct memory copies and do not establish a realistic arbitration/contended-bandwidth model. [CEN64 PI source](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/pi/controller.c), [CEN64 RI source](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/ri/controller.c), [CEN64 VR4300 pipeline source](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/pipeline.c).

**Ares is the practical homebrew execution environment, not a calibrated performance oracle.** libdragon recommends Ares for modern homebrew hardware compatibility, and Ares focuses on accuracy and preservation, but its project does not claim cycle-accurate timing. CP0/VI counters from an Ares run are reproducible guest-side measurements and useful for comparing code changes under a fixed emulator build; they must be labeled as emulator results. Prior-art Ares measurements establish emulator behavior rather than N64 silicon performance. [libdragon emulator guidance](https://libdragon.dev/ref/), [Ares project](https://github.com/ares-emulator/ares).

Neither CEN64 nor Ares has been shown to model Tensor64's full SummerCart64 SD→cart→PI→RDRAM path. Use Ares for functional development and exploratory guest measurements; investigate CEN64 for scoped timing experiments. Treat performance rankings as hypotheses until representative N64+SC64 measurements establish their accuracy, especially for DMA, contention, and streaming workloads. Do not infer validated full-system tokens/second from either emulator alone.

## Architecture and N64 cost comparison

Counts below distinguish a tied embedding/readout table from an untied copy. `INT4` is ideal packed size, in decimal MB. State estimates assume BF16 KV or the checkpoint's configured recurrent-state type and a 128-token context. They exclude program, activation buffers, alignment, quantization scales, and other runtime allocations. Matrix costs come from config/source dimensions and simple linear-layer formulas; residual counts are approximate when a public config is gated or a hybrid kernel has fused projections.

| Candidate | Architecture evidence | Unique / active parameters | Embedding/readout | Per-token state at 128 | Ideal INT4 active weights |
|---|---|---:|---:|---:|---:|
| MobileLLM-125M | Deep/thin; 30 layers, D=576, 9 Q/3 KV heads; shared embedding; 1T-token pretraining | 124.6M | ≈18.4M at 32k vocabulary¹ | 2.81 MiB KV | 62.3 MB |
| MobileLLM-R1.5-140M | 15 layers, D=576, 9 Q/3 KV, FFN=2048; shared 128k vocabulary | 140.25M | 73.73M (52.6%) | 1.41 MiB KV | 70.1 MB |
| MobileLLM-R1.5-360M | 15 layers, D=1024, 16 Q/4 KV, FFN=4096; shared 128k vocabulary | 359.43M | 131.07M (36.5%) | 1.88 MiB KV | 179.7 MB |
| SmolLM2-135M | 30-layer Llama-style deep/thin GQA; D=576, FFN=1536, V=49,152 | 134.52M | 28.31M (21.0%) | 2.81 MiB KV | 67.3 MB |
| LFM2.5-230M | 14 layers: 8 convolution + 6 GQA; D=1024, V=65,536 | 229.69M | 67.11M (29.2%); FFN ≈110.1M, conv ≈33.6M, attention ≈18.9M | ≈1.50 MiB attention KV + ≈32 KiB conv state | 114.8 MB |
| LFM2.5-350M | 16 layers: 10 convolution + 6 GQA; D=1024, V=65,536 | 354.48M | 67.11M (18.9%); FFN ≈226.5M, conv ≈42.0M, attention ≈18.9M | ≈1.50 MiB KV + ≈40 KiB conv state | 177.2 MB |
| Granite 4.0-H-350M | 32 layers: 28 Mamba2 + 4 GQA; D=768, V=100,352 | 340.33M | 77.07M (22.6%); shared FFN ≈151M, attention ≈6.3M, Mamba projections ≈106M | ≈21 MiB FP32 recurrent state + ≈0.5 MiB KV | 170.2 MB |
| Granite 4.0-350M | 28 full-attention GQA layers; D=1024, FFN=2048, V=100,352 | 352.38M | 102.76M (29.2%); FFN ≈176.2M, attention ≈73.4M | ≈3.50 MiB KV | 176.2 MB |
| Gemma 3-270M | 18 layers, MQA; 15 sliding-window (512) + 3 global; D=640, FFN=2048, V=262,144 | 268.10M | ≈167.77M (62.6%); Google reports about 170M embedding + 100M transformer | ≈2.25 MiB KV at ctx 128; local layers cap at 512 | 134.0 MB |
| OpenELM-270M | 16 layers; layerwise-changing head counts and FFN widths; D=1280, V=32k | 271.53M | 40.96M (15.1%); remainder is layerwise FFN/attention | ≈1.93 MiB KV | 135.8 MB |
| Qwen3-0.6B | 28 dense GQA layers; D=1024, FFN=3072, V=151,936 | ≈596.05M when tied | 155.58M (26.1%); FFN ≈264.2M, attention ≈176.2M | ≈14 MiB KV | 298.0 MB |
| Qwen3.5-0.8B (text path) | 24 layers: 18 Gated DeltaNet + 6 full attention; D=1024, FFN=3584, V=248,320 | ≈752.39M text stack² | 254.28M (33.8%); FFN ≈264.2M, full attention ≈31.5M, DeltaNet projections ≈202.4M | ≈18 MiB FP32 linear-attention state + ≈1.50 MiB KV | 376.2 MB |
| MobileMoE-S | 20 layers, D=768, GQA, 60 experts/top-4 plus one shared FFN; V=128,256 | 1.263B total; 272M active | ≈98.5M tied table; active/token includes selected experts | ≈2.50 MiB KV | ≈136 MB active/token; ≈632 MB all weights |

¹ The original MobileLLM card reports model dimensions and parameter total, while its unauthenticated config endpoint is gated. The 32k vocabulary/1536 FFN decomposition is the formula-derived fit to the reported 124.6M total, not a downloaded config. ² The Qwen3.5 safetensors contains 752,393,024 language-model parameters, 100,592,896 visual parameters, and 20,452,864 MTP parameters. The text-path figure excludes vision and MTP. A single-token N64 runtime can omit the MTP head unless a separately justified multi-token method uses it.

**A tied embedding still costs a full output projection.** It stores one `vocab × D` matrix but generation reads/multiplies across all vocabulary rows to form logits. At 270M, Gemma 3 spends roughly 63% of its model on the embedding/output table; Qwen3.5 text spends about 34%. Reducing the Tensor64 tokenizer vocabulary therefore saves both stored bytes and decode work. Conversely, token throughput alone will be misleading: evaluate useful decoded characters/bytes per second as well as tokens/second.

**Recurrent does not mean small.** At the released Granite-H dimensions, each Mamba2 layer's recurrent tensor is `48 heads × 32 head_dim × 128 state × 4-byte FP32` = 0.75 MiB; 28 such layers use about 21 MiB. Qwen3.5's linear-attention state is `16 × 128 × 128 × 4` bytes per layer = 1 MiB; across 18 layers it is about 18 MiB. Both exceed N64 RDRAM before weights, KV, code, and activations. A descendant would need much smaller state dimensions and a tested low-precision state representation. LFM2's bounded convolution cache is attractive by comparison, but its convolutions still need a measured RSP/CPU kernel.

**Tied checkpoints can carry duplicate bytes.** Qwen3-0.6B declares tied embeddings, but its published safetensors file contains both `lm_head.weight` and `model.embed_tokens.weight`: 751.63M stored tensor elements versus ≈596.05M unique model parameters after tying. A Tensor64 export should canonicalize tied tensors and not pay for the duplicate. Cost models here report unique active weights for that reason.

## Published language-quality evidence

Published scores demonstrate capability, not architecture alone. The released checkpoints differ in training token budgets, data mixtures, instruction tuning, distillation, reasoning recipes, prompt formats, and harnesses. We will preserve the source's base/instruct and evaluation-mode labels and run a common local evaluation before attributing a win to architecture.

### Same-card or same-evaluation evidence

| Comparison | Evidence | How to read it |
|---|---|---|
| MobileLLM-R1.5 reasoning cohort | On one model card, MATH500 / GSM8K / LiveCodeBench-v6: R1.5-140M = 16 / 8.3 / 1.5; Gemma-3-270M-IT = 6.8 / 8.4 / 0; R1.5-360M = 63.4 / 52.8 / 8.6; SmolLM2-360M-IT = 3.4 / 8.1 / 0.7; Qwen3-0.6B = 73.0 / 79.2 / 14.9. The card specifies 0-shot MATH/GSM and 0-shot LiveCodeBench with 16 runs. | This is a useful reported cohort, but the 360M value reflects R1.5's reasoning-focused post-training; it is not a controlled architecture ablation. Qwen3-0.6B is near the top at the price of 36T pretraining tokens and much larger state. [MobileLLM-R1.5 card](https://huggingface.co/facebook/MobileLLM-R1.5-360M) |
| LFM2.5 / Granite / Qwen3.5 instruct table | LiquidAI's same-card table reports (GPQA Diamond / MMLU-Pro / IFEval): LFM2.5-230M 25.41 / 20.25 / 71.71; LFM2.5-350M 30.64 / 20.01 / 76.96; Granite-H-350M 22.32 / 13.14 / 61.27; Granite dense 350M 25.91 / 12.84 / 53.48; Qwen3.5-0.8B 27.41 / 37.42 / 59.94. | Same card, not necessarily a single harness or equivalent post-training. It suggests LFM2.5's instruction following is unusually strong at 230–350M; Qwen3.5's reasoning/knowledge scores are higher in other modes but it is 0.8B and has a different hybrid. [LFM2.5 evaluation table](https://huggingface.co/LiquidAI/LFM2.5-230M) |
| Granite dense vs hybrid | IBM's same-card instruct comparison at 350M: MMLU 35.01 vs 36.21, MMLU-Pro 12.13 vs 14.38, GSM8K 30.71 vs 39.27, HumanEval 39 vs 38, IFEval average 55.4 vs 61.63 (dense vs H). Its base card describes a matched four-stage 15T-token schedule for both shapes. | The strongest current evidence that a hybrid can help at fixed family/size/training scale; the H model is not uniformly better on every math/code benchmark. Do not infer the same result from state size alone. [Granite H instruct card](https://huggingface.co/ibm-granite/granite-4.0-h-350m), [Granite base card](https://huggingface.co/ibm-granite/granite-4.0-350m-base) |
| MobileMoE-S base vs dense baselines | Meta re-evaluates base checkpoints under identical greedy `lm-eval` settings across 14 benchmarks: average 46.5 for MobileMoE-S (272M active/1.3B total), 39.3 for SmolLM2-360M, 33.5 for Gemma3-270M. MMLU 5-shot: 43.7 / 25.2 / 26.7; GSM8K 8-shot: 36.2 / 5.3 / 1.8. | This is unusually useful common-harness evidence for sparse capacity. It does not establish a cartridge-storage advantage: INT4 total footprint is 0.68 GB, routed experts are large/random reads, and active weights are still about 136 MB per token. [MobileMoE-S base card](https://huggingface.co/facebook/MobileMoE-S-Base) |
| MobileMoE-S INT4 QAT | Same QAT card: 14-task average 43.9, vs 45.5 for its 1.1B-active MobileLLM-Pro INT4 comparison; MobileMoE-S GSM8K 8-shot = 42.9. Authors note the released exact QAT weights include a small self-identity fine-tuning step beyond the report's QAT checkpoint. | Evidence that QAT keeps much of the base score, but model remains hundreds of times beyond N64 weight bandwidth/capacity. [MobileMoE-S QAT card](https://huggingface.co/facebook/MobileMoE-S-QAT) |
| Qwen3.5 thinking-mode results | The card reports non-thinking MMLU-Pro 29.7 and IFEval 52.1; its thinking mode reports MMLU-Pro 42.3, GPQA 11.9, IFEval 44.0. | Keep thinking and non-thinking scores separate. Extra generated reasoning tokens may improve accuracy but directly worsen generated text per second and user latency. [Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B) |

### Training scale and evidence gaps

| Model | Published pretraining scale / recipe note |
|---|---|
| MobileLLM-125M | 1T tokens; model card reports 30 layers and shared embedding. |
| MobileLLM-R1.5-140M / 360M | Reasoning-centric post-training and on-policy distillation; R1.5 card highlights gains over R1 at identical nominal size. Raw architecture configs are gated, but card dimensions are public. |
| SmolLM2-135M | 2T curated pretraining tokens; [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M). |
| LFM2.5-230M / 350M | 28T tokens; hybrid architecture plus extended pretraining and reinforcement learning; [230M card](https://huggingface.co/LiquidAI/LFM2.5-230M). |
| Granite 4.0-350M / H-350M | Base models: 10T + 2T + 2T + 0.5T stages (14.5T by stage sum, described as about 15T). Instruct models add SFT/RL/merging; [Granite base card](https://huggingface.co/ibm-granite/granite-4.0-350m-base). |
| Gemma 3-270M | 6T tokens; gated weight/config access; public [Google announcement](https://developers.googleblog.com/en/introducing-gemma-3-270m/) and [model card](https://huggingface.co/google/gemma-3-270m). |
| OpenELM-270M | About 1.8T tokens, with released data processing/training framework; [paper and model card](https://huggingface.co/apple/OpenELM-270M-Instruct). |
| Qwen3-0.6B | 36T tokens reported in the MobileLLM-R1.5 comparison; this dwarfs the 1T MobileLLM control. |
| Qwen3.5-0.8B | The base card exposes architecture and benchmark results but no total pretraining token budget was located in the inspected public card. |
| MobileMoE-S | Four-stage pretraining/midtraining/SFT/QAT recipe; card provides matched base and quantized evaluations. Full training-token total was not available in the inspected card. |

## What prior art changes in our design

### Legend of Elya — MIT; emulator findings only

The current inspected source is pinned at `ed807ee64964851984ca9d0e9eab65dfc43d17ad`. Reusable ideas are tiled RSP matvec, lane-permuted offline weights, asynchronous PI DMA, CPU/RSP epilogue overlap, CP0/VI rate measurement, and token-exact oracle comparisons. Do not reuse its runtime/model assumptions as the Tensor64 architecture.

- Its Ares 147 probe reports RSP INT8 at 266M CP0 ticks vs CPU INT8 at 1,275M for the same 16-token workload (4.79× in that shape), with matching tokens. It reports the RSP ternary kernel 12% slower than RSP INT8 after identical FP16-scale decode optimization, despite 3.74× fewer weight bytes, because two-bit unpacking added vector instructions. This is direct warning that low-bit storage does not imply faster N64 execution. [RSP findings](https://github.com/Scottcjn/legend-of-elya-n64/blob/ed807ee64964851984ca9d0e9eab65dfc43d17ad/docs/N64_RSP_FINDINGS.md)
- Slicing the RSP matvec into chunks so the CPU applies block scales while the next RSP chunk runs improved an Ares-only rate from 2.184 to 3.026 tokens/s (+38.6%), with identical output. [F-R026](https://github.com/Scottcjn/legend-of-elya-n64/blob/ed807ee64964851984ca9d0e9eab65dfc43d17ad/docs/N64_RSP_FINDINGS.md#f-r026-the-epilogue-now-runs-under-the-rsp--131x-bit-exact-no-ucode-change)
- Cartridge PI tests in Ares reported around 5.1 MiB/s for 160 KiB slices, but the repo flags a roughly 2× unexplained size-dependent rate discrepancy; ares also does not emulate RDRAM arbitration. The 92% hidden expert-transfer result used a corrected real cart PI address but remains emulator/model-path evidence, not SC64 SD performance. No number here substitutes for an SC64 on a physical N64. [rate and DMA findings](https://github.com/Scottcjn/legend-of-elya-n64/blob/ed807ee64964851984ca9d0e9eab65dfc43d17ad/docs/N64_RSP_FINDINGS.md#f-r027-the-expert-dma-hides--92-of-the-stall-disappears-under-a-token)
- Offline permutation reduced one Ares expert-switch path from 160.6 ms to 37.4 ms while preserving the six tested outputs. A Tensor64 weight format should store tiles in the RSP's consumption order and carry a strict format/version/fingerprint check. [F-R032](https://github.com/Scottcjn/legend-of-elya-n64/blob/ed807ee64964851984ca9d0e9eab65dfc43d17ad/docs/N64_RSP_FINDINGS.md#f-r032-pre-permuted-expert-blobs--the-161-ms-swap-becomes-37-ms-and-the-involution-is-fenced-off)

### Colibri — Apache-2.0; concepts, not its OS/GPU I/O mechanisms

The inspected source is pinned at `ce370e87d7b623d7759b52ec2007d75fc5b0e87e`. Adopt an explicit lease/lifetime rule for any RDRAM weight slot: active tiles cannot be evicted; prefetch is advisory; demand miss and completed prefetch hit are separate counters. Record layer/expert route traces and measure actual lead before choosing cache capacity. Keep prefetch-only (same model/token IDs) distinct from cache-aware routing (different chosen experts and a separate quality evaluation). See [`expert_store.h`](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/c/expert_store.h), [routing telemetry](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/docs/routing-telemetry.md), and [cache-aware routing controls](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/docs/CACHE_ROUTE.md).

Colibri's corrected experiment is a methodological lesson, not an N64 bandwidth estimate: separate storage from compute, keep outputs token-exact, interleave cold arms, and report medians/raw results. On a different host/storage system, 20.3 seconds of expert reads were only 5% of a 408.8-second full turn because matmul dominated. The bottleneck can move with hardware and workload. [Colibri expert-I/O experiment](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/docs/experiments/dsv41-expert-io-2026-09-14.md)

Both repositories have licenses/notices that must be preserved if code is borrowed; their model weights and training data have separate provenance terms.

## Current architecture direction — a test shortlist, not a decision

1. **LFM2-like convolution + periodic GQA is the leading hybrid hypothesis.** The 230M/350M evidence gives a useful separation between short bounded conv state and six conventional attention layers. A much smaller descendant could trade a reduced 4k–16k vocabulary, low channel count, and short context against only 1–2 attention layers. We still need to benchmark the actual depthwise-conv and state update on CPU/RSP.
2. **Deep/thin GQA Transformer is the strongest control.** MobileLLM/SmolLM2 show that deeper, thinner networks, tied embeddings, and GQA remain competitive at small scale. Dense layer order is easy to stream and the state is predictable; KV grows with context, but at a deliberately short N64 context it may be affordable.
3. **Tiny sparse MoE is a mandatory storage-hierarchy experiment.** MobileMoE-S validates that active-vs-total size can improve common-harness quality, but 272M active parameters still imply about 136MB of ideal INT4 traffic per generated token. A Tensor64 MoE must be orders smaller, use contiguous expert blobs, and demonstrate that router-selected pages arrive early enough to hide. Test top-1/top-2 and hot-expert placement against the dense control.
4. **Do not promote the released Mamba2/DeltaNet dimensions.** Their persistent state alone exceeds available N64 RDRAM. Their descendant is only viable if a matched experiment shows that a much smaller state preserves quality and the recurrent update maps efficiently to the RSP.
5. **A shared/recurrent Transformer block is a useful orthogonal comparison.** MobileLLM's block-sharing result motivates comparing fewer physical matrices with repeated block application. It trades storage and weight traffic for extra sequential compute; the N64's actual bottleneck will decide.

Current vocabulary experiments should compare 4k, 8k, and 16k tokenizers on the same training corpus and byte-level decoding metrics. This is a starting grid, not a selected vocabulary. Keep context length short (initially 64/128) until state memory and prompt-processing are measured.

## Initial N64 microbenchmark evidence and limits

We have not yet built a Tensor64 ROM. The native compiler toolchain is ready, but libdragon SDK integration remains. The useful prior-art benchmark baseline above is from Legend of Elya under Ares: its 6.36M ternary model sustains about 2.18 tokens/s without CPU/RSP overlap and 3.03 tokens/s with overlap in one 16-token Ares run; its RSP INT8 kernel was 4.79× faster than its CPU INT8 path in one matched shape, while RSP ternary was slower than RSP INT8. These are Ares emulator results, not N64 silicon numbers and not yet a fair candidate architecture comparison.

First Tensor64 ROM benchmarks, once the native libdragon SDK is installed:

1. CP0-timed CPU vs RSP INT8, INT4, and ternary dot/GEMV at several input/output tile sizes, with host-oracle exactness checks.
2. RDRAM↔RSP DMEM DMA and tile reuse; measure complete transfer + compute + output epilogue rather than arithmetic alone.
3. Short depthwise convolution and small recurrent-state update on CPU vs RSP, at candidate widths 64/128/256/512.
4. PI ROM→RDRAM sequential transfers, sizes 4 KiB–1 MiB, with aligned/boundary sweeps and overlap; label as Ares timing.
5. Ares timer/counter calibration and build/ROM identity. The SC64 SD→cart and cart→N64 measurements require an SC64 and physical N64; the SC64 hardware's 23.8 MiB/s advertised SD peak will remain a spec-only input until then.

Measure counters, bytes, output hashes, and medians. First compare kernels at matched matrix shapes and correctness, then translate candidates' exact layer shapes into full per-token estimates. Report generated UTF-8 bytes/s alongside token/s in any model run.

## Decision gate and next work

We do **not** yet have enough evidence for `MODEL_ARCHITECTURE_DECISION.md`. The shortlist points to (A) LFM-style conv+GQA and (B) deep/thin dense GQA as matched training candidates, with (C) a tiny sparse model and (D) shared-block variant as controls. The scale must be derived from native CPU/RSP/PI measurements, not preselected as 5M/15M/50M.

Next, in order:

1. Integrate the finished native macOS `mips64-elf` toolchain with libdragon and produce a minimal Ares-booting Tensor64 ROM.
2. Measure the five primitive groups above and attach raw logs, compiler/source revisions, Ares version, and code/binary hashes.
3. Replace current formula estimates with an executable cost calculator, including INT8/4/3/2 packing overhead, tile traffic, state, and a distinct SD-vs-PI path.
4. Choose a feasible active-byte/compute budget from those measurements.
5. Train matched miniatures with common tokenizer/data/token budget and architecture ablations. Compare held-out perplexity, instruction following, small knowledge/reasoning tasks, quantization retention, bytes/s and chars/s.
6. Only then write the architecture decision gate and choose a runtime.

## Primary sources and snapshot notes

- N64 hardware and programming: [Nintendo 64 Programming Manual](https://ultra64.ca/files/documentation/nintendo/Nintendo_64_Programming_Manual_NU6-06-0030-001G_HQ.pdf); [libdragon API/docs](https://libdragon.dev/ref/).
- SummerCart64: [features](https://summercart64.dev/features.html), [memory map](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/01_memory_map.md), [N64 commands](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/02_n64_commands.md).
- Model sources: pinned configs and revisions in [`model_configs/manifest.json`](research/model_configs/manifest.json); model cards linked in the tables. Original MobileLLM paper: [arXiv:2402.14905](https://arxiv.org/abs/2402.14905); OpenELM paper: [arXiv:2404.14619](https://arxiv.org/abs/2404.14619); MobileLLM-R1: [arXiv:2509.24945](https://arxiv.org/abs/2509.24945); MobileMoE: [arXiv:2605.27358](https://arxiv.org/abs/2605.27358).
- Native toolchain path follows libdragon's [official installation instructions](https://github.com/DragonMinded/libdragon/wiki/Installing-libdragon), which explicitly support source builds on macOS Apple Silicon. The x86 Docker attempt was abandoned at the user's direction.
