# Tensor64 Phase 0 — architecture and hardware feasibility report

**Updated:** 2026-09-30  
**Status:** matched tiled INT8 GEMV, packed INT4 decoder candidate, per-row scales, and complete width-128 SwiGLU reference captured under Ares; fixed weight-only INT8/INT4 miniature retention measured on native macOS/MLX; three paired miniature runs and test evaluation complete, with shortconv/periodic GQA provisionally leading; representative packed-model feasibility and physical N64/SC64 calibration remain; no production architecture or inference runtime selected.

## Current state

- `appleguy/Tensor64` is a private, non-fork GitHub repository. The initial brief and research log are committed. Config snapshots, the Phase 0 report, a first ROM benchmark record, and a gate memo are present in the working tree.
- Development host: native macOS/arm64 on an M2 Ultra Mac Pro. The official libdragon SDK and MIPS GCC toolchain are integrated natively at `/Users/tech/.local/share/n64-toolchain`. The bootable benchmark ROM now includes matched tiled CPU/RSP INT8-value GEMV and has completed a full Ares v148 run. Its raw capture and derived summary are in [`benchmarks/n64/results/`](../benchmarks/n64/results/). Ares is the functional/emulator-counter environment, not a source of silicon-calibrated wall-clock speed.
- The first x86-emulated container build failed inconsistently during compilation and has been stopped. No findings from that build are treated as measurements.
- HF model API metadata and publicly readable configs are pinned in [`model_configs/manifest.json`](research/model_configs/manifest.json). Raw config access is gated for several Meta/Google candidates, but their model cards expose useful architecture and evaluation information.

## First native ROM baseline

The ROM was built on native arm64 macOS with libdragon `e356bf3` and GCC 16.2.0, then run in native Ares v148. Its SHA-256 is `9f15ac39af456a5feeafa916ac367263bf670a3381b86d9f7a195bab76fe00ec`; the guest counter runs at 46.875 MHz. The captured log includes a completion marker and checksums. A compact, reproducible summary is [`ares-v148-native-macos-arm64-2026-09-30.md`](../benchmarks/n64/results/ares-v148-native-macos-arm64-2026-09-30.md); the adjacent `.log` is the raw record.

| Workload | Ares guest-counter result | What it establishes |
|---|---:|---|
| Scalar VR4300 C, signed INT8 dot | ≈0.985M MAC/s across five N sizes; each sample processes 65,536 distinct MACs | Baseline for this compiler/code shape in Ares, not an optimized model kernel or a hardware prediction |
| CPU FP32 vs RSP Q16.16 4×4 transform proxy | 423,620 vs 71,454 ticks per 32,768 MACs; 5.93× interval ratio | This particular compute-heavy proxy favors RSP in Ares. Arithmetic differs, RSP input-load time is outside the interval, and one-input correctness is not language-model numerical validation |
| RSPQ DMEM transfers | ≈1.5k ticks per 32–512-byte command+wait | Small transfer requests are dominated by this queue/synchronization path; not raw DMA latency or a sustained tile schedule |
| ROM→RDRAM PI reads | ≈5.26 MB/s decimal for 16 KiB–1 MiB; one distinct 1 MiB source offset | Linear guest-time behavior for this ROM path in Ares; not SC64 SD bandwidth, real PI timing, or contended bandwidth |

These initial measurements establish the emulator baseline and benchmark plumbing. They do not establish physical N64 throughput or end-to-end tokens/s. The later matched GEMV capture below provides the first shape-matched CPU/RSP primitive comparison, still under Ares.

## Matched tiled INT8 GEMV follow-up

The ROM compares signed-INT8 values on CPU and RSP for six projection, QKV, FFN, and output-head shapes. The RSP widens the full weight matrix to signed INT16 outside the measured invocation, then executes all 2 KiB weight tiles in a single RSPQ command. The full INT8 capture ran under Ares with 8 MiB Expansion Pak memory. The ROM checks for the Expansion Pak and skips the 8K vocabulary head on 4 MiB systems. A later 4 MiB capture ran the packed INT4 head, described below; the full INT8 comparison harness was not rerun in 4 MiB mode.

| Shape | MACs | CPU INT8 uncached median | RSP invocation median | CPU/RSP ratio in Ares |
|---|---:|---:|---:|---:|
| 64×64 projection | 4,096 | 31,098 ticks | 11,626 ticks | 2.67× |
| 384×128 QKV | 49,152 | 371,139 ticks | 95,905 ticks | 3.87× |
| 512×128 FFN expansion | 65,536 | 494,795 ticks | 127,166 ticks | 3.89× |
| 128×512 FFN contraction | 65,536 | 492,692 ticks | 106,772 ticks | 4.61× |
| 256×256 projection | 65,536 | 493,359 ticks | 113,228 ticks | 4.36× |
| 8,192×256 output head | 2,097,152 | 15,775,284 ticks | 3,542,633 ticks | 4.45× |

Across 30 shape/pattern records, seven CPU/RSP result paths matched an independent int64 reference with no mismatches, including signed extreme patterns. The invocation interval includes activation ownership invalidation/preparation, RSPQ dispatch, activation and weight DMA, tiled RSP compute, output DMA, and synchronization. Full-matrix INT8→INT16 weight expansion is setup work outside that interval. The raw record, build SHA, parser, and complete median table are documented in [`ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md).

The matched INT8 RSP ELF uses 3,680 bytes (`0xe60`) of the 4 KiB DMEM: 512 bytes of shared RSPQ data, a 32-byte overlay header, and 3,136 bytes of GEMV saved state. The final INT4 candidate adds 32 bytes of vector constants, so its image is 3,712 bytes and leaves 384 bytes. The saved state contains the 2 KiB weight tile, 1 KiB activation, and 64-byte output area. The packed kernel reuses that scratch instead of adding a second tile. GPT-6.1 Sol recommended this layout and per-row scales before group64/group32.

This supports a provisional RSP assignment for dense GEMV in the Ares prototype. It does not demonstrate an equivalent physical N64 speedup, packed INT4 performance, complete-layer benefit, or architecture quality. The final log completed with no Ares cache-coherency or memory-expansion warnings.

## Initial packed INT4 scalar-decoder capture

The initial prototype stores signed two's-complement INT4 (−8…7), low-column nibble first, widens signed INT8 activations to INT16, and accumulates in int32 without saturation. It DMA-loads 512 packed bytes into the existing 2 KiB RSP weight scratch, then uses scalar GPR extraction and eight MTC2 lane writes per vector before the RSP dot operation. This initial overlay is 3,680/4,096 DMEM bytes, leaving 416 bytes; the later final candidate uses 3,712 bytes.

The native Ares v148 4 MiB run completed with no cache/memory warnings. All 30 CPU/RSP shape-pattern records had zero mismatches against the independent int64 oracle. The packed 8K×256 head occupies 1 MiB and ran as 32 commands of 256 rows. This establishes fit of this benchmark allocation in Ares's 4 MiB map, not full model fit or hardware timing. Report and raw capture: [`gemv-i4 4 MiB summary`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.md).

| Shape | CPU packed INT4 | RSP packed INT4 invocation | Same-run widened-INT8 RSP | RSP I4/I8 ratio |
|---|---:|---:|---:|---:|
| 64×64 projection | 55,674 | 25,321 | 11,793 | 2.15× |
| 384×128 QKV | 665,572 | 264,956 | 95,999 | 2.76× |
| 512×128 FFN expansion | 886,927 | 352,738 | 127,233 | 2.77× |
| 128×512 FFN contraction | 885,886 | 330,832 | 106,768 | 3.10× |
| 256×256 projection | 886,357 | 337,767 | 113,202 | 2.98× |

This initial packed RSP invocation is 2.15–3.10× slower on common shapes even though it transfers one quarter the bytes of the widened-INT8 RSP tile (half the bytes of compact INT8 source weights). The CPU packed path is about 1.8× slower than CPU INT8. Its 8K head was not yet compared against equally segmented INT8. No scales, SwiGLU, activation requantization, or complete FFN block are included.

GPT-6.1 Sol then recommended the bounded vector-sign-extension experiment and an equally segmented head comparison. Those measurements are complete and the decision is recorded in the [Phase 0 decision memo](PHASE0_DECISION_MEMO.md) and [N64 benchmark record](../benchmarks/n64/README.md).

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
| Qwen3.5-0.8B (text path) | 24 layers: 18 Gated DeltaNet + 6 gated full attention; D=1024, FFN=3584, V=248,320 | ≈752.39M text stack² | 254.28M (33.8%); FFN ≈264.2M, full attention ≈44.0M, DeltaNet projections/convolution ≈189.8M | ≈18 MiB FP32 recurrent state + ≈0.63 MiB minimum conv history (0.84 MiB Transformers cache) + ≈1.50 MiB KV | 376.2 MB |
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

## Matched-GEMV review and limits

The ROM boots, guest counters work, source-asset PI checks pass, and repeatable benchmark records can be captured. The CPU scalar loop was corrected to use disjoint slices after an earlier version allowed repeated identical calls to be optimized away. The full-asset PI case correctly uses one distinct offset. Q16.16 transform conversion was checked against one CPU transform input. The matched GEMV uses an independent int64 oracle and checks every output row rather than relying only on checksums.

The comparison still has important gaps. INT8 full-weight expansion is allocated and performed outside that timed invocation; it is not the packed format a deployed model needs. The original unscaled packed INT4 primitive was measured with a same-run widened-INT8 control; the later per-row reference adds scales and an FP32 epilogue on two FFN shapes, but neither capture has activation requantization, SwiGLU, layer normalization, attention/state update, or multiple-layer scheduling. Packed INT4 remains slower in Ares despite lower weight bytes. RSPQ DMA records include command and waiting overhead; there is no concurrent CPU/RSP/PI test. Ares is the functional environment for iteration, not evidence of physical N64 timing. The inspected CEN64 version's PI timing is heuristic and does not supply the missing SC64 streaming calibration (see emulator section above).

## Decision gate and next work

**Gate status: the complete width-128 SwiGLU reference runs under Ares with both 4 MiB and 8 MiB RDRAM; the three-seed miniature and frozen weight-only INT8/INT4 retention checks are complete.** The short-convolution/periodic-GQA configuration wins all three paired WikiText validation and test comparisons, and remains ahead after per-row INT8 and INT4 quantization; it advances provisionally to packed-weight N64 feasibility while dense GQA remains its control. This is evidence for two particular configurations, with the hybrid carrying 7.57% more non-embedding and 22.74% more mixer parameters, not a general architecture selection. The FP32-compute retention check adds almost no loss for INT8 and about 0.04 nats/token for INT4; it does not measure integer inference. In both SwiGLU configurations the INT4 complete path is 2.18× widened INT8; 10 gate/up/down dot checks have zero mismatch and eight explicit ties-to-even checks pass. In the 8 MiB run, the three scale/bias epilogue loops are 4.31% of INT4 and 9.65% of widened INT8; removing them at zero cost caps isolated-path speedup at 1.045×/1.107×. SiLU/product plus dynamic max/requantization adds 10.90%/23.92%, but optimizing that larger boundary changes the numerical contract. These measurements keep CPU FP32 as the reference and do not justify fixed-point fusion yet. The SwiGLU fixtures are synthetic, INT8 reconstruction is nearly exact by construction, and no intermediate tie/clip/zero vector occurs; they do not establish packed-model execution or physical N64 performance. The 4 MiB run establishes only that this benchmark allocation completes in Ares's base-RDRAM map. No production architecture or runtime has been selected. See the [matched-miniature results](PHASE0_MINIATURE_RESULTS.md), [8 MiB complete-block report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.md), [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.md), and [source-backed model-cost calculator](research/MODEL_COST_CALCULATOR.md); modeled traffic remains distinct from measured transfer performance.

The corrected source-model matrix accounting matches published unique parameter counts within 0.04%. Adding the gated output projection to Qwen3.5's full-attention column corrects an earlier component split: its gated attention is about 44.0M parameters and its Gated DeltaNet matrices/convolution about 189.8M. Its text-only total remains ≈752.34M versus 752.39M reported. At context 128, the mathematical minimum is ≈18 MiB FP32 recurrent state + 0.63 MiB conv history + 1.50 MiB KV (20.13 MiB total). The current Transformers cache instead allocates a kernel-sized 0.84 MiB conv buffer, for 20.34 MiB; the calculator uses this source buffer size in its state-update traffic estimate. The calculator now also has a source-card MobileMoE-S profile: it reconstructs 1,263.34M stored and 272.44M active matrix parameters, close to the card's 1.3B/272M rounded totals. At context 128, its default INT4/group-32/2-byte-scale representation estimates 713.8 MB stored and 156.4 MB of active weights per token (plus 2.5 MiB KV); the earlier 632 MB total and 136 MB active figures are ideal 4-bit payloads with no scales. This estimates storage traffic only and does not establish a useful N64 MoE speed or routing advantage. A hypothetical 8K-vocabulary, quarter-width, half-depth grid illustrates that a LFM2-style descendant can keep estimated state much lower than Granite-H, while Granite-H still carries much higher estimated recurrent-state read/write traffic. These are untrained shapes and do not establish a quality or throughput ranking. Published-size Mamba2/DeltaNet state is not a feasible direct target; the small descendant hypothesis remains open.

The trained miniature SwiGLU FFN trace benchmark now runs on both 4 MiB and 8 MiB Ares maps with explicit quantization edge fixtures. Each run processes all 1,152 expected records with the exact 6,839,040-byte trace asset, zero dot mismatches, zero fixture mismatches, and no emulator warnings; per-format timing medians agree across the maps within 0.02%. See the [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-4m-2026-10-01.md) and [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-8m-2026-10-01.md). This closes the traced FFN and bounded quantization-fixture exercise only: one-format whole-model residency, full decoder/token timing, and physical calibration remain open.

Next, in order:

1. Export the frozen hybrid checkpoint in one deployment format and measure its resident weight, scale, decoder-code, activation, state, scratch, and staging memory against the 4 MiB and 8 MiB maps.
2. Build the first prompt-to-16-token hybrid decoder using that one-format pack and compare each result with an ordered host reference; retain dense GQA as a control.
3. Record per-token end-to-end timing against the approximate 10-seconds-per-token budget; profile projection and decode cost before considering fixed-point fusion. Revisit group64/group32 only if representative quality or activation-range data justify groupwise rescaling.
4. If available, run the same ROM on physical N64+Expansion Pak+SummerCart64. Calibrate console execution, SD staging, cartridge PI reads, and useful overlap separately from Ares.
5. Advance the measured hybrid and dense control through representative packed-weight execution, complete-block memory/cost accounting, and calibration. Add a capacity-matched dense control only if the next decision requires isolating mixer effects; keep tiny sparse MoE as a separate storage/routing control.
6. Use GPT-6.1 Sol Medium to review distilled foundational choices. Ask for Astra/higher reasoning if a fixed-point limb/bounds proof becomes necessary or final quality, memory, and calibrated hardware results conflict.
7. Choose architecture and inference runtime only after representative quantized execution, deployment memory/cost, and physical calibration support the decision.

## Primary sources and snapshot notes

- N64 hardware and programming: [Nintendo 64 Programming Manual](https://ultra64.ca/files/documentation/nintendo/Nintendo_64_Programming_Manual_NU6-06-0030-001G_HQ.pdf); [SGI RSP Programmer's Guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf); [NEC VR4300 User Manual](https://hack64.net/docs/VR43XX.pdf); [libdragon API/docs](https://libdragon.dev/ref/).
- SummerCart64: [features](https://summercart64.dev/features.html), [memory map](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/01_memory_map.md), [N64 commands](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/02_n64_commands.md).
- Model sources: pinned configs and revisions in [`model_configs/manifest.json`](research/model_configs/manifest.json); model cards linked in the tables. Qwen3.5 cost dimensions follow the [Transformers model implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py). Original MobileLLM paper: [arXiv:2402.14905](https://arxiv.org/abs/2402.14905); OpenELM paper: [arXiv:2404.14619](https://arxiv.org/abs/2404.14619); MobileLLM-R1: [arXiv:2509.24945](https://arxiv.org/abs/2509.24945); MobileMoE: [arXiv:2605.27358](https://arxiv.org/abs/2605.27358).
- Native toolchain path follows libdragon's [official installation instructions](https://github.com/DragonMinded/libdragon/wiki/Installing-libdragon), which explicitly support source builds on macOS Apple Silicon. The x86 Docker attempt was abandoned at the user's direction.
