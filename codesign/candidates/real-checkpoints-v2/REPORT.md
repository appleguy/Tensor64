# Real checkpoints v2: small published LLMs on N64

**Status:** all per-token scenario seconds are `FLOOR`; selected exact-geometry rows also carry partial `SIM-TICK` known-work event lower bounds, never full-token points. Physical anchors are separated as `MEASURED-PHYS`.

## Ranked INT4 G64 screen

Ranked by full-unembedding PI floor (low to high). MB is decimal and values are `MB/token / floor seconds`; all scenario seconds in a row are `FLOOR`, not whole-token latency; the SIM column is only the documented known-work subtotal. `fits*` is an idealized full checkpoint image under the N64 64 MiB minus 128 KiB save reserve, before file/layout overhead.

| # | Pinned checkpoint | Params | Vocab | Full unembedding MB / FLOOR s | 2K-row shortlist MB / FLOOR s | 6MB resident: streamed MB / FLOOR s | INT4 image | Scenario label | SIM-TICK known-work only | Runtime work still needed |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---|
| 1 | [DedeProGames/Wisp-5M-Instruct](https://huggingface.co/DedeProGames/Wisp-5M-Instruct/tree/929cfc118f7dc9259ad39cc2ede7acb5530f44a0) | 5.1M | 8,192 | 2.88 / 0.148 | 2.21 / 0.114 | 0.00 / 0.000 | fits* | FLOOR | 107.804 ms (SIM-TICK, partial) | New dense Llama/GQA kernels and KV cache |
| 2 | [DedeProGames/Wisp-15M-Instruct](https://huggingface.co/DedeProGames/Wisp-15M-Instruct/tree/dd3c59fb898f06a656c9502212c108362fcbc37d) | 15.5M | 8,192 | 8.74 / 0.449 | 7.63 / 0.392 | 2.74 / 0.141 | fits* | FLOOR | 364.522 ms (SIM-TICK, partial) | New dense Llama/GQA kernels and KV cache |
| 3 | [PleIAs/Monad](https://huggingface.co/PleIAs/Monad/tree/d8fce6b01ee5c5575bf00a74f6e6463ab5796112) | 56.7M | 8,192 | 31.87 / 1.637 | 30.98 / 1.591 | 25.87 / 1.329 | fits* | FLOOR | 1436.191 ms (SIM-TICK, partial) | New dense Llama/GQA kernels and KV cache |
| 4 | [glossia/Rambley-V2.1-64M](https://huggingface.co/glossia/Rambley-V2.1-64M/tree/7eeaef197a37d1db27cd4f4fb6ae88b7d2855264) | 67.4M | 16,384 | 37.91 / 1.947 | 34.81 / 1.788 | 31.91 / 1.639 | fits* | FLOOR | — (FLOOR only) | New Rambley gated-GQA kernels, hyperconnection residual and custom architecture lowering |
| 5 | [EleutherAI/pythia-70m](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) | 95.6M | 50,304 | 39.28 / 2.018 | 25.39 / 1.304 | 33.28 / 1.710 | fits* | FLOOR | — (FLOOR only) | New GPT-NeoX fused-QKV attention/KV, two-projection GELU MLP and untied output head |
| 6 | [tiiuae/Falcon-H1-Tiny-90M-Instruct](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/tree/e6389502a0b12cd8da894b395ba5bf7436873b16) | 91.1M | 32,768 | 51.26 / 2.633 | 42.41 / 2.178 | 45.26 / 2.325 | fits* | FLOOR | — (FLOOR only) | Existing Falcon hybrid runtime (Mamba2 + attention); already console-run |
| 7 | [MinimaLabs/KLM-1.5](https://huggingface.co/MinimaLabs/KLM-1.5/tree/b2bbc22327c2b85316c23e871a91b1287aefa795) | 99.0M | 4,160 | 55.67 / 2.860 | 55.07 / 2.828 | 49.67 / 2.551 | fits* | FLOOR | — (FLOOR only) | New Gated DeltaNet state + attention/KV kernels |
| 8 | [facebook/MobileLLM-125M](https://huggingface.co/facebook/MobileLLM-125M/tree/f6820a829b347aaa6674a705c82be3db47b1f9ee) | 124.6M | 32,000 | 70.09 / 3.600 | 60.38 / 3.101 | 64.09 / 3.292 | over 64MiB | FLOOR | — (FLOOR only) | New dense MobileLLM GQA kernels |
| 9 | [state-spaces/mamba-130m-hf](https://huggingface.co/state-spaces/mamba-130m-hf/tree/1e76775f628fbf1350fbe4dbb3d971ba64af25a1) | 129.1M | 50,280 | 72.64 / 3.731 | 51.80 / 2.661 | 66.64 / 3.423 | over 64MiB | FLOOR | — (FLOOR only) | New Mamba recurrent-state/scan kernels; state lifecycle and checkpoint lowering |
| 10 | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | 134.5M | 49,152 | 75.66 / 3.886 | 60.40 / 3.102 | 69.66 / 3.578 | over 64MiB | FLOOR | 3010.818 ms (SIM-TICK, partial) | New dense Llama/GQA kernels and KV cache |
| 11 | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | 134.5M | 49,152 | 75.66 / 3.886 | 60.40 / 3.102 | 69.66 / 3.578 | over 64MiB | FLOOR | 3010.818 ms (SIM-TICK, partial) | New dense Llama/GQA kernels and KV cache |
| 12 | [facebook/MobileLLM-R1.5-140M](https://huggingface.co/facebook/MobileLLM-R1.5-140M/tree/b3fcd0d55336c709a0a68142fa35905bda79af94) | 140.2M | 128,000 | 78.89 / 4.052 | 38.08 / 1.956 | 72.89 / 3.744 | over 64MiB | FLOOR | — (FLOOR only) | New dense MobileLLM GQA kernels |
| 13 | [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m/tree/50f5173d932e8e61f858120bcb800b97af589f46) | 212.7M | 50,304 | 97.89 / 5.028 | 77.04 / 3.957 | 91.89 / 4.720 | over 64MiB | FLOOR | — (FLOOR only) | New GPT-NeoX fused-QKV attention/KV, two-projection GELU MLP and untied output head |
| 14 | [LiquidAI/LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45) | 229.7M | 65,536 | 129.20 / 6.636 | 92.63 / 4.758 | 123.20 / 6.328 | over 64MiB | FLOOR | — (FLOOR only) | New LFM2 conv-state + attention/KV kernels and layer schedule |
| 15 | [LiquidAI/LFM2.5-230M-Base](https://huggingface.co/LiquidAI/LFM2.5-230M-Base/tree/9d2be5519834990d30996f878b6771cccbd24f2c) | 229.7M | 65,536 | 129.20 / 6.636 | 92.63 / 4.758 | 123.20 / 6.328 | over 64MiB | FLOOR | — (FLOOR only) | New LFM2 conv-state + attention/KV kernels and layer schedule |
| 16 | [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m/tree/9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1) | 268.1M | 262,144 | 150.81 / 7.746 | 57.17 / 2.936 | 144.81 / 7.438 | over 64MiB | FLOOR | — (FLOOR only) | New Gemma 3 kernels; mixed sliding/full attention and KV |
| 17 | [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it/tree/ac82b4e820549b854eebf28ce6dedaf9fdfa17b3) | 268.1M | 262,144 | 150.81 / 7.746 | 57.17 / 2.936 | 144.81 / 7.438 | over 64MiB | FLOOR | — (FLOOR only) | New Gemma 3 kernels; mixed sliding/full attention and KV |
| 18 | [apple/OpenELM-270M](https://huggingface.co/apple/OpenELM-270M/tree/e2b9003235d55a404567faf06e74883081c65e65) | 271.5M | 32,000 | 152.73 / 7.845 | 131.17 / 6.737 | 146.73 / 7.537 | over 64MiB | FLOOR | — (FLOOR only) | New dense OpenELM kernels; per-layer nonuniform heads/FFN |
| 19 | [PleIAs/Baguettotron](https://huggingface.co/PleIAs/Baguettotron/tree/504b4c11c8a48c168ce3cbae8afa4ed759eb5b25) | 321.0M | 65,536 | 180.54 / 9.273 | 159.97 / 8.216 | 174.54 / 8.965 | over 64MiB | FLOOR | 7670.210 ms (SIM-TICK, partial) | New dense Llama/GQA kernels and KV cache |
| 20 | [FINAL-Bench/VKORE-325M-NPU-Base](https://huggingface.co/FINAL-Bench/VKORE-325M-NPU-Base/tree/c0f79a3368cba5296063aa8e6c0273ae27232671) | 325.6M | 256 | 183.02 / 9.400 | 183.02 / 9.400 | 177.02 / 9.092 | over 64MiB | FLOOR | — (FLOOR only) | New Llama attention/FFN/KV kernels plus separate untied output head |
| 21 | [ibm-granite/granite-4.0-h-350m](https://huggingface.co/ibm-granite/granite-4.0-h-350m/tree/3b17b717b8f2f5d305b0a92c1491e239aeda19c8) | 340.3M | 100,352 | 191.44 / 9.833 | 148.97 / 7.651 | 185.44 / 9.525 | over 64MiB | FLOOR | 7518.417 ms (SIM-TICK, partial) | New Mamba + attention/KV kernels; hybrid layer schedule |
| 22 | [glossia/Rambley-V2.1-350M](https://huggingface.co/glossia/Rambley-V2.1-350M/tree/31fca4bf0b33242a8c33fd2ffc29e0709ede02ac) | 348.6M | 16,384 | 196.08 / 10.071 | 188.85 / 9.700 | 190.08 / 9.763 | over 64MiB | FLOOR | — (FLOOR only) | New Rambley gated-GQA kernels, hyperconnection residual and custom architecture lowering |
| 23 | [glossia/Rambley-V2.1-350M-Pretrain](https://huggingface.co/glossia/Rambley-V2.1-350M-Pretrain/tree/d5fa7debe97d8d2f834c48375fce1a0d257b986d) | 348.6M | 16,384 | 196.08 / 10.071 | 188.85 / 9.700 | 190.08 / 9.763 | over 64MiB | FLOOR | — (FLOOR only) | New Rambley gated-GQA kernels, hyperconnection residual and custom architecture lowering |
| 24 | [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2) | 352.4M | 100,352 | 198.21 / 10.181 | 141.59 / 7.272 | 192.21 / 9.873 | over 64MiB | FLOOR | 7379.342 ms (SIM-TICK, partial) | New dense attention/GQA kernels; exact Granite head and norm path |
| 25 | [LiquidAI/LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e) | 354.5M | 65,536 | 199.40 / 10.242 | 162.83 / 8.363 | 193.40 / 9.933 | over 64MiB | FLOOR | — (FLOOR only) | New LFM2 conv-state + attention/KV kernels and layer schedule |
| 26 | [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9e6c6ccf47cd318696e137d381a7ded8fe4df09f) | 354.5M | 65,536 | 199.40 / 10.242 | 162.83 / 8.363 | 193.40 / 9.933 | over 64MiB | FLOOR | — (FLOOR only) | New LFM2 conv-state + attention/KV kernels and layer schedule |
| 27 | [LiquidAI/LFM2.5-350M-Base](https://huggingface.co/LiquidAI/LFM2.5-350M-Base/tree/9960764e30892e01f29a6dc23df2533fcd8bd5ae) | 354.5M | 65,536 | 199.40 / 10.242 | 162.83 / 8.363 | 193.40 / 9.933 | over 64MiB | FLOOR | — (FLOOR only) | New LFM2 conv-state + attention/KV kernels and layer schedule |
| 28 | [facebook/MobileLLM-R1.5-360M](https://huggingface.co/facebook/MobileLLM-R1.5-360M/tree/b8a298b98305a657651dc2d9f5899fd18b86abd3) | 359.4M | 128,000 | 202.18 / 10.385 | 129.63 / 6.658 | 196.18 / 10.076 | over 64MiB | FLOOR | — (FLOOR only) | New dense MobileLLM GQA kernels |

## Method and physical anchors

The v1 candidate inventory and Oct 15 plans are the baseline; v1 files are untouched. Hypothetical affine G64 INT4 uses 36 bytes per 64 parameters (9/16 B/parameter); tensor padding is not modeled. Per-token active weights use v1's `params_excluding_input_only_embedding` where present; otherwise untied input-only embeddings are removed, while tied input/output tables count once as the full unembedding. A one-row input embedding lookup is excluded. Scenario b retains at most 2,048 output rows and is output-changing whenever vocab >2,048; VKORE's 256-row vocabulary is unchanged.

Current PI slope: 14,757,760 B / 0.758 s = 19.469340 decimal MB/s. Today's D640 `MEASURED-PHYS` anchor is 14,757,760 B/token, raw PI floor 758 ms, measured 1118.62 ms/token, ROM `f2a408f2…`, b-ecz.3. The 1118.62 ms wall number is the current owner-supplied measurement; the floor is not wall time. Bytes and ROM identity are cross-linked in `codesign/binding_chain_750/ecz3_bytes/CENSUS.md`.

The 6,000,000 B residency scenario is a best-case divisible-weight ceiling under the 7,597,480 B strict RDRAM policy. The `rdram_placer` MILP was run with two aggregate objects for rows whose full idealized image fits the cartridge budget; it returns the subtractive byte ceiling but is not a tensor-level layout. The placer explicitly has no model-weight residency implementation or measurement. For the 5M Wisp model the entire packed weight stream fits in that cap, so the remaining PI bytes are zero. Full-image rows over the 64 MiB ROM budget are transfer screens only, not present cartridge-fit candidates.

### Tick boundary

The README's opt-in `price_arm(ArmSpec(...))` API was run for Wisp-5M, Wisp-15M, Monad, Baguettotron, both SmolLM2-135M variants, Granite-4-350M and Granite-4-H-350M. Each SIM-TICK value schedules exact uniform weight/RSP known-work via the event DAG; it is not a complete token prediction. Dense attention/KV score/value and cache events remain UNKNOWN. Granite-H also retains UNKNOWN Mamba2 convolution, recurrence/state IO on every Mamba layer. Every candidate therefore keeps only the PI `FLOOR` for full-token scenarios. Other unsupported cases name the exact missing architecture operations in `results.json`; no proxy Tick shapes are substituted. The SIM event profile uses `fast` PI at 19.460 MB/s, separately from today's D640 slope 19.469340 MB/s.

### Held-out Falcon-H1-Tiny-90M check

`MEASURED-PHYS` old configuration: ~49.8 MB/token at 5.23 MB/s PI and ~10 s/token. The PI-only `FLOOR` predicts 9.522 s/token; error -0.478 s (-4.78% vs approximate 10 s). On today's D640 PI slope (19.469340 MB/s), the same old 49.8 MB configuration has a `FLOOR` of 2.558 s/token; today's full Falcon G64 screen is 51.261 MB and 2.633 s/token `FLOOR`. No new Falcon run or whole-token timing is claimed. Physical source: `docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md:12`.

## Falcon and Monad per-unit floor detail
These are per-unit PI transfer-floor decompositions for Falcon and Monad. The ranked table separately includes SIM-TICK known-work event plans for every exact geometry exposed by arm_pricing_v1.
### Per-unit cartridge-transfer timeline (`FLOOR`, not `SIM-TICK`)
Each unit's seconds are bytes divided by today's measured D640 raw-PI slope. These are transfer floors only; they are not CPU/RSP/SP-DMA schedules or wall-time predictions.
| Model | Unit per decode | Count | G64 B/unit | PI floor ms/unit | Total MB/token | Total PI floor ms | Label |
|---|---|---:|---:|---:|---:|---:|---|
| Falcon-H1-Tiny-90M | Mamba2 in/out projections | 24 | 709,632 | 36.449 | 17.031 | 874.769 | FLOOR |
| Falcon-H1-Tiny-90M | GQA Q/K/V/O projections | 24 | 368,640 | 18.934 | 8.847 | 454.425 | FLOOR |
| Falcon-H1-Tiny-90M | SwiGLU gate/up/down | 24 | 663,552 | 34.082 | 15.925 | 817.965 | FLOOR |
| Falcon-H1-Tiny-90M | tied full-vocabulary head | 1 | 9,437,184 | 484.720 | 9.437 | 484.720 | FLOOR |
| Falcon-H1-Tiny-90M | norm/scalar and tensor-count residual | 1 | 20,268 | 1.041 | 0.020 | 1.041 | FLOOR |
| Falcon-H1-Tiny-90M | **whole weight stream** | 1 | 51,261,228 | 2632.921 | 51.261 | 2632.921 | FLOOR |
| PleIAs/Monad | Llama self-attention Q/K/V/O | 64 | 147,456 | 7.574 | 9.437 | 484.720 | FLOOR |
| PleIAs/Monad | SwiGLU gate/up/down | 64 | 331,776 | 17.041 | 21.234 | 1090.621 | FLOOR |
| PleIAs/Monad | two RMSNorm vectors | 64 | 288 | 0.015 | 0.018 | 0.947 | FLOOR |
| PleIAs/Monad | final RMSNorm | 1 | 144 | 0.007 | 0.000 | 0.007 | FLOOR |
| PleIAs/Monad | tied 8K output head | 1 | 1,179,648 | 60.590 | 1.180 | 60.590 | FLOOR |
| PleIAs/Monad | **whole weight stream** | 1 | 31,869,072 | 1636.885 | 31.869 | 1636.885 | FLOOR |

Falcon's Oct 15 execution plan lists 1,688 true Mamba in-projection rows padded to 1,696 for the packed execution layout; this decomposition follows the plan's padded transfer bytes, not an unpadded tensor count.
Monad host INT4 oracle pack is 28,665,345 B and streams 28,533,321 B/token (commit `ea104864`), giving a separate current-path `FLOOR` of 1.466 s/token; this is not the hypothetical affine G64 row above and is not `MEASURED-PHYS`. Host fixed-point INT4 greedy IDs match FP32 on 13/128 tokens; first divergence is generated token 4 (host-only quality warning, not console evidence).
Monad pinned geometry is d=256, 64 layers, 4Q/4KV heads × d64. BF16 KV costs 65,536 B/context position (8,388,608 B at ctx128, exactly the full 8 MiB before code/weights and above the strict 7,597,480 B policy); INT8 halves it to 4,194,304 B at ctx128, which still cannot coexist with a 6,000,000 B weight pin. Ignoring all other allocations, strict-RDRAM maxima are ctx115 BF16 or ctx231 INT8, and only ctx24 / ctx48 with 6 MB weights. KV reads use RDRAM/SP-DMA, not PI.
### Ranked independent optimization deltas (PI-floor savings only)
These are independent what-ifs against full G64 transfer, not additive and not wall-time savings. Non-PI fusion/KV savings are intentionally withheld until the checkpoint-aware `SIM-TICK` per-unit timeline exists.
| Model | Rank by known PI-floor saving | Weight bytes avoided/token | PI floor ms saved | Effect / caveat | Label |
|---|---|---:|---:|---|---|
| Falcon-H1-Tiny-90M | 1. 2K-row output shortlist | 8,847,360 | 454.425 | PI transfer only; output support changes; not additive to other rows | FLOOR |
| Falcon-H1-Tiny-90M | 2. 6 MB weight residency | 6,000,000 | 308.177 | PI transfer only; abstract divisible residency; not additive to other rows | FLOOR |
| Falcon-H1-Tiny-90M | 3. layer fusion | 0 | 0.000 | does not remove cartridge weights; CPU/RSP/SP-DMA time awaits model-specific SIM-TICK timeline | FLOOR |
| PleIAs/Monad | 1. 6 MB weight residency | 6,000,000 | 308.177 | PI transfer only; abstract divisible residency; not additive to other rows | FLOOR |
| PleIAs/Monad | 2. 2K-row output shortlist | 884,736 | 45.443 | PI transfer only; output support changes; not additive to other rows | FLOOR |
| PleIAs/Monad | 3. layer fusion | 0 | 0.000 | does not remove cartridge weights; CPU/RSP/SP-DMA time awaits model-specific SIM-TICK timeline | FLOOR |
| PleIAs/Monad | 4. BF16→INT8 KV at ctx128 | 4,194,304 RDRAM B | 0.000 PI ms | halves KV storage/read bytes; non-PI ms saved requires Tick's RDRAM/SP-DMA timeline | FLOOR |

Fusion removes no cartridge weights, so its PI-floor saving is exactly 0 ms; any CPU/RSP/SP-DMA speedup needs a complete model event plan. Likewise KV compression changes RDRAM cache traffic/capacity, not PI bytes. The opt-in `arm_pricing_v1` SIM-TICK plans price known weight/RSP work only; unknown attention/KV, CPU, and state events prevent whole-token timing.

HF CLI searches used the local token without recording it; only configs and metadata were fetched, never weights. The selected post-cutoff additions are listed in results.json with exact revisions and Hub creation dates. Tinctura-v1 and Rose-1.5-Medium were found but excluded because Hub `createdAt` predates 2026-10-15. MobileLLM-125M and MobileLLM-R1.5 gated config fetches returned access denied; geometry/parameter/vocab values use official model cards. `MobileLLM-125M` has no Hub safetensors count, so its published rounded 124.6M parameter count is marked in results.json.

## Close alternatives

**PleIAs/Monad** (56.7M, 8K vocab, 31.87 MB full stream) is analyzed in detail but trails Wisp on known-work and layer count; its 64 layers and BF16 KV/RDRAM budget make it a less direct fit. **EleutherAI/pythia-70m** (6 layers, 39.28 MB active stream, 53.77 MB idealized image) has a compact dense GPT-NeoX geometry but needs an untied two-projection GELU runtime.

## Three best direct-run candidates

1. **tiiuae/Falcon-H1-Tiny-90M-Instruct** — only candidate here with an existing Falcon hybrid runtime and a physical console run; prioritize runtime/profile work, not new dense kernels. Its old ~10 s/token is measured, not the current-floor prediction.
2. **DedeProGames/Wisp-5M-Instruct** — 5.12M params, 8K vocab, 2.88 MB full INT4 G64; its full stream fits the 6 MB residency cap and SIM-TICK known-work is 107.804 ms. New dense Llama/GQA, KV and output kernels are still required; short context or KV compression is needed to share strict RDRAM with buffers.
3. **DedeProGames/Wisp-15M-Instruct** — 15.53M params, 8K vocab, 8.74 MB full stream; 6 MB residency reduces the per-token PI stream to 2.74 MB and its SIM-TICK known-work is 364.522 ms. New dense Llama/GQA and KV kernels remain; context must be bounded for RDRAM. Monad is the next alternative (56.7M, 64 layers, 1.436 s SIM-TICK known-work before its missing attention/KV work).
