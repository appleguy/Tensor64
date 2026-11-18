# Console model decision (epic b-5fbif)

Console model: Falcon-H1-Tiny-90M-Instruct (owner choice, 2026-11-17, from the PC study; tensor64-lead transcript f3ae33ac).

Weight format: W8 g32 GPTQ body, tied W8 row head (b-5fbif.11, 2026-11-18_falcon_n64_quant_analysis.md); needs SD streaming. The abstract 96.0 MB plan costs 5,693.43 ms/token in SIM-TICK; the [held W8 candidate](2026-11-18_falcon_w8_candidate_traffic.md) uses a different serialized SD/CPU path (103.20 MB of requested sectors per steady token, no verified runtime timing).

## Why Falcon

The PC study (`2026-11-17_pc_study_monad_falcon.md`, lane t64-pc-study, commit 0fb4e288) ran 30 publisher-strength prompts per model on Mac CPU in fp32, greedy, with a 64-token window.

- Falcon answers directly and mostly correctly ("The capital of France is Paris.").
- Monad 57M is a reasoning model whose template always opens `<think>`. 0 of 30 outputs finish the thinking block within 64 tokens.
- Forcing Monad to skip thinking (prefill `</think>`) gives wrong or degenerate answers ("the largest planet is the Moon", "7 + 8 = 9", repeated headings).
- So Monad fails its stated tasks at 64 tokens while Falcon passes. That was the switch condition set when Monad was the provisional pick.

Falcon already runs coherently on the console. Its published BF16 weights were upcast to FP32 math on the VR4300 and streamed from SD, over 5 sessions using checkpoint and resume. All 128 of 128 greedy ids match the host FP32 reference, and the decoded text is on topic, e.g. "The sky appears blue because of the scattering of sunlight…" (PHYSICAL; `benchmarks/n64/falcon_fp32_rom/console_result/`, commit 386b4a1f, b-17tn6).

What Falcon gives up against Monad:

| | Monad 57M | Falcon-H1-Tiny 90M |
|---|---:|---:|
| 4-bit GPTQ g32 KL vs bf16 (quant sweep) | 0.145 | 0.407 |
| 8-bit g32 KL | 0.0011 | 0.0022 |
| Tick W4 g32, ms/token at 64 context | 3043 | 3,787.24 (W8 row head) |
| License | Apache-2.0 | Falcon-LLM License |
| Open pretraining data for QAT | yes (SYNTH) | no |

Monad Tick price: `codesign/event_sim/results/tick_quant_format_per_token_v1.md`. Falcon price: `2026-11-18_falcon_n64_quant_analysis.md`, reconciled W4 g32 body / tied W8 head; the event-sim all-W4 estimate uses a W4 head and different row metadata. SIM-TICK partial estimates: attention is extrapolated, matrix overlap assumed, and Falcon norms, residuals, head selection and any SD streaming latency remain unpriced; not console timings.

## Capacity bound on the format

Arithmetic from the published safetensors (tensor64-lead, 2026-11-17; not Tick, not physical):

- Falcon-H1-Tiny has 91.13M parameters. The tied embedding and LM head is 16.78M, `mamba.in_proj` 20.74M, the FFN 28.31M, `mamba.out_proj` 9.44M and attention 15.73M.
- With scales, W8 is 94.0 MB, W6 71.2 MB and W4 g64 48.4 MB. SC64 SDRAM is 67.1 MB, so W8 everywhere does not fit and has to stream from SD.
- Keeping every weight in SDRAM, with about 60 MB free for weights, allows a mean of 5.27 bits per parameter. For example, about one third of the weights at W8 and two thirds at W4.
- Decode reads every weight byte once per token, so ms/token scales with mean bits. The format choice is therefore a mixed-precision allocation under a bit budget, ranked by KL per byte.
- RDRAM (8.39 MB) holds:
  - the Mamba SSM state: 4.72 MB in FP32, or 2.36 MB in FP16;
  - the conv state: 0.26 MB in FP32;
  - FP16 KV: 12,288 B per token, so 0.79 MB at 64 context;
  - code and buffers.
- Lane t64-falcon-layout (t-train.8.12) turns this into deterministic layout plans.

The low-bit research synthesis (`2026-11-17_low_bit_quant_small_lms.md`, 85e968b9) ranks the candidates in this order:

1. Mixed groupwise W4, with the Mamba A/D/dt, conv and state paths kept in high precision.
2. Quamba2-style Mamba W4 calibration.
3. GPTQ W4 as the baseline.
4. Mixed W3, exploratory.

## Decision evidence and implementation gates (2026-11-18)

**PC, exact archived ctx64 outputs.** A [read-only paired replay](../../experiments/quant_sweep/falcon_ctx64_generation_receipt.json)
recomputes the saved comparisons from token IDs, matching prompt keys rather
than file positions. On the 100 held-out prompts W8 matched the FP32
reference exactly 65 times and W6 12 times: 10 both, **55 W8-only**, 2
W6-only and 33 neither. On the 30 PC prompts the corresponding split was
5 both, **14 W8-only**, 1 W6-only and 10 neither. The tested 4-bpw mix
changed the very first token on all 130 prompts. The W8 advantage over W6
is not explained by a pure length difference after identical shared
prefixes (zero such rows in either format). This is fidelity to FP32 on
these prompts, not factual-accuracy grading or a hardware result. The
older per-row RTN NaNs had a separate cause: FP16 scales underflowed to
zero; the host sweep now floors them at `2^-14`. See the
[ctx64 quantization study](2026-11-18_falcon_n64_quant_analysis.md).

**Physical kernel evidence, not full-model price.** The retained
[console microbench](2026-11-17_console_quant_microbench.md) measured
bit-exact W8 LPV and LUV at 1.426 and 1.427 RSP clocks per 8 MACs in
its low-bit fixture. The separate earlier 8×128 slab probe observed
183.777 clocks for LPV versus 152.98 in the instruction-only Tick
model (+20.13% relative to Tick). These receipts support W8 as an RSP
primitive, not an exact or timed implementation of Falcon's g32 scale
epilogue, tied head or raw-SD path. Older fast-but-inexact W4 rows are
not valid alternatives; even the exact W4 cross-DMEM microkernel is a
tile result, not a quality result. Failed RDP TLUT readback earns no
throughput credit. Keep b-m0wu8 open for the specifically scoped physical
variants and matched Tick comparisons.

**The selected W8 image is not a 750 ms solution.** The nominal
5,693.43 ms Tick row above is an abstract overlapped PI/SP/RSP price;
do not normalize a serialized SD/CPU implementation to it. The exact
[transport screen](../../codesign/rdram_placer/falcon_w8_transport_gate_receipt.json)
shows 82,608,128 external code bytes even if all 8 MiB RDRAM hold codes and
metadata, padding and compute are free. That would require 110.14 MB/s
effective service for 750 ms. Neither fitting a cart/SD split nor speeding
up an isolated RSP tile removes that requirement. Keep the chosen format
for parity; reopen the speed plan only with a measured transport/compute
alternative or an independently qualified quality-preserving reduction
in bytes read.

**Release trigger.** b-5fbif.19 / lane 957 remains held. The retained
ROMs are not eligible because the staging slab overlaps the reserved
stack, and the failed Ares session did not return complete SRAM. Resume
only on explicit admission for a corrected TestFS build and independent
ctx64 C sampler, or compare externally supplied, provenance-bound
capture without a restart. Require 32 ordered IDs and 32 logits CRCs with
terminal SRAM evidence before claiming parity. The one-token diagnostic
is byte/layout isolation, not a meaningful prompt quality test; raw SD
and silicon timing are later gates. See the [acceptance contract](2026-11-18_falcon_w8_testfs_acceptance.md).

## Historical questions from before the format choice

1. Falcon 8-bit per-row RTN produces only `<|pad|>` in the PC study, and int8_pc and int4_g64 give NaN in the quant sweep. 8-bit g32 is fine (KL 0.0022). Find the cause before trusting any Falcon low-bit number.
2. Quality-aware Falcon quantization tuned to N64 numerics: per-layer sensitivity, mixed precision, outlier handling, rotation, and low-bit formats where Falcon tolerates them. This takes over the Monad analysis (b-5fbif.8, which finishes as an input).
3. RSP kernel cost per format: b-5fbif.6 (low-bit and packed formats) and the bench ROM in `benchmarks/n64/rsp_weight_format_bench`.
4. Falcon's Mamba layers: the numerics of the state and conv paths on the RSP, and their Tick cost (332 ms/token at W4 g32).
5. Console microbenchmarks for the chosen format, run by the T64 Console lane.

The chosen format is above; the remaining numerical and console validation stays open.
