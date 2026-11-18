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

## Open work that picks the weight format

1. Falcon 8-bit per-row RTN produces only `<|pad|>` in the PC study, and int8_pc and int4_g64 give NaN in the quant sweep. 8-bit g32 is fine (KL 0.0022). Find the cause before trusting any Falcon low-bit number.
2. Quality-aware Falcon quantization tuned to N64 numerics: per-layer sensitivity, mixed precision, outlier handling, rotation, and low-bit formats where Falcon tolerates them. This takes over the Monad analysis (b-5fbif.8, which finishes as an input).
3. RSP kernel cost per format: b-5fbif.6 (low-bit and packed formats) and the bench ROM in `benchmarks/n64/rsp_weight_format_bench`.
4. Falcon's Mamba layers: the numerics of the state and conv paths on the RSP, and their Tick cost (332 ms/token at W4 g32).
5. Console microbenchmarks for the chosen format, run by the T64 Console lane.

The chosen format is above; the remaining numerical and console validation stays open.
