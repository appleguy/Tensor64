# Console model decision (epic b-5fbif)

Console model: Falcon-H1-Tiny-90M-Instruct (owner choice, 2026-11-17, from the PC study; tensor64-lead transcript f3ae33ac).

Weight format: not chosen yet. The candidates and the work that decides between them are listed below.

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
| Tick W4 g32, ms/token at 64 context | 3486 | 3725 |
| License | Apache-2.0 | Falcon-LLM License |
| Open pretraining data for QAT | yes (SYNTH) | no |

The Tick prices come from `codesign/event_sim/results/tick_quant_format_per_token_v1.md`. Their attention component is extrapolated, not captured on the console.

## Open work that picks the weight format

1. Falcon 8-bit per-row RTN produces only `<|pad|>` in the PC study, and int8_pc and int4_g64 give NaN in the quant sweep. 8-bit g32 is fine (KL 0.0022). Find the cause before trusting any Falcon low-bit number.
2. Quality-aware Falcon quantization tuned to N64 numerics: per-layer sensitivity, mixed precision, outlier handling, rotation, and low-bit formats where Falcon tolerates them. This takes over the Monad analysis (b-5fbif.8, which finishes as an input).
3. RSP kernel cost per format: b-5fbif.6 (low-bit and packed formats) and the bench ROM in `benchmarks/n64/rsp_weight_format_bench`.
4. Falcon's Mamba layers: the numerics of the state and conv paths on the RSP, and their Tick cost (332 ms/token at W4 g32).
5. Console microbenchmarks for the chosen format, run by the T64 Console lane.

The weight format line goes here when items 1 to 3 land.
