# Fast-PI ~3 ms/token bias: RDRAM contention vs code layout (2026-10-24, 1:0x AM PDT)

Owner: t64-codesign. Labels: MEAS-PHYS = physical captures a2f r1-r3 vs a2c r1-r3 (p5_steady, tokens 1-3, scorer index `score_inputs_v1/a2_index_primary_v1.jsonl`); STATIC = ELF/I-cache audit files of the two builds (`build_p3p_ctrl_v2`, `build_p3p_fast_v3`). No freeze edited, no refit, no contention term added to Tick.

## Verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| RDRAM contention with weight PI DMA slows the fast ROM's CPU stages | **REFUTED** as the main cause | Matched pairs (same round, stage, ordinal; ISR time removed). Softmax stage 9: +64.3 us/instance (n=120, = +1.29 ms/token). With NO weight PI load in flight during the fast instance (f<0.02, n=12) the gap is +55.5 us; with PI in flight (f>0.98, n=108) +65.3 us; least-squares slope only +9.7 us per unit f. So about 85% of the gap exists with the PI idle. Control is at f=1.000 in every pair, so contention would make control the slower one. Same shape for QUANT (stage 2: -0.7 us idle vs +6.8 us in flight, n=90/270), AQUANT, NORM, EMBED: gaps of 3-7 us are tiny and sub-us to few-us noise level |
| The fast build's code layout slows the compute stages | **UNDECIDED** | Compute-path functions are bit-identical in address and size in both builds (`attention` 0x8001e000, `e_step`, `t64_norm_quant`, `t64_quantize_act`, `gemv_with_quant`, `t64_swiglu`, `t64_kv_store`, `linear`). Only glue moved: `rsp_gemv` +0x100, `rsp_key` and `rsp_val` swapped (set 246 to 295, 286 to 254), `sd_run_job`, `chain_hw_*`, `w7_chain_poll`, `sd_service`, `x5v6_moe_routes`, `cpu_key`, `cpu_val`. Whole-image hot set is 99% (ctrl) vs 98.4% (fast) of the 16 KB I-cache; lines with conflict 326 (ctrl) vs 320 (fast), total pair-shared lines 613 vs 626. Pairs touching `attention` (the softmax): x rsp_val 41 to 39, x rsp_key 30 to 35, x e_step 35 to 35: net +3 lines of its 74. Static counts do not show the fast build clearly worse, and cannot say whether those lines alternate inside the softmax loop |
| A per-DMA fixed PI cost (DOM1 reconfigure) in the fast ROM | **REFUTED** (earlier today, 2026-10-24_tick_hook_order_audit_v1.md) | per-load PI span ratio 0.76418 vs Tick 0.76406; ISR 0.47 vs 0.50 ms/token |

## Size accounting (per token, fast minus control, MEAS-PHYS)

Softmax (stage 9) 20 x 64.3 us = 1.29 ms; QUANT 60 x 5.0 = 0.30; NORM 41 x 2.7 = 0.11; EMBED 21 x 3.3 = 0.07; AQUANT 20 x 3.2 = 0.06; ACT about 0. About 1.8 ms of the ~3.4 ms in CPU-only stages. The rest sits in GEMV (stage 3 +0.43 ms) and RSP wait (+0.39 ms), not yet split by PI overlap.

## What would decide layout

The causal test is a new ROM build plus a console run (gated): rebuild the fast ROM with the glue functions at the control's addresses (or the control at the fast layout), run both under `sc64_session`, and see whether the 64 us softmax gap follows the layout. Trigger: the cursor line "BIAS LAYOUT TEST". Cheaper unfinished checks: (a) the same matched-pair table for the hold case and for GEMV/RSP wait with PI overlap, (b) which lines of `attention` are shared with `rsp_key`/`rsp_val` and whether those functions run inside the softmax loop (objdump of `attention`; Apple `nm`/`objdump` cannot read MIPS ELF, a libdragon `mips64-elf-objdump` or llvm-objdump with the MIPS target is needed).

Script: `codesign/tools/a2_fastpi_posthoc/stage_vs_pi_overlap.py CASE INDEX.jsonl [STAGE...]`.
