# Monad quantization tuned to N64 numerics (b-5fbif.8, 2026-11-17)

Partial study; updated 2026-11-18 from retained outputs. Falcon remains the selected console model.

Scope: PleIAs/Monad (Llama, 64 layers, d 256, 4 heads x 64, FFN 768, vocab 8192 tied; 56.6M weights streamed per
token). Host-only: PyTorch on the Mac CPU (QAT on MPS). Nothing ran on the console, the SC64 or WRX80.
Labels: **MEASURED-PC** = these runs on the Mac (not console). **SIM-TICK / FLOOR / EXTRAPOLATED / ANALYTIC /
ASSUMED** = Tick price terms, labels as in `codesign/event_sim/quant_decode_cost.py` (b-nw4x0). No console numbers here.

Code (all under `experiments/quant_sweep/`; there is no `tools/quant_sweep.py` in the repo, the existing sweep is
`experiments/quant_sweep/quant_sweep.py`, which the new driver reuses for item loading and prompts):
`rsp_numerics.py` (RSP arithmetic + formats + GPTQ), `n64_sweep.py` (driver), `tick_plan_price.py` (Tick per plan),
`alloc.py` (mixed precision), `qat_selfdistill.py` (QAT), `n64_report.py` (tables), tests `test_rsp_numerics.py`,
`test_tick_plan_price.py`. Bulky results: `/Volumes/NVM/Tensor64-Private/results/b-5fbif8-monad-n64-quant/`
(`summary.*.json`, `*.gens.jsonl`, `sens.*.json`, `qat/`, `qcache/`, `run.*.log`).

## N64-exact numerics emulated (`rsp_numerics.py`)

Integer values are carried in float32 when every partial sum is provably below 2^24, otherwise float64 (exact
below 2^53); the tests compare against lane-level scalar references.

| piece | rule emulated | source |
|---|---|---|
| activations | per-vector Q15 (`act=q15`, qmax 32767) or production Q13 (`act=q13`, qmax 8191): f32 scale = amax/qmax, f32 inverse, round-nearest-even, clamp | `benchmarks/n64/kernels/norm_quant.c:t64_quantize_act` |
| weight lanes | integer code shifted to a lane position: LPV signed byte at bits 15:8 (code<<8), LUV unsigned byte at bits 14:7 (byte<<7, zero point 128 removed in the accumulator), a two's-complement nibble masked in place at bits 15:12 (code<<12), or the production unpack (`vand 15`, `vmudl` by 4096/256/16) that leaves the nibble at bits 3:0 (code+8; zero point via group sums) | `rsp_weight_format_bench/generate.py`, `kernels/rsp_scaled_i4.S`, epic b-5fbif comment by t64-numerics-design (LPV=byte<<8 signed, LUV=byte<<7 unsigned) |
| `mac=exact` | VMUDH/VMADH: acc += (a*w)<<16; read ACC_HI:ACC_MD with `vsar`, so the exact signed 32-bit dot wraps mod 2^32 | `rsp_weight_format_bench` loop body, `rsp_scaled_i4.S` |
| `mac=vd16` | VMULF on the first column: acc = 2*a*w + 0x8000; VMACF after: acc += 2*a*w; 48-bit acc wraps mod 2^48; VD = clamp_s16(acc>>16) (so -32768*-32768 -> 0x7FFF) | RSP VU semantics as used by `rsp_scaled_i4.S` ("VMULF/VMACF + two VMADH reconstruct exact 48-bit 2*D*S") |
| `mac=acc32` | same VMULF/VMACF rounding, read unclamped with `vsar` HI:MD | as above |
| group scale | production ScaledGemv contract: per tile floor(D*S/512), S unsigned Q0.15 >= 1 relative to an fp16 per-row base, exact integer sum over tiles (`q6`); block-float: exact pow2 shift, 3-bit exponent per block (`shift`); row formats: one fp16 scale per row | `docs/research_notes/manual_sol_20261020/rsp_int4_gemv_brief_v1.md` (fixed contract), `rsp_scaled_i4.S` |
| headroom (`hr=cal`) | static per-layer activation right-shift, chosen from 16 calibration sequences so the max |dot| neither clamps VD16 (<= 2^30 - 2^15) nor wraps the 32-bit HI:MD read (< 2^31) | new (the production kernel instead has a startup absolute-sum bound check) |
| KV | fake-quantized after RoPE, per head vector of 64 (or per 16) with an fp16 or pow2 scale; Q15 raw = unscaled int16 in [-1,1) | `codesign/numerics_v1/shared_qat.py` kv rule; b-5fbif.1 note |

Not emulated: RMSNorm, RoPE, softmax, SiLU and the attention dot products/PV run in FP32. The Q8.8 softmax and Q16
RMS integer candidates (`codesign/numerics_v1/QAT_CONTRACT.md`) are outside this study. So "N64-exact" here means
every weight GEMV (448 body matrices and the LM head) plus KV storage, which is where the format choice acts.

Tests (both pass): `qsweep-venv/bin/python experiments/quant_sweep/test_rsp_numerics.py` (9 tests: VMULF/VMACF
VD16 and HI:MD vs scalar chain on random and edge lanes, the -32768^2 case, VMUDH 32-bit wrap, 48-bit wrap after
70,000 accumulations, unpack/LPV/LUV/top-nibble lanes, the production W4 floor(D*S/512) C reference, headroom
calibration, GPTQ < RTN error for every format family, codes on grid);
`PYTHONPATH=. t64-event-sim/bin/python experiments/quant_sweep/test_tick_plan_price.py` (reproduces b-nw4x0
`token_row` bytes/ms for W8 LPV, W16 and W4 g32 and the Tick attention events at ctx 32/48/64).

## Tick price of each format (SIM-TICK, context 64; `tick_plan_price.py`)

Per token: weight resources overlap (max of PI FLOOR, SP DMA, RSP), then attention is added. Body = all 448
matrices in the format; head/tied embedding W8 LPV row (2.1M weights) in every row. fp16-base and Q0.15
group-scale bytes are counted (W4 g32 = 4.5 b/w + 2 B per row). Monad attention at ctx 64 is 1850 ms with
fp16 KV: 1109 ms of it is the KV-byte-linear `attention_reduce` term, the only term a KV format changes.

| body format | bpw incl. head | PI ms | SP DMA ms | RSP ms | RSP cycles/MAC label | token ms, KV fp16 | token ms, KV int8_h64 | token ms, KV int4_h64 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| w16_row | 15.71 | 5710 | 1767 | 334 | EXTRAPOLATED (b-nw4x0 ledger) | 7560 | 7023 | 6746 |
| w8_lpv_row | 8.05 | 2928 | 906 | 334 | EXTRAPOLATED (b-nw4x0 ledger) | 4778 | 4241 | 3964 |
| w8_g32 | 8.54 | 3103 | 960 | 430 | ANALYTIC (row ledger + g32 epilogue) | 4953 | 4416 | 4139 |
| w6_g32 | 6.61 | 2403 | 744 | 675 | ASSUMED 0.65 unpack (no source) | 4253 | 3716 | 3439 |
| w4_g32 | 4.68 | 1703 | 527 | 512 | EXTRAPOLATED (anchor 0.518 + g32 epilogue) | 3553 | 3016 | 2738 |
| w4_g64 | 4.44 | 1615 | 500 | 464 | MEASURED-PHYS anchor 0.518 | 3465 | 2928 | 2651 |
| bfp4_e3_g16 | 4.38 | 1593 | 493 | 560 | ASSUMED (anchor + shift epilogue / 16) | 3443 | 2906 | 2629 |
| w3_g32 | 3.72 | 1352 | 418 | 631 | ASSUMED 0.60 (int3, no source) | 3203 | 2666 | 2388 |
| bfp3_e3_g16 | 3.42 | 1243 | 385 | 631 | ASSUMED | 3093 | 2556 | 2279 |
| w2o_g16 | 3.24 | 1177 | 364 | 845 | ANALYTIC frozen ternary_2bit 0.735 | 3028 | 2491 | 2213 |
| w2o_g32 / t_g32 | 2.76 | 1002 | 310 | 749 | ANALYTIC frozen ternary_2bit 0.735 | 2853 | 2316 | 2038 |
| t_g64 | 2.52 | 915 | 283 | 701 | ANALYTIC frozen ternary_2bit 0.735 | 2765 | 2228 | 1951 |
| t158_row (5 trits/byte) | 1.89 | 687 | 213 | 1004 | ANALYTIC frozen 1.136 (Ares K=40 only) | 2854 (RSP-bound) | 2317 | 2039 |
| nf4_g32 | 4.68 | 1703 | 2007 | 334 | UNPRICED LUT decode; SP DMA carries Q15 | >= 3857 | >= 3320 | >= 3043 |

Reading: every RSP-native candidate stays PI-bound, so ms/token tracks bytes. KV format is as large a lever as
weight bits: fp16 -> int8 KV saves 537 ms, the same as W4 -> W3 (350 ms) plus more; going W4 -> W2 saves 701 ms.
Non-uniform codebooks (NF4/NF3) lose on the console: the RSP has no vector gather, so a LUT decode must happen
off-RSP (RDP TLUT, b-5fbif.4, unmeasured, or VR4300) and the decoded Q15 stream doubles/quadruples SP DMA.

## KV formats (MEASURED-PC, FP32 weights so only KV differs; heldout200 + 30 PC prompts at ctx 64)

| KV format | B/elem | attention ms ctx64 (SIM-TICK) | bpb | KL to FP32 | top-1 | PC ctx64 match / identical of 30 |
|---|---:|---:|---:|---:|---:|---|
| fp16 | 2.000 | 1850 | 1.2929 | 0.0000 | 0.999 | 1.000 / 30 |
| q15_h64 (Q15 + fp16 scale per head vector) | 2.031 | 1868 | 1.2929 | 0.0000 | 1.000 | 1.000 / 30 |
| q15_raw (unscaled, [-1,1)) | 2.000 | 1850 | 2.4016 | 2.8425 | 0.181 | 0.090 / 0 |
| **int8_h64** (INT8 + fp16 scale per head vector) | 1.031 | **1313** | 1.2936 | 0.0002 | 0.991 | 0.947 / 26 |
| int8_pow2 (INT8 + pow2 exponent, RSP shift) | 1.016 | 1305 | 1.2936 | 0.0004 | 0.986 | 0.908 / 24 |
| int6_h64 | 0.781 | 1175 | 1.2934 | 0.0034 | 0.964 | 0.805 / 18 |
| k8v4 (K int8, V int4) | 0.781 | 1175 | 1.2959 | 0.0142 | 0.932 | 0.630 / 7 |
| k4v8 (K int4, V int8) | 0.781 | 1175 | 1.3148 | 0.0544 | 0.866 | 0.465 / 1 |
| int4_g16 | 0.625 | 1088 | 1.3149 | 0.0326 | 0.898 | 0.558 / 4 |
| int4_h64 | 0.531 | 1036 | 1.3195 | 0.0702 | 0.846 | 0.431 / 2 |

KV conclusion: **INT8 per head vector** (fp16 scale, or a pow2 exponent if the RSP applies the scale as a shift).
It matches the b-5fbif.1/.3 ctx-64 agreement result and here costs KL 0.0002. Q15 raw is rejected again (KL 2.84).
Below 8 bits keys break first: K4V8 KL 0.054 vs K8V4 0.014. INT6/K8V4 save another 138 ms for KL 0.003-0.014;
they are a later option, not the plan.

## What the console must confirm (none of this has been run on hardware)

Each item names the emulator assumption it checks; golden vectors can be dumped from `rsp_numerics.rsp_gemv`
with the `qcache` codes for any Monad layer.

1. **VMULF/VMACF lane semantics** (`readout`, `mac=vd16/acc32`): VMULF adds 0x8000 once, VMACF does not; VD =
   clamp_s16(acc[47:16]); -32768 x -32768 gives 0x7FFF; HI:MD `vsar` read is unclamped. Test ROM: the edge and
   random lanes of `test_vmulf_vd16_and_acc32_match_scalar_chain`, bit-exact.
2. **48-bit accumulator wraps** (not saturates) after more than 65,536 VMACF of 2^31
   (`test_48bit_accumulator_wraps`). It is unreachable for Monad shapes (K <= 768) but the emulator assumes wrap.
3. **VMUDH/VMADH HI:MD read wraps at 32 bits** (`mac=exact`). This decides the headroom: with LPV lanes
   (code<<8) and full-scale Q15 activations a 256-long dot overflows 2^31, so the emulator needs 1-4 bits of
   per-layer activation headroom on most W8-LPV layers (`headroom_hist` in `summary.S3.json`). For W4 with the nibble at
   bits 3:0 the dot is < 2^23 and only the LM head needs headroom. Confirm the wrap and confirm no clamp on the `vsar` path.
4. **LPV = signed byte<<8, LUV = unsigned byte<<7** (documented by t64-numerics-design on epic b-5fbif; emulated as
   such). Load bytes 0x00/0x7F/0x80/0xFF and read the lanes back.
5. **Production W4 contract with 32-column groups**: the measured ScaledGemv is 64-input groups (0.518 cyc/MAC,
   MEASURED-PHYS). The g32 epilogue (+0.0547 cyc/MAC) is EXTRAPOLATED. Measure ScaledGemv at g32 and check
   floor(D*S/512) Q6 outputs bit-exactly against `test_production_w4_contract_floor_q6`'s C reference on Monad
   shapes 256x256, 768x256, 256x768 and the 8192x256 head.
6. **INT8 KV attention cost**: Tick scales only `attention_reduce` by KV bytes and prices no dequant. Measure the
   Monad attention at ctx 64 with INT8 per-head KV (scale applied once per head vector, or as a pow2 shift) against FP16.
7. **PI FLOOR with per-matrix formats**: a mixed plan changes the DMA chunk sizes per block. Confirm the PI rate
   (2.4078 ticks/B, MEASURED-PHYS) holds for the streamed W4/W3/W8 mix, and measure kernel-switch overhead per block.
8. **Low-bit unpack cost** (only if a W3/W2 plan is picked): W3 0.60 and W2/ternary 0.735 cyc/MAC are ASSUMED/
   ANALYTIC; the b-m0wu8 / b-5fbif.6 bench ROMs must measure them. They stay below PI in every plan priced here.
9. **End-to-end exactness**: run 2-3 Monad layers of the chosen plan on the console from a fixed activation vector
   and compare every output word with the emulator (golden file from `rsp_gemv`), then one full token's logits.

## Retained weight-format results (2026-11-18 reconciliation)

Source: `summary.{F1,F2,F3,S3,Q}.json` and the corresponding generation JSONL.
The 16 rows are Q15/exact-MAC host emulation with FP32 KV, 200 teacher-forced
items (FP32 baseline 1.2929 bpb) and 30 prompts for greedy generation within the
64-token **total** budget. The teacher-forced scoring path does not impose that
64-token cap. Generation agreement aggregates match the retained per-item
records; they measure fidelity, not answer correctness. Tick prices below
are recomputed with current `tick_plan_price.py` and a modeled FP16 KV cache,
not the host evaluation's FP32 KV. No price is a physical timing; NF4 omits
LUT decode cost and is a lower bound.

| Body format | Quantizer | Tick ms/token, FP16 KV | bpb | KL | Top-1 | PC match / exact |
|---|---|---:|---:|---:|---:|---|
| t_g64 | GPTQ | 2,765.06 | 4.1419 | 6.8710 | 0.077 | 0.011 / 0/30 |
| t_g64 | QAT-SD | 2,765.06 | 2.5936 | 3.1659 | 0.200 | 0.078 / 0/30 |
| w2o_g32 | GPTQ | 2,852.59 | 2.9465 | 4.1789 | 0.133 | 0.009 / 0/30 |
| w2o_g32 | QAT-SD | 2,852.59 | 1.9333 | 1.6554 | 0.395 | 0.157 / 0/30 |
| w2o_g16 | GPTQ | 3,027.64 | 2.9543 | 4.1232 | 0.148 | 0.015 / 0/30 |
| bfp3_e3_g16 | GPTQ | 3,093.28 | 1.9964 | 1.6209 | 0.407 | 0.022 / 0/30 |
| w3_g32 | GPTQ | 3,202.69 | 1.6514 | 0.7820 | 0.565 | 0.069 / 0/30 |
| w3o_g32 | GPTQ | 3,202.69 | 1.6733 | 1.0755 | 0.492 | 0.012 / 0/30 |
| bfp4_e3_g16 | GPTQ | 3,443.38 | 1.4442 | 0.2888 | 0.720 | 0.257 / 0/30 |
| w4_g64 | GPTQ | 3,465.26 | 1.3697 | 0.1958 | 0.767 | 0.347 / 0/30 |
| nf4_g32 | GPTQ | 3,552.79 | 1.3194 | 0.1006 | 0.827 | 0.283 / 0/30 |
| w4_g32 | GPTQ | 3,552.79 | 1.3354 | 0.1419 | 0.802 | 0.303 / 0/30 |
| w4o_g32 | GPTQ | 3,552.79 | 1.3449 | 0.1753 | 0.783 | 0.327 / 0/30 |
| w6_g32 | GPTQ | 4,252.99 | 1.2930 | 0.0099 | 0.943 | 0.595 / 4/30 |
| w8_lpv_row | SGPTQ | 4,778.14 | 1.2951 | 0.0057 | 0.974 | 0.823 / 14/30 |
| w8_g32 | GPTQ | 4,953.19 | 1.2943 | 0.0012 | 0.984 | 0.749 / 13/30 |

**Build decision:** no new Monad ROM for the 64-token target. The
[PC study](2026-11-17_pc_study_monad_falcon.md) found that unquantized Monad
did not finish thinking in 30/30 shipped-template examples, and prefill did
not yield useful answers. Compression cannot fix that baseline, and the
owner selected Falcon. If Monad is reopened for a use case with a passing
FP32 task baseline, W8 g32 GPTQ is the fidelity control (lowest retained
KL; W8 row is a cheaper comparator), and W4 g32 GPTQ is the low-cost
comparison. Test INT8 per-head KV explicitly with the chosen weights and
production MAC path; the combined W4/INT8 result in `summary.C.json` used
float GEMV, not that path. The two ultra-low-bit QAT runs improve on their
GPTQ baselines, but still give 0/30 exact; neither is a recommendation.

## Follow-up work (only if Monad is reopened)

1. Finish RTN/min-max comparisons; retained weight-format grid is GPTQ, sequential GPTQ and two QAT evaluations.
2. Run and evaluate Tick-budget mixed precision; the three retained sensitivity pilots are 32-item runs with 16 four-layer groups and seven matrix types each, not an evaluated mixed plan. Verify code-entropy break-even on that plan rather than crediting theoretical bytes.
3. Compare W4 QAT-SD with W4 GPTQ. The saved W3 QAT weights have no matching held-out result in the retained summaries.
4. Use the hardware checklist above only after a quality gate passes and the owner authorizes console access.
