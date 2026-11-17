# Monad quantization tuned to N64 numerics (b-5fbif.8, 2026-11-17)

DRAFT: results sections are filled in from the runs below.

Scope: PleIAs/Monad (Llama, 64 layers, d 256, 4 heads x 64, FFN 768, vocab 8192 tied; 56.6M weights streamed per
token). Host-only: PyTorch on the Mac CPU (QAT on MPS). Nothing ran on the console, the SC64 or WRX80.
Labels: **MEASURED-PC** = these runs on the Mac (not console). **SIM-TICK / FLOOR / EXTRAPOLATED / ANALYTIC /
ASSUMED** = Tick price terms, labels as in `codesign/event_sim/quant_decode_cost.py` (b-nw4x0). No console numbers here.

Code (all under `experiments/quant_sweep/`; there is no `tools/quant_sweep.py` in the repo, the existing sweep is
`experiments/quant_sweep/quant_sweep.py`, which the new driver reuses for item loading and prompts):
`rsp_numerics.py` (RSP arithmetic + formats + GPTQ), `n64_sweep.py` (driver), `tick_plan_price.py` (Tick per plan),
`alloc.py` (mixed precision), `qat_selfdistill.py` (QAT), `n64_report.py` (tables), tests `test_rsp_numerics.py`,
`test_tick_plan_price.py`. Bulky results: `/Volumes/NVM/Tensor64-Private/results/b-5fbif8-monad-n64-quant/`
(`summary.*.json`, `*.gens.jsonl`, `sens.*.json`, `plans/`, `qat/`, `qcache/`, `run.*.log`).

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
