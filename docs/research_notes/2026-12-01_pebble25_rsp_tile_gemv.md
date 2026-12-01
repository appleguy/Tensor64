# Pebble-25M RSP GEMV for the tile+plane layout: instruction-count result

**Date:** 2026-12-01
**Evidence class:** SIM-PIPE-UNVALIDATED (in-order RSP issue model; no console,
no RSP hardware, no DMA or RSPQ dispatch in the count)
**Kernel:** `benchmarks/n64/rsp/pebble_tile_gemv.S`
**Model:** `scripts/predict_pebble_rsp_gemv.py` over `codesign/event_sim/rsp_pipe.py`
**Pack:** policy-shaped λ=0.01 pack, SHA `1ddf4211…`, 18,361,720 B quantized

## 1. Result

The row loops decode the T64TIL02 tile+plane layout and accumulate one output
row per iteration. Scaled by the exact width histogram of the policy pack:

| width | codes | instr/row | cycles/row | cycles/code | instr/code | row groups | cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4-bit | 389,120 | 64 | 76.875 | 1.2012 | 1.0000 | 6,080 | 467,400 |
| 5-bit | 10,608,000 | 89 | 101.875 | 1.5918 | 1.3906 | 165,750 | 16,885,781 |
| 6-bit | 14,327,680 | 88 | 100.875 | 1.5762 | 1.3750 | 223,870 | 22,582,886 |
| **total** | **25,324,800** | | | **1.5770** | **1.3758** | **395,700** | **39,936,068** |

Against the turn-08 budget for this pack (report
`2026-12-01_pebble25_5bit_pack_and_perf.md` §3):

- total cycles **39,936,068** vs **47,579,207** → **16.06 % headroom**;
- instructions per code **1.3758** vs the **1.754** non-MAC allowance;
- MAC instructions 6,282,560 (0.248/code: 8 per 4-bit row, 16 per 5/6-bit
  row); the remaining 28,558,870 non-MAC instructions are 1.1277/code, and
  33,653,508 cycles against the 44,413,607 non-MAC allowance.

At the RSP's 62.5 MHz the predicted GEMV time is **0.639 s/token** against the
0.761 s/token budget, leaving **0.122 s/token** for SP DMA, RSPQ dispatch, the
activation permutation prologue and any non-GEMV RSP work. The budget is a
wall-clock share, not a sum: the CPU side runs concurrently and must also fit
inside 0.761 s.

## 2. What the loops do

One iteration consumes one 64-code row segment of one output row in one
64-column group:

1. two `lqv` load the 16 low halfwords (32 B), one or two `llv` load the high
   plane (8 B at 5-bit, 16 B at 6-bit), one `lhu` loads the row's FP16 scale;
2. the low nibbles are extracted with 8 shifts and 8 masks;
3. the high field is extracted and MAC'd against activations pre-scaled by 16
   (5-bit: 8 bit extracts; 6-bit: 8 two-bit extracts);
4. `vsar COP2_ACC_MD` returns the eight lane partials, summed in 32-bit
   scalars; the bias term `bias*sum(x)` is subtracted;
5. the FP16 scale is converted to Q15 inline and applied with `mult`; the
   output is Q10 of the real dot, accumulated into the int32 output word.

The activation registers are prepared once per group (64 columns) and reused
by all eight rows of the tile: `v14..v21` hold `x[4j+k]` and `x[32+4j+k]`,
`v22..v29` hold the same columns scaled by 16 in the lane order the high plane
produces (8-column stride at 5-bit, 4-column stride at 6-bit).

## 3. Fixed-point contract

- Activations are Q5 signed, `|x| <= 16`.
- Codes are unsigned `u = code + bias`, bias 8/16/32 for 4/5/6-bit; the signed
  dot is `dot_u - bias*sum(x)`.
- The low nibble is `<= 15` and the high field `<= 15` (5-bit) or `<= 3`
  (6-bit), so one VU lane accumulates at most
  `8*15*16 + 8*15*256 = 32,640 < 32,768`. `vsar COP2_ACC_MD` alone therefore
  returns the exact signed lane partial; no ACC_HI read is needed.
- The FP16 scale becomes Q15 as `(1024+m) << (e-10)`, valid for `e >= 10`; the
  re-packer rejects any scale below that floor, and the policy pack's scales
  have exponents 16..25. The output is
  `(dot * scale_q15) >> 20`, computed from the 64-bit `mult` result so the
  product cannot overflow.

## 4. Validation performed

- **Layout parity (host, C oracle):** `host_tilecheck` decodes the canonical
  row pack and the T64TIL02 tile pack through independent decoders:
  `TILECHECK,tensors=68,values=24428224,mismatches=0,max_abs_diff=0,ok=1`.
- **Round trip:** `scripts/pebble_tile_repack.py` re-reads every tile and
  requires exact code and scale equality for all 21 quantized tensors; the
  tile total is exactly **18,361,720 B** (tile pack SHA `1806bb46…`).
- **Fixed-point vs float:** 84 random rows across all widths, random Q5
  activations: worst Q10 error **0.992 LSB** against the float reference
  (`Σ (u-bias)·x·scale/32`).
- **Lane bound on real data:** worst per-lane partial with `|x| = 16` was
  **1,024**, well under the 32,768 limit.

## 5. What the number does not include

- SP DMA of the tile rows and output (the PI/RDRAM stream is the wall in the
  full model; this count is the RSP issue path only).
- RSPQ command dispatch and overlay entry.
- The activation permutation prologue (once per group, not per row).
- DMEM bank conflicts, vector load latency beyond the modelled RAW stalls,
  and reciprocal-unit contention.
- Any console execution: the physical Pebble run is still parked.

## 6. Reproduction

```
python3 scripts/pebble_policy_pack.py \
  --source-pack benchmarks/n64/pebble25_demo/obj/fsroot/pack.t64p \
  --policy archive/paperclip-workspace/lead/pebble25-opt/PEBBLE25_POLICY_DECISION.json \
  --out /tmp/t64pebble-policy/pack.policy.t64p
python3 scripts/pebble_tile_repack.py --pack /tmp/t64pebble-policy/pack.policy.t64p \
  --out /tmp/t64pebble-policy/pack.tiles.t64
python3 scripts/predict_pebble_rsp_gemv.py \
  --pack /tmp/t64pebble-policy/pack.policy.t64p /tmp/t64pebble-policy/rsp_gemv_prediction.json
```

`host_tilecheck` is built with
`make -f Makefile.host tilecheck BUILD_DIR=/tmp/t64pebble-build`.

## 7. Next actions

1. Add the SP DMA schedule for the tile rows and re-count with the DMA stalls
   included; the 0.122 s/token slack is the budget for it.
2. Build the real λ=0.01 pack from the pinned FP32 checkpoint (needs the Mac
   Pro checkpoint mounted) and re-run the histogram and this count.
3. Re-run the KV-INT8 fidelity measurement on the 192-position quality set
   with the FP32-checkpoint pack.
4. When the console is available, measure the kernel on hardware; until then
   the result stays SIM-PIPE-UNVALIDATED.
