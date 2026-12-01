# Pebble-25M RSP GEMV for the tile+plane layout: instruction-count result

**Date:** 2026-12-01
**Evidence class:** SIM-PIPE-UNVALIDATED (in-order RSP issue model; no console,
no RSP hardware, no RSPQ dispatch in the count; the SP DMA schedule in §5 is
ANALYTIC)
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

## 5. SP DMA schedule for the tile rows

The count above is the RSP issue path only. The rows must first reach DMEM, and
the layout fixes the transfer granularity: one 8-row block of one 64-column
group is 272 B (4-bit), 336 B (5-bit) or 400 B (6-bit). Every one of those is a
multiple of 8 B, so a block is exactly one aligned SP DMA and no row straddles
a transfer boundary.

| width | blocks | bytes | compute cyc/block | DMA cyc/block @ 4 B/clk | DMA duty |
|---|---:|---:|---:|---:|---:|
| 4-bit | 760 | 206,720 | 615.0 | 68 | 11.1 % |
| 5-bit | 20,750 | 6,961,500 | 815.0 | 84 | 10.3 % |
| 6-bit | 27,990 | 11,193,500 | 807.0 | 100 | 12.4 % |
| **total** | **49,500** | **18,361,720** | | | |

- **Double buffer:** two blocks is at most 800 B of DMEM, leaving 3,296 B for
  the 16 activation registers (256 B), the 64-word output row (256 B), the Q15
  scale and stack. Two blocks per transfer (≤ 800 B) halves the issue count to
  24,750 with the same duty.
- **Hidden:** the DMA engine is busy 10–12 % of the compute time, so with two
  buffers the transfer adds **0 cycles** to the critical path; the first-block
  fill is ≤ 100 cycles.
- **Even with no overlap:** 18,361,720 B at 4 B/clk is 4,590,430 cycles
  (9.65 % of the budget) and still fits the 7,643,139-cycle slack, leaving
  3,052,709. At 2 B/clk it would not fit (−1,537,721), so the schedule needs
  ≥ 2.4 B/clk or the double buffer.
- **The wall is PI, not SP DMA:** the pack comes from cart ROM, so PI fills
  RDRAM at the 19.467979 MB/s prior (18,361,720 B = 0.943 s; the
  budget-matched π_B 14,820,336 B = 0.761 s). SP DMA at 4 B/clk is 250 MB/s,
  12.8× the PI rate, so the RSP drain never gates the fill.
- **CPU cost to carry:** the CPU issues each DMA (a few uncached SP register
  writes). 24,750 issues/token is ~0.1–0.2 M CPU cycles at 93.75 MHz, small
  against the CPU's 71.3 M cycles in 0.761 s, but it is CPU work that must be
  scheduled against the PI handler.
- **Assumption:** 4 B/RSP clock is half the 8-byte DMA port, taken as a
  conservative sustained rate. `codesign/event_sim/RESULT.md` lists SP DMA vs
  RSP busy and shared RDRAM arbitration as unidentified, so this schedule is
  **ANALYTIC**, not measured.

## 6. What the number does not include

- SP DMA of the output write-back (the input rows are scheduled in §5).
- RSPQ command dispatch and overlay entry.
- The activation permutation prologue (once per group, not per row).
- DMEM bank conflicts, vector load latency beyond the modelled RAW stalls,
  and reciprocal-unit contention.
- Any console execution: the physical Pebble run is still parked.

## 7. Reproduction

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

## 8. Next actions

1. ~~Add the SP DMA schedule for the tile rows and re-count with the DMA stalls
   included~~ — done in §5: hidden with two buffers, and it fits the slack even
   fully serialized at 4 B/clk.
2. ~~Build the real λ=0.01 pack from the pinned FP32 checkpoint and re-run the
   histogram and this count~~ — done 2026-12-01 on mac.local: identical histogram
   and count; real scales' FP16 exponents 16..25 (`2026-12-01_pebble25_real_pack_from_fp32.md`).
3. Re-run the KV-INT8 fidelity measurement on the 192-position quality set
   with the FP32-checkpoint pack.
4. When the console is available, measure the kernel on hardware; until then
   the result stays SIM-PIPE-UNVALIDATED.
5. ~~Model the RSPQ dispatch and the activation permutation prologue against the
   remaining 0.122 s/token slack~~ — done: ≈ 2.2 ms/token with one RSPQ command per matrix
   (`2026-12-01_pebble25_rspq_prologue_slack.md`).
