# Tensor64 SOL6: one-dimensional scale slab, safe A/B candidate

Status: **UNASSEMBLED / UNTESTED ON PHYSICAL CONSOLE**. Host arithmetic: **TESTED**.
This is a throughput hypothesis, not a claim of improvement. No live N64, SC64,
agent checkout, or repo was accessed or modified.

## Files

- `rsp_gemv_contiguous_scales.S`: complete libdragon RSPQ overlay, based on the
  supplied 738-line SOL5 overlay. The `ScaledGemv_Run` command is preserved
  and still expects canonical scales. The `ScaledGemv_Batch` command (ID 1)
  now requires *repacked scales*.
- `sol6_gemv_oracle_test.c`: weight-layout identity, `sol6_repack_scales`,
  canonical oracle, lane-by-lane simulated RSP arithmetic, exhaustive edge
  cases, and deterministic random full-shape tests. Compiles with plain `cc`.
- `sol6_adapter.h`: drop-in RSPQ Batch enqueue wrapper. Materialize packed
  scales once when constructing/loading the weights and use this wrapper
  at the *existing* gemv dispatch; no decoder-core change.
- `sol6_schedule.py`, `SOL6_INNER_ISSUE_ANALYTIC.csv`: reproducible **analytic**
  in-order inner-block issue schedule (not a hardware simulator).

## Change and repack

The final output Q6 addition also changes from SOL5's saturating upper-word
`VADD` to a fully modular unsigned-carry path (three `VADDC` operations,
with a `VADD` to capture the low carry). This fixes a real adversarial case where
nine extreme negative groups overflow a partial result before seven positive
groups bring the final answer back into signed32 range. The contract promises
only that the final result fits signed32; the new path does not require the
stronger absolute-sum guard described in SOL5's comments.

Canonical scale indexing is `((g*(rows/8)) + (r/8))*2` big-endian bytes.
SOL6 scale indexing is `(((r/32)*(cols/64)+g)*4+((r%32)/8))*2`.
These contain exactly the same number of bytes, `rows*cols/256`.

Weight bytes and nibble ordering **do not change**. No change to medium
INT4 storage, scale storage, exact Q6 numerical value, zero point or command shape.
The internal *addition implementation* differs to protect cancellation.

Batch scale RDRAM address is a **mutable 32-row slab cursor** in DMEM
`GV_PARAM+12`. The RSP fetches `K*8` contiguous bytes using the original
`DMAInAsync` helper, with width `K*8`, count 1, skip 0. On each chunk, the
cursor advances by `K*8`. It then reads its four per-group Q15 values at
DMEM `GV_M0` or `GV_CACHE_META` exactly as SOL5 did.

For K<=8, scales live at C80..CBF; sums at CC0..CDF. For 9<=K<=64,
scales live at 080..27F, sums at 280 and activation DMA at 000..07F.
The one-dimensional slab is not permitted to overrun those DMEM slots.
Your target shapes have K=2,8,16. `K>64` requires a different slab layout
or split command. The supplied SOL5 Batch has the same DMEM overlap issue.

The static scale buffer needs 8-byte alignment and the N64 CPU cache should
be written back once after packing (not every token). The weights received
from PI must keep the pre-existing coherency protocol.

## Host tests and result

```
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -o sol6_oracle_test sol6_gemv_oracle_test.c
./sol6_oracle_test
python3 sol6_schedule.py
```

**MEASURED host**, 2026-10-20: 16 nibbles x 7 activations x 11 scale
boundaries, including 1,511,512,513,32766,32767; an additional 32-row
final-fit/partial-overflow cancellation test; random trials x3 on
512x512,128x512,1024x512,512x1024,8192x128; **70,528 matching row
outputs, zero simulated saturation events**.
This only verifies the C simulation, not emitted RSP instructions or SP DMA.

**Contract edge now covered:** the new modular high-word output addition
handles legal cases where an intermediate signed32 prefix overflows and later
cancels. Host test `test_cancellation()` sets 9 groups to weight -8 and the
remaining 7 to +7, S=32767, act=8191. The final -771,634,185 fits signed32;
SOL5's saturating high addition does not have sufficient range to recover.
SOL6's simulated output matches exactly. The four segmentwise dot additions
remain saturating but cannot overflow in their 64-element unscaled dot domain.

## Pre-registered predictions: **ANALYTIC, not measured**

The exact supplied baseline is 120.7 MMAC/s GEMV body and 121.9 MMAC/s
head (REPORTED user measurements). Its observed average corresponds to
~265 RSP cycles per 8x64 tile (=512 signed INT4 MACs) at 62.5 MHz.
Our modified-body issue estimator produces **209 cycles per tile**,
including 10 conservative register interlock cycles but excluding branch
bubble, transfer setup and DMA wait. The unchanged SOL5 MAC schedule alone
is estimated near 204 cycles; the gap to the observed baseline (~265 cycles)
may reflect DMA, command/control and structural overhead. The issue model
is not a console trace.

Prediction | SOL6 MMAC/s | Range | Basis
---|---:|---:|---
512x512 | **122.5** | 114..135 | 8 groups, contiguous DMA offset by modular carry
1024x512 | **123.0** | 114..135 | same group count, more chunks
512x1024 | **122.0** | 112..134 | 16 groups, RDRAM/PI pressure uncertain
8192x128 | **121.5** | 113..134 | only 2 groups, contiguous scales may not compensate carry

These are body-only throughput guesses. A *zero* speedup is inside the ranges.
The scale change reduces memory access granularity; the safety fix adds a few
inner-loop VU cycles. It is not a credible 2x candidate. Given your 216.9 ms
GEMV time, a 122.5/120.7=1.015x improvement saves around 3.2 ms/token,
not 108 ms. A regression is inside the prediction range.

## Cycle-by-cycle inner-block schedule

Run `python3 sol6_schedule.py` to emit the CSV. One inner iteration spans
8 rows x 64 columns and four `unpack_preloaded` / 16-MAC subblocks.
In the analytic schedule: **223 expanded instructions**, **209 issue cycles**,
**24 two-way SU+VU pairs**, **10 dependency stalls**, before taken-branch and
DMA wait. SU side includes `lqv`, `lhu`, `mtc2`, pointer increments and
`sqv`; VU includes unpack `vand/vmudl`, dot `vmudh/vmadh`, `vsar`, Q6 scale
`vmudl/vmadm/vmadn/vmadh`, and carry operations. Vector memory operations
occupy the **SU slot**, so they can overlap a VU multiply.

Instruction landmarks from the generated schedule (0-based cycles; see CSV
for **every** issue slot):

- c0..23: 4× nibble0 mask, 4× extract nibble1, 4× nibble1 mask,
  4× extract nibble2, 4× nibble2 mask, 4× extract nibble3.
- c24..41: 16 signed n*activation MACs, with four next-vector `lqv`
  scheduled alongside MAC operations; two accumulator extracts follow.
- c~42..178: three further 16-column segments, accumulator pair
  combine, loads for future unpack and zero-point work.
- c179..187: prepare scale pieces, subtract `8*sums` with borrow,
  and load running output from DMEM; the scalar MT moves require VU
  latency separation.
- c188: one modeled dependency stall before the scale chain.
- c189..194: full exact `floor(D*S/512)` accumulator chain and extracts.
- c195..208: pointer advances, modular Q6 addition, output stores and branch.
  The extra register interlocks for carry capture are shown in the CSV.

The instruction-issue schedule is a **minimum-ish analytic estimate**, not
an observed cycle-by-cycle hardware trace. It does not model VCO accumulator
bypass, SU/VU fetch restrictions beyond in-order pairing, branch bubbles,
DMA contention, or RSPQ overlay load costs comprehensively. The primary
SGI programmer's guide pp39,43,48,84,96 provides these hazard rules.

## Three riskiest assumptions and cheap physical tests

1. **The RSPQ DMA helper treats `t1=0` and `t0=K*8-1` as a single row.**
   Test only the smallest Batch shape, write unique BE scales per group and
   8-row tile, dump DMEM after scale fetch, compare the byte-for-byte slab.
   Guard the adjacent sums/output DMEM with canary words and check them.
2. **The strided scale loads materially contribute to 120.7 MMAC/s.**
   With an uncontended SC64 slot, time the identical 512x512 data and
   activation using the supplied original and SOL6, 20+ alternating trials.
   Capture separate SP DMA wait cycles and total CP0 ticks, not just overall
   token duration. If gain is <1% within noise, abandon the layout change.
3. **RSP VCO carry capture and `VADDC` modular high-word propagation.**
   Run scale S={1,511,512,513,32767}, activations {-8191,-1,0,1,8191},
   deliberately negative odd products, 8-lane irregular scale tiles, and
   the nine-negative/seven-positive cancellation case. Compare bit-for-bit
   physical outputs with oracle; if the cancellation case fails, rework the
   carry interlock schedule before performance benchmarking.

## Primary sources

- SGI / Nintendo *Ultra64 RSP Programmer's Guide*, rev 1.0, pp 39 (dual
  issue), 43 (register hazards), 48-53 (VU load semantics), 61-69 (multiply,
  accumulator, double precision), 83-84 (DMA count/skip), 96-97 (DMA busy).
  https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf
- libdragon: `rspq.h` API, overlay registration, command encoding and
  `rspq_write` semantics: https://libdragon.dev/ref/rspq_8h.html
- libdragon: `n64sys.h` RCP frequency and `PhysicalAddr()`:
  https://libdragon.dev/ref/group__n64sys.html
- The supplied SOL5 `rsp_gemv_pipeline_cached_wait.S`: defines exact DMA
  helper use, Batch command format, and scalar+VU registers. This candidate
  preserves these existing helpers, as opposed to inventing a new DMA ABI.
