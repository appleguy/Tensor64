# RSP lane-sum signature kernel: prediction and placement, registered before any build (2026-10-24)

Labels: **SIM-PIPE** = `codesign/event_sim/rsp_pipe.py` instruction-issue estimate on the real kernel text (UNVALIDATED as a ranker; DMA engine, harness setup and RSPQ overhead excluded); **PHYS** = physical console; **EMU** = Ares. Nothing below is a measurement. This note is committed before the variant is generated, built or run.

## What is built
A variant of `ScaledGemv_Batch` (`benchmarks/n64/kernels/rsp_scaled_i4.S`, never edited) that sums every `lqv`'d weight vector lane-wise into signature accumulators, so the RSP can produce the per-pack weight check the owner chose ("Per-pack CRC + re-read") without the CPU reading the pack (CPU checks cost 407-1,434 ms/token; design note `2026-10-24_fast_pi_per_pack_check_design_v1.md`, console note `2026-10-24_fast_pi_per_pack_check_console_v1.md`).

- Constants: `v25`, `v26`, `v27` (4096, 256, 16) are merged into `v24` lanes e1-e3 (v24 lane e0 = 15, the mask) and read with element broadcast (`$v24.e1` etc.); this frees `v25-v27`.
- Signature: one `vaddc` per vand/vmudl quad of `unpack_preloaded` (placement **P2** of `weight_check_price_v1.py`): slot 0 (`v03`) into `v25`, slot 1 (`v07`) into `v26`, slot 2 (`v11`) into `v27`, slot 3 (`v15`) into `v26`. Four copies of the macro per inner block = 16 added instructions (+64 B of IMEM); 64 `vaddc` per 2,048-MAC tile.
- A tile's 64 weight vectors (1,024 B; vector index n = 4 x macro + slot) give, lane-wise mod 2^16 (lane l = big-endian 16-bit word at byte 2l of the vector): `v25 = sum over n%4==0`, `v26 = sum over n%4 in {1,3}`, `v27 = sum over n%4==2`. The pack signature is the lane-wise sum of the three (or kept as three words).
- Accumulators start at zero from three zero-vector loads in the harness (same instruction count as the baseline's four constant loads) and are stored once after the timed loop, so the harness adds no per-tile overhead against the baseline.

## Prediction (SIM-PIPE, `benchmarks/n64/rsp_lane_sum_probe/predict_pipe.py` -> `predictions_pipe.json`)
| Arm | Pipe clk/tile (loop body, 4 inner blocks) | Instructions/tile |
|---|---:|---:|
| baseline (production macro) | 827 | 872 |
| merged constants, no signature | 827 (delta 0) | 872 |
| **signature P2** | **891 (delta +64)** | 936 |

Other placements (all with merged constants), Pipe delta: P1 all four after the first quad +96, **P2 one per quad +64**, P3 one per quad, late +64, P4 spread +112. P2 is chosen (tie with P3, first in the list). Expected IMEM delta +64 B (text 3,664 B -> 3,728 B of 4,096 B for the production overlay).
Price if confirmed: 1,328 tiles x 10 packs x 2 passes x 64 clk / 62.5 MHz = 27.2 ms/token at the 10-pack dense configuration.

## Decision rules for the console (fixed now)
- Metric: paired slope difference sig minus baseline in CPU Count ticks per tile x 4/3 = RSP clk/tile, 4 fixtures, ABBA order (A X X A), lengths 64/256/1,024 tiles, 95% CI (t, df 3), exactly the estimator of `2026-10-24_rsp_stopwatch_physical_v1.md`.
- **Within prediction**: point estimate in [56, 72] clk/tile (64 +/- 8, 12.5%).
- **Cheaper than Pipe**: below 56 (some adds absorbed in stall or dual-issue slots): the 27.2 ms/token price becomes an upper bound.
- **Dearer than Pipe**: above 72 (a VCO or accumulator hazard Pipe does not model): the route price is re-derived before anything is built on it.
- Merge alone (merged minus baseline): within +/- 2 clk/tile (Pipe 0).
- Bit-exact: output hash of merged and sig equals baseline for all 4 fixtures (Ares and console); v25/v26/v27 equal the independent Python lane sums for every sample.
- Context for the expected spread: the earlier stopwatch run found Pipe about 2.2% high on the baseline body (809.4 clk vs 827) and its 4-clk placement differences unresolvable (CI +/-0.09 clk, so a 64-clk effect is resolvable by a wide margin).

## Not claimed by this probe
Kernel-integrated production wiring (the signature DMA out, per-command reset, `GV_STATE` growth, the CPU compare and the re-read path), SP DMA contention in the real streaming loop, and overlap with the CPU companion check. The stopwatch harness is DMA-free by construction.
