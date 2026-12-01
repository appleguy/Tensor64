# Pebble-25M: RSPQ dispatch, activation prologue and I/O against the 0.122 s/token slack

t64-lead, 2026-12-01. Closes next-action 5 of `2026-12-01_pebble25_rsp_tile_gemv.md` §8.
**Evidence class: ANALYTIC**: exact shapes from the real pack manifest × one MEASURED-PHYS
anchor. No console run.

## Inputs
- Shapes: mac.local `~/T64-build/pebble-real-20261201/out/pack.real.manifest.json` (21 quantized
  matrices). Σrows = **32,882** outputs/token, Σcols = **20,064** activations/token,
  Σ⌈rows/8⌉ = **4,114** 8-row block-rows. The tile count (8×64) is ~49,500
  (`…rsp_tile_gemv.md` §5).
- RSPQ cost, MEASURED-PHYS: the ROM 1a resident window holds a "~0.9–1.0k-tick RSPQ round trip"
  (CP0 46.875 MHz ⇒ ≤ 21.3 µs), and one-tile-per-command drivers ran at 28–29 MMAC/s vs
  120.7–129.4 for whole-matrix commands (`ULTRA_DECISION_LEDGER.md:178`,
  `2026-10-27_multi_position_decode_study_v1.md:72`). A round trip includes submit and drain, so
  it is an upper bound for a command inside a streamed queue. The null-command baseline is
  still unmeasured.
- Slack: 0.761 s budget − 0.639 s RSP GEMV issue = **0.122 s/token**.

## Result

| term | count/token | price | ms/token |
|---|---:|---|---:|
| RSPQ, **one command per matrix** (kernel DMAs its own tile rows, §5) | 21 | ≤ 21.3 µs | **≤ 0.45** |
| RSPQ, one command per 8-row block-row | 4,114 | ≤ 21.3 µs | ≤ 87.7 (72 % of slack) |
| RSPQ, one command per tile | ~49,500 | ≤ 21.3 µs | ~1,055 (infeasible) |
| activation prologue (FP32 → Q15 + layout permute), RSP | 20,064 values | ~4 cycles @ 62.5 MHz | ~1.3 |
| activations in, SP DMA | 40,128 B | 4 B/clk | 0.16 |
| Q10 outputs back, SP DMA | 65,764 B | 4 B/clk | 0.26 |
| Q10 → FP32 on the CPU (concurrent with RSP) | 32,882 | ~10 cycles @ 93.75 MHz | ~3.5 (CPU side) |

With one command per matrix, the non-GEMV RSP-side terms total **≈ 2.2 ms/token**, about 2 % of the
slack. The CPU-side conversion (~3.5 ms) runs while the RSP works on the next matrix, and counts
against the CPU's own share of the 0.761 s wall.

## Design rule this fixes
- **One RSPQ command per matrix**, with the tile-row DMA done inside the kernel (the §5 double
  buffer). Never one command per tile. One command per block-row is the fallback only if DMEM
  forces it, and then it costs ~88 ms.
- Ordering: queue all of a layer's matrices back to back. The overlay switch then happens once
  per layer, not per command (`rsp_imem_paging_design.md:70`: a repeat command on the current
  overlay avoids the switch).

## Not covered
- The CPU's own per-token work (Mamba-2 scan, norms, attention over KV, sampling) runs concurrently
  and needs its own price against 0.761 s. That is the next unpriced term.
- The 4 cycles/value prologue and 10 cycles/value conversion are estimates, not instruction counts.
