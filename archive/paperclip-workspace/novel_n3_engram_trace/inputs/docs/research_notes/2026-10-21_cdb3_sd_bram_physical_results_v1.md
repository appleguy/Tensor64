# CDB3 SD->SC64-BRAM lookahead ROM on the physical console (2026-10-21, results v1)

Predictions B1-B4 frozen 06adb1b (16:42), carried to the fixed ROMs before each rerun (abc5980, 3dd8448):
`2026-10-21_cdb3_sd_bram_rom_predictions_v1.json`. Console SC64A9NQ69, sc64_session + reservation, parked after each run. Captures
under `Tensor64-Private/working/heldout_x5_v6_bram/captures/`. All timings MEASURED-PHYS.

## Answer

**On full-layer weight loads the BRAM lookahead is bit-exact but makes CDB3 much slower: 1658.7 ms/token instead of 951.1 ms.**
Every weight DMA issued while a 512 B SD->BRAM read is outstanding takes **171.2 ms instead of 93.35 ms** (24/24 loads, spread
171.15-171.27 ms; 15 loads with no read outstanding: 93.12-93.63 ms). That is 1.83x slower over the whole 8.27 MB load: the SD read
and the cart-SDRAM PI DMA do not overlap for free on the SC64. The overlap probe (`2026-10-21_sd_pi_overlap_physical_results_v1.md`,
-5.4 ms/token, "weight DMA not slowed") used 64 KiB weight DMAs; that result does not transfer to 8 MB layer loads. The extra
main-thread gap wait (gap service at poll points, not in the ISR) is minor by comparison: PI idle gaps 361 vs 85 ms per 4-token
window (+69 ms/token). Mechanism (for example, whether the SD transfer only finishes when the long DMA ends) is not measured.

| run | ROM | capture | result |
|---|---|---|---|
| 1 | 5333766a (f0590cb) | `bram_20261021-164318` | control case completed; BRAM case: silent `bram_gap_service` failure at prefill tok 2, then `free(-1)` CPU exception in the fail path (`steady_logits` uninitialized past `goto fail`) |
| 2 | c29dc515 (4aebea3: logging + init fix) | `bram_20261021-165148` | `bram_gap why=3 tok=3 j=0 gap=1 reading=0`: the deadline drain released `sd_hold`, so the gap-0 issue was skipped |
| 3 | 9b605638 (e8f6c31: re-take hold after drain) | `bram_20261021-170316` | both cases ran; tokens + logits match, BRAM 1016 issued / 1016 copied / 1016 re-read OK / 0 fail; verifier fails only on trace count `BRAM copy/read mismatch: 25/24` |

The 25/24 is a window-edge artifact: the first BRAM copy in the window (sector 7, t=1266 ticks) belongs to a read issued before the
trace window opened. The verifier pairing should allow one leading copy whose read began before the window; not changed yet.

## Scores (frozen 06adb1b)

| | Prediction | p | Result |
|---|---|---|---|
| B1 | strict verifier PASS | 0.75 | MISS (runs 1-2 ROM bugs; run 3 bit-exact but trace-count fail) |
| B2 | control p5_sd8_hold_steady = 950.99 ms +-0.5% | 0.85 | HIT (951.07 ms, +0.01%) |
| B3 | BRAM - control = -5.4 ms [-7, -2] | 0.65 | MISS (+707.6 ms: 1658.66 vs 951.07) |
| B4 | weight PI per load equal within +-0.5% | 0.8 | MISS (171.16 vs 93.34 ms median) |

## Consequences

- SIM: an SD->BRAM read outstanding during a cart-SDRAM PI DMA stretches that DMA by +77.8 ms at 8.27 MB (MEASURED-PHYS, one
  size point). Do not model SD/PI overlap as free for long DMAs; the -5.4 ms probe number holds only for 64 KiB chunks.
- CDB3 stays on the libcart sd8_hold schedule (951 ms/token). A BRAM variant would have to confine each SD read to a short DMA
  (for example, split the first 64 KiB off the load that follows each issue, copy at that chunk gap, then stream the rest);
  that needs its own predictions and run.
- ROM fixes that stand regardless: `steady_logits` init (4aebea3), loud `bram_gap` failures (4aebea3), hold re-take after the
  deadline drain (e8f6c31).
- Side observation: PI_STATUS read 0x00000004 (error bit) at the run-2 failure; not investigated.
