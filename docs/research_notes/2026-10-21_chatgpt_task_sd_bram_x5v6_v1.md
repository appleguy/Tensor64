# Engram SD reads through the SC64 BRAM, overlapped with the weight stream, in the CDB3 x5 v6 runtime
class: repo-work
repo: /Volumes/NVM/AI Coding Projects/Tensor64
decision: Whether CDB3 (the S1 pick, 950.99 ms/token MEASURED-PHYS with libcart-serialized SD reads) gets the measured ~5.4 ms/token SD overlap in its real runtime; t64-codesign reviews the commits, runs the ROM on the console with frozen predictions, and the result updates the CDB3 cost and grades the t64_19 simulator (held-out H5).

## Context (read these first)
- Measured mechanism: `docs/research_notes/2026-10-21_sd_pi_overlap_physical_results_v1.md` (MEASURED-PHYS, strict PASS). An SC64
  `SD_READ` into the 8 KiB BRAM window (0x1FFE0000-0x1FFE2000) is never gated by the arbiter, so it runs during a weight PI DMA from
  SDRAM; an SD read into SDRAM is gated. Issue costs ~155 us (MCU round trip); BRAM->RDRAM copy must use fast PI timing 5/5/15/1
  (header timing is 2.66x slower). libcart `cart_card_rd_dram` waits for PI idle and busy-polls, so it serializes by construction.
- Probe code with the working raw path: `benchmarks/n64/sd_pi_overlap_probe/main.c` (issue, BUSY poll, BRAM copy, integrity re-read).
- Runtime: `benchmarks/n64/heldout_x5_v6/x5v6_main.c` (libcart SD bring-up `:445-467`, the 8 timed reads `:482-494`, IRQ PI chain
  `x5v6_chain.h`, ring `x5v6_ring_sched.h`), builder `scripts/build_heldout_x5_v6.py`, tests `experiments/t64_quality/test_heldout_x5_v6.py`
  and `test_heldout_x5_v6_engram_real.py`, verifier `experiments/t64_quality/verify_heldout_x5_v6.py`. Build used for CDB3 numbers:
  g5l2 real Engram (`/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/build_sol11_r2_g5l2/`). SOL11 results:
  `docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md`.
- Hardware rule: only one PI DMA in flight; the PI chain owns the bus. An SD_READ issue is a register write to the SC64 config space
  (a PI access); it must not be issued while a PI DMA is active unless the probe shows it is safe there. Follow what the probe did.

## Task (increments; commit after each passing step)
1. New SD policy `sd8_bram` beside `sd8_hold`: for each of the 8 Engram reads per token, issue SD_READ to a BRAM slot in a gap of the
   PI chain, let the next weight DMAs run, then copy BRAM->RDRAM with a short PI DMA inserted in the chain at fast timing. Keep
   the libcart path for bring-up and for the integrity re-read outside timed windows.
2. Deterministic schedule: which chain gap each read uses, and a deadline so the Engram vector is in RDRAM before its consumer
   (sd_pass1_ready). If a read is still BUSY at the deadline, wait and count it (telemetry), never skip.
3. Telemetry and verifier: per-token counts of reads issued, reads BUSY at deadline, BRAM copy ticks, exposed wait ticks; byte-exact
   check of every BRAM-delivered sector against the libcart re-read; extend verify_heldout_x5_v6.py and the tests.
4. Host side: unit-test the schedule generator (no read crosses its deadline in the planned order; at most one PI DMA in flight).
5. Build the CDB3 g5l2 real-Engram ROM with cases p5_sd8_hold_steady (control) and p5_sd8_bram_steady; receipts with RDRAM estimate.

## Definition of done
Existing tests pass unchanged (the sd8_hold build reproduces its expected.json byte-for-byte); new tests pass; the g5l2 ROM and receipt
build; README section in `benchmarks/n64/heldout_x5_v6/` with file:line references; final answer lists commits, test output, ROM
path/sha256 and anything left.

## Never touch
The canonical checkout; the physical console, SC64, USB, serial ports, SD card (no deployer, no `sc64_*` scripts, no
`run_*_physical.py`); `/Volumes/NVM/Tensor64-Private/working/**/captures`; git push; other branches; WRX80. Build outputs under
`/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_bram/`. No time estimates in prose.
