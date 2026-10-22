# PI DOM1 timing sweep: physical results (2026-10-22 12:2x PDT)

**Evidence class:** MEASURED-PHYS (physical N64 + Expansion Pak + SC64A9NQ69, `sc64_session` + reservation, console parked
after each run, strict verifier `experiments/t64_quality/verify_pi_timing_sweep.py` PASS on every capture).
Probe: `benchmarks/n64/pi_timing_sweep_probe` (agy Flash zd b2c7, review + runner fix 495d602, set D by t64-codesign).
Each config: 512 raw 64 KiB cart->RDRAM DMAs (32 MiB) of a 4 MiB PRNG payload in DFS, IRQs off, word compare against the
host-generated expected buffer; in-session control (5,5,15,1) first and last. Ticks = CP0 count at 46.875 MHz.

Predictions frozen before the runs: sets A-C `2026-10-22_pi_timing_sweep_predictions_v1.json` (9b53812), set D
`2026-10-22_pi_timing_sweep_predictions_setD_v1.json` (aff9a1f).

Captures (private): `/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/`
20261022T192210Z_A, 20261022T192237Z_B, 20261022T192306Z_C, 20261022T192545Z_D, 20261022T192634Z_D
(ROM sha256 A f846fa19, B 03c5d278, C fcb963ad, D 5cb8526f).

## Result

| (LAT,PWD,PGS,RLS) | cycles/16-bit word | MB/s (64 KiB DMA, median) | ratio vs control | bad words / 32 MiB (runs) | frozen speed | frozen errors |
|---|---|---|---|---|---|---|
| (5,5,15,1) control | 8 | 14.81 | 1.000 | 0 (all) | - | - |
| (5,4,15,1) | 7 | 16.82 | 1.1356-1.1359 | 0, 0, 0, 0 | HIT [1.134,1.143] | HIT (0) |
| (5,5,15,0) | 7 | 16.82 | 1.1358-1.1359 | 0, 0, 0 | HIT [1.134,1.143] | MISS (predicted errors) |
| **(5,4,15,0)** | **6** | **19.46** | **1.3138-1.3139** | **0, 0, 0, 0** | HIT [1.310,1.317] | HIT (0) |
| (2,4,15,0) | 6 | 19.46 | 1.3138-1.3139 | 1, 2 | HIT | MISS (predicted 0) |
| (5,3,15,1) | 6 | 19.46 | 1.3136-1.3138 | 500, 532 | HIT [1.309,1.333] | MISS (predicted 0) |
| (2,3,15,1) | 6 | 19.46 | 1.3138 | 552 | HIT | partial (errors, not page-first only) |
| (5,2,15,1) | 5 | 23.00 | 1.5526 | 8,388,608 (all) | HIT [1.549,1.600] | MISS (predicted marginal) |
| (5,1,15,1) | 4 | 28.17 | 1.9020 | 8,388,608 (all) | HIT [1.896,2.000] | HIT (errors) |

**Usable lever:** DOM1 = (LAT 5, PWD 4, PGS 15, RLS 0) streams cart SDRAM at **19.46 MB/s, x1.314 of the current
14.81 MB/s**, byte-exact over 4 x 32 MiB = 128 MiB in two sessions. Below 6 cycles/word nothing is usable.

## Readings

1. Speed is exactly (PWD+1)+(RLS+1) cycles per 16-bit word plus a fixed ~0.22-0.23 ms per 64 KiB DMA (6-cycle: 3.368 ms
   measured vs 3.146 ms of strobes). LAT 2 vs 5 changes a 64 KiB DMA by <= 4 ticks, so LAT is paid once per DMA (or per
   page), not per burst; it buys no speed at 64 KiB and costs 1-2 bad words per 32 MiB, so keep LAT 5.
2. Errors track the /RD low width, not the cycle time: PWD 3 (64 ns low) fails at ~6e-5 of words at 6 cycles, while
   PWD 4 + RLS 0 (80 ns low, 16 ns high) at the same 6 cycles is clean. RLS 0 (16 ns release) is clean at PWD 5 and 4,
   against the frozen RTL hypothesis (2-FF /RD sync) that predicted errors.
3. SC64 PI FIFO flags (SC64 RTL `fw/rtl/n64/n64_pi.sv:318-347`, n64-research corpus): "Read wait" = the N64 strobed /RD
   while the read FIFO was empty; "Read failure" = it strobed again while still waiting. A and B (incl. PWD 3 with 500 bad
   words) ended with flags None; C (PWD 2/1, all words bad) ended with "Read wait, Read failure". So the PWD 3 errors are
   data-capture timing, not FIFO underrun, and the FIFO keeps up at 6 cycles/word. The flags clear only on the N64 reset
   line (`!pi_reset`), not on AUX reboot or upload, so the D sessions started with C's flags set and their after-flags carry
   no information. A flag-clean D run needs one physical reset (optional; data exactness is the authority).
4. Margin: PWD 4 is one step (16 ns of /RD low) above a failing setting. 128 MiB at 0 errors bounds the error rate below
   ~9e-8 per 32-bit word (rule of three: 0 in 33.5 M words, 95%) at this console's current temperature. Any runtime use keeps an integrity
   check on streamed weights (the strict verifier already compares outputs) until a longer soak and a cold/warm pair exist.

## What it is worth (ANALYTIC until the SIM and a console token run say otherwise)

Weight streaming from cart SDRAM is the PI-bound part of the x5v6 token. At equal streamed bytes, the PI busy time falls to
1/1.314 = 0.761 of today; at equal PI time, 31% more bytes stream per token. The ms/token effect depends on how much of
the token is PI-bound versus CPU/RSP-bound and must come from the event simulator (frozen) and a console x5v6 run with the
DOM1 change, not from this table. PI writes (USB log, SD/BRAM paths) at the new timing are untested: the x5v6 opt-in
switches DOM1 to (5,4,15,0) only around weight-stream DMAs and restores (5,5,15,1) before USB/SD traffic until writes
are tested.
