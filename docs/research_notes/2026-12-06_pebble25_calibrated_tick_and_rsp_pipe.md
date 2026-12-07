# Pebble-25M calibrated Tick model + RSP dual-issue score (2026-12-06)

Authoring model: ernie (localai), lane for tensor64-lead.
Evidence labels: PHYSICAL = measured console (mac.local
`/Volumes/NVM/Tensor64-Private/results/*`); SIM-TICK = calibrated model;
SIM-PIPE = `codesign/event_sim/rsp_pipe.py` issue estimate; ANALYTIC = arithmetic
on those. No console/emulator/RSP run; both modules are default OFF and change no
frozen path.

## 1. Calibrated model (SIM-TICK, calibrated on PHYSICAL)

Modules: `codesign/event_sim/pebble_ladder_calib.py` (default OFF).

PHYSICAL console ladder (160/160 ids, ms/token; PEBBLE_DONE / PEBBLE_STAGES /
PEBBLE_TOKEN means):

| build | ms/token | scan_ms | note |
|---|---:|---:|---|
| dstep | 1864.9 | 502.7 | outlier: ring_slots=10, boundary stage 592 un-overlapped |
| sol-packed | 1594.4 | 516.0 | Sol patches, CPU scan |
| s3c | 2925.0 | 1845.6 | RSP scan gate, prep dominates |
| s3f | 2010.6 | 947.2 | prep 667 |
| s3j | 1946.0 | 865.8 | prep 586 |
| s3k | 1896.2 | 831.5 | prep 552 |
| s3m | 1649.3 | 584.5 | prep 303 |
| s3o | 1452.1 | 386.3 | head pipeline, kern 41 visible |
| s3p | 1360.0 | 294.9 | one pos/neg Bq table, prep 103 |
| s3s | 1292.1 | 291.6 | outlier: PEBBLE_RECOMB_SKIP, 82 tokens |
| s3t | 1361.2 | 292.0 | PI busy 1106 |
| s3u | 1356.0 | 292.4 | PI busy 1107 |
| s3y0 | 1355.6 | 291.9 | RSP-bound floor: rsp_busy 1332 of 1355.6 (98%) |
| s3y1 | 1108.5 | 293.3 | lagged-vand GEMV: rsp_busy 869, stage 195, stall 154 |
| s3y2 | 1090.7 | 292.4 | +TIL04 400-B: rsp_busy 871, stage 136, stall 93.5; pi_bytes 19.94 MB |

**Two regimes.** The scan-bound ladder (sol-packed + s3c..s3u; scan_ms 292..1846)
fits `tok_ms = 1064.3 + 1.007 * scan_ms` (SIM-TICK), RMSE 5.7 ms, LOO 6.7 ms;
holding out s3y0 predicts 1358.4 vs 1355.6 (scan-bound, +2.8 ms), holding out s3p
1361.4 vs 1360.0 (+1.4 ms). This relation is **invalid at the s3y1/s3y2 floor**:
scan_ms is unchanged (~292) but tok drops to 1108.5/1090.7 because rsp_busy fell
to 869/871 (lagged-vand + TIL04) and stage to 195/136. The floor is set by
rsp_busy ~869-871 and PI busy ~1113-1133, not by scan_ms. Two config outliers
excluded: dstep (ring_slots=10) and s3s (recomb skip).

**PI floor really is:** pi_busy_hi 1133/1113 ms (PHYSICAL s3y1/s3y2), pi_busy_lo
987/959, effective PI rate ~17.8 MB/s (pi_bytes 19.94 MB / 1.1128 s); the ring is
64 slots with 0 misses and a 93.5 ms (s3y2) / 154.5 ms (s3y1) ring-empty stall.

## 2. Lever ranking (SIM-TICK + ANALYTIC, with uncertainty)

At the s3y0 floor the token was RSP-bound (rsp_busy 1332 of 1355.6, PHYSICAL);
at the s3y1/s3y2 floor it is PI/RSP-bound (rsp_busy 869/871, pi_busy_hi 1133/1113,
stall 93.5/154.5 ring-empty, PHYSICAL). Ranked by predicted ms saved per 10% cut
(s3y0 floor):

1. **RSP GEMV cycles/record** (3 signed digit planes, ~280 cyc/record estimate):
   ~133 ms saved per 10% (rsp_busy 98% of token, lands ~1:1). Uncertainty:
   SIM-PIPE-UNVALIDATED; 280 cyc/record is an estimate, no Ares per-PC counter.
2. **scan_ms** (prep ~106 + kernel ~142): ~3 ms saved per 10% (scan-bound b=1.007).
   Calibrated, RMSE 5.7 ms, held-out < 12 ms; invalid at the s3y1/s3y2 floor.
3. **RSP command count** (76800 submits/token): ~2.7 ms per 10%; command overhead
   not separately timed (ANALYTIC).
4. **bytes/token** (20.6 MB, PI busy 1119 overlapped at s3y0): 0 at s3y0 floor
   (rsp 1332 > pi 1119); binds at s3y1/s3y2 (pi 1113 > rsp 871).
5. **overlap order** (recomb 370/402 hidden at s3y0; 416/509 at s3y2): ~0; little
   left to hide.

**PI / stall levers at the s3y1/s3y2 floor** (Tick PI rate; pi_bytes 19.94 MB,
effective 17.8 MB/s, idle 19.47 MB/s):

1. exact byte cuts (padding, scale tail): 1% -> save ~105 ms, 2% -> ~116 ms
   (ANALYTIC on Tick PI rate; padding/scale-tail bytes not separately counted).
2. raise PI MB/s (DMA burst/length/alignment): idle 19.47 -> pi_ms 1017.5
   (save ~95 ms vs pi_busy_hi 1112.8).
3. ring/prefetch across layers (hide the ring-empty stall): stall 93.5 ms (s3y2)
   / 154.5 (s3y1); fully hidden -> tok 997.2 (-8.6%); realistic 40-90 ms because
   pi_busy_hi 1112.8 > tok so the stall is partly overlapped.

## 3. RSP dual-issue / pipeline / hazard score (SIM-PIPE-UNVALIDATED)

Module: `codesign/event_sim/pebble_rsp_pipe_score.py` (default OFF). Scores the
live straight-line inner schedules with `rsp_pipe.py`; issue-slot utilisation is
dual_issue_pct, stalls are the rsp_pipe breakdown.

| schedule | instructions | cycles | dual% | stalls |
|---|---:|---:|---:|---|
| wide GEMV `.Lblk6wide` inner block | 197 | 152 | 29.61 | none |
| scan v4 pass-1 loop body | 28 | 39 | 2.56 | vu_raw 12 |
| scan v4 dot inner loop body | 9 | 11 | 9.09 | vu_raw 3 |

Ranked reorder/pairing candidates vs the wide baseline (cycles saved, NOT
byte-checked, may change numerics):

1. drop vand refill (2-plane where host proves exactness): 148 instr, 103 cycles,
   dual 43.69%, saves **49 cycles/inner block**.
2. hoist out-pointer addiu to block end: 151 cycles, dual 30.46%, saves **1 cycle**.

Ares per-PC validation (`rsp_pipe_ares_compare.py`) needs an ELF + profile TSV not
in the repo, so all rsp_pipe numbers stay SIM-PIPE-UNVALIDATED.

## 4. Next physical probe

The s3y1/s3y2 floor is PI/RSP-bound (rsp_busy 869/871, pi_busy_hi 1133/1113,
stall 93.5/154.5 ring-empty). The next console probe should be a single PI/stall
cut with PEBBLE_TIMELINE on, built from main HEAD with the s3u prompt/pack flags
(step 0 must print in=1064,out=75): the cheapest exact PI cut (cross-layer
prefetch to hide the ring-empty stall, or a DMA burst/length/alignment raise of
the ~17.8 MB/s effective rate, or a padding/scale-tail byte cut), host 160/160 +
SCAN_VERIFY, hand path + sha256 to lead. Ranked patches handed to ds4
(ses_dba58ad35ffeUjTPmykhyMpvSl).

## 5. Ring-depth queue curve (SIM-TICK, calibrated on PHYSICAL s3y2/s3y3)

PHYSICAL anchors: s3y2 (ring 14 groups, 1,898,400 B pool, stall 93.5 ms, tok
1090.7) and s3y3 (ring 4 groups, 542,400 B pool, resident 1,216,000 B, stall
494.885 ms, tok 1291.861, rsp_busy 861.192, pi_busy_hi 1047.197). Group size
135,600 B; stream ~137-146 groups/token. Fit `stall = a + b/N` (N ring groups)
on the two PHYSICAL points: a = -67.10, b = 2247.95 (SIM-TICK, 2-point, no holdout
available — both points consumed by the fit).

(a) stall vs ring groups/bytes (SIM-TICK from the fit):

| N groups | ring bytes | stall ms |
|---:|---:|---:|
| 2 | 271,200 | 1056.9 |
| 4 | 542,400 | 494.9 (PHYSICAL s3y3 494.885) |
| 6 | 813,600 | 307.6 |
| 8 | 1,084,800 | 213.9 |
| 9 | 1,220,400 | 182.7 |
| 10 | 1,356,000 | 157.7 |
| 12 | 1,627,200 | 120.2 |
| 14 | 1,898,400 | 93.5 (PHYSICAL s3y2 93.5) |
| 16 | 2,169,600 | 73.4 |
| 20 | 2,712,000 | 45.3 |

(b) FIFO out-of-order reclaim cliff 4 vs 14 (SIM-TICK): stall 494.9 (N=4) vs
93.5 (N=14), delta 401.4 ms. The 4-group ring cannot cover the ~137-146
group/token stream, so reclaim stalls dominate; 14 groups cover it with 0 misses
(PHYSICAL s3y2 ring_misses=0).

(c) residency vs all-1.9 MB ring (PHYSICAL + ANALYTIC): going 14->4 groups saves
1,356,000 B (1.356 MB) of resident pool (1,898,400 -> 542,400 B); s3y3 resident
1,216,000 B includes the 577,600-B out_proj plus ~9-10 ring groups worth of
residency. Keeping out_proj resident + ~9-10 ring groups costs ~0.6-0.9 MB extra
heap vs the all-1.9 MB ring, and the SIM-TICK stall at N=9-10 is 182.7/157.7 ms
(vs 93.5 at N=14). Estimated tok if stall were cut to the N=14 floor at s3y3:
1291.861 - 494.885 + 93.5 = 890.5 (SIM-TICK est; invalid to read as PHYSICAL).

**Recommendation (one ROM):** resident out_proj + 10 ring groups (1,356,000 B
pool), not 4 and not all-14. N=10 keeps the stall at SIM-TICK 157.7 ms (well
below the 494.9 ms at N=4) while staying ~0.54 MB under the all-1.9 MB ring; the
extra heap is bounded (~0.6-0.9 MB) and ring_misses stays 0. Hand the ROM path +
sha256 to lead; do not run console/sc64deployer here.

## Reproduce

    python3 -c "from codesign.event_sim.pebble_ladder_calib import summary; print(summary())"
    python3 -c "from codesign.event_sim.pebble_rsp_pipe_score import summary; print(summary())"