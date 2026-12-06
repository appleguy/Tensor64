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

Two config outliers excluded from the fit: dstep (ring_slots=10) and s3s
(recomb skip). The remaining 11 points fit

    tok_ms = 1063.8 + 1.008 * scan_ms     (SIM-TICK), RMSE 5.5 ms.

Held-out validation (leave-one-out on the 11 kept): RMSE 6.3 ms, max 11.7 ms;
holding out s3y0 predicts 1358.0 vs 1355.6 (-2.4 ms); holding out s3p predicts
1361.0 vs 1360.0 (-1.1 ms). The model is calibrated and validated; the two
outliers are reported, not fit.

## 2. Lever ranking (SIM-TICK + ANALYTIC, with uncertainty)

At the floor the token is RSP-bound: rsp_busy 1332 of 1355.6 ms (PHYSICAL
PEBBLE_TL s3y0), PI busy 1119 (PHYSICAL, overlapped), recomb 370/402 already
inside RSP fence windows (PHYSICAL). Ranked by predicted ms saved per 10% cut:

1. **RSP GEMV cycles/record** (3 signed digit planes, ~280 cyc/record estimate):
   ~133 ms saved per 10% (rsp_busy 98% of token, lands ~1:1). Uncertainty:
   SIM-PIPE-UNVALIDATED; 280 cyc/record is an estimate, no Ares per-PC counter.
2. **scan_ms** (prep ~106 + kernel ~142): ~3 ms saved per 10% (b=1.008). Calibrated,
   RMSE 5.5 ms, held-out < 12 ms.
3. **RSP command count** (76800 submits/token): ~2.7 ms per 10%; command overhead
   not separately timed (ANALYTIC).
4. **bytes/token** (20.6 MB, PI busy 1119 overlapped): 0 at floor (rsp 1332 > pi 1119).
5. **overlap order** (recomb 370/402 hidden): ~0; little left to hide.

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

The calibrated model says the floor is RSP-bound (rsp_busy 1332 of 1355.6). The
next console probe should be a single RSP-time cut with PEBBLE_TIMELINE on, built
from main HEAD with the s3u prompt/pack flags (step 0 must print in=1064,out=75):
the cheapest exact RSP-time cut (2-plane GEMV where host proves exactness, or
fewer commands per matvec / batched fence windows), host 160/160 + SCAN_VERIFY,
hand path + sha256 to lead. Ranked patches handed to ds4
(ses_dba58ad35ffeUjTPmykhyMpvSl).

## Reproduce

    python3 -c "from codesign.event_sim.pebble_ladder_calib import summary; print(summary())"
    python3 -c "from codesign.event_sim.pebble_rsp_pipe_score import summary; print(summary())"