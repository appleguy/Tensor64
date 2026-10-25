# Tick prediction registered before any ROM: FFN width 960 against the production shape (t64-codesign, 2026-10-25 11:58 PDT)

Second held-out test of Tick's FFN-width scaling. The first (`2026-10-25_tick_aprime_console_result_v1.md`, commit 02a2f922) measured width 1152 at 773.659 ms per token against 774.476 registered, and a paired drop of -63.422 ms against -61.725 predicted: the measured saving was 1.72 ms (2.8% of the drop) larger than Tick's. One width cannot say why. Width 960 sits twice as far from the calibration width (384 columns below 1344, against 192), so it separates the two readings below. Same shape as before: 10 blocks = 5 groups x 2 layers x 2 loops, width 512, fast PI, real Engram, hold policy, steady state. Sum stays frozen; Tick is the only simulator used. No 960 ROM exists and no probe has run when this note is committed.

## Command (CPU, one thread, niced; nothing physical)

```
cd /Volumes/NVM/AI_Coding_Projects/Tensor64   # HEAD 020583bb; codesign/event_sim last changed e4ce914c (unchanged since the 1152 registration)
PYTHONDONTWRITEBYTECODE=1 nice -n 10 /Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python -m codesign.event_sim.predict \
  --shapes /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/tick_ffn960/shapes.csv --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/tick_ffn960/out
```

shapes.csv (sha256 `77b8bc8e2e16a8126352a133b6168fa3825e6df02780c435487857804867de61`): `name,groups,loops,ffn,pi` rows `D_prod_g5l2_f1344,5,2,1344,fast` and `F960_g5l2_f0960,5,2,960,fast`. Output `predictions.json` sha256 `fe79b098ad1c7d2e0c1956300f1cb6b61ebeac342eb2c808ab68dbdf8e93a684`, `predictions.csv` sha256 `0b9c3aa385744fcba0b754df2790aaf7cb60542da377fea62f518ac580b7f3d5`.

## Registered numbers (SIM-TICK, fast PI, hold policy, steady state)

| shape | ms per token | interval | tok/s | evidence label | CPU / RSP / PI / SD ms | binding | trunk bytes | RDRAM estimate |
|---|---|---|---|---|---|---|---|---|
| 1344 production-like | 836.201 | 826.92 - 847.26 | 1.196 | HELD-OUT-VALIDATED | 358.30 / 471.59 / 712.81 / 6.74 | RSP | 35,586,048 | 7,454,880 |
| FFN 960 | 712.626 | 683.91 - 741.34 | 1.403 | EXTRAPOLATED | 325.42 / 381.10 / 559.14 / 6.74 | RSP | 29,687,808 | 6,563,232 |

Predicted difference (960 minus 1344): -123.575 ms (-14.78%). The two intervals do not overlap (960 tops out at 741.34 ms, 1344 starts at 826.92 ms).

## How each measured outcome will be read (fixed now)

The test statistic is the residual of the paired difference: (measured 960 mean minus measured 1344 control mean in the same session) minus (-123.575). At width 1152 it was -1.72 ms over a 192-column cut. Run-to-run spread within a shape was 0.13 to 0.24 ms.

| residual at 960 | reading |
|---|---|
| -4.25 to -2.55 ms (about -3.4, double the 1152 value) | rate error: the saving grows faster than Tick's linear scaling in proportion to the cut; Tick's per-column FFN rate must be raised by about 2.8% of the cut cost |
| -2.55 to -0.85 ms (about -1.7) | fixed offset: the extra saving does not grow with the cut; look for a per-layer alignment or tile-count effect (18 versus 21 blocks of 64 at 1152; 15 at 960) |
| above -0.85 ms | not reproduced: the 1152 residual was not a systematic effect of width |
| below -4.25 ms | grows faster than the cut: a non-linear effect; a third width is needed |

Separately, the 960 point (not the difference) is inside or outside the registered interval 683.91 to 741.34; the interval test follows the 1152 note (outside means the scaling is refuted, not the console). Both readings stay labelled MEASURED-PHYS against SIM-TICK, and 960 is a second width on one shape only.

## What this does not do

Capacity numbers are ANALYTIC-ONLY (printed by the tool). Shapes with other group or loop counts still need the Tick extensions of the coverage note. Hand-off: none (CPU lane; the console slot is requested only after the 960 ROM builds and the host tests pass).
