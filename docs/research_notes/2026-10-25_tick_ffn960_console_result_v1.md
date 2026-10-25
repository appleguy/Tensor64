# Tick FFN-width test at 960: measured against the registered prediction (t64-codesign, 2026-10-25 12:32 PDT)

Second held-out test of Tick's FFN-width scaling, registered before any 960 ROM existed in `2026-10-25_tick_ffn960_prediction_registered_v1.md` (commit 2dfcf999, 11:57:22 PDT; the ROM was built at about 11:58 and first uploaded at 12:00:07). First test: `2026-10-25_tick_aprime_console_result_v1.md` (02a2f922, width 1152). Shape: 10 blocks = 5 groups x 2 layers x 2 loops, width 512, fast PI, real Engram, hold policy, steady state. The registered numbers are not edited by this note.

## Verdict

**MEASURED-PHYS inside the registered SIM-TICK interval, but the paired difference misses the prediction by -8.90 ms, which falls in the registered row "grows faster than the cut: a non-linear effect; a third width is needed". The result supports neither a rate error nor a fixed offset. Tick's FFN scaling is validated for 1152 to 1344 (point error 0.1%) and is biased low by 7.8 ms (1.1%) at 960; the bias sits in the CPU stages, not in the RSP or PI.**

| quantity | registered (SIM-TICK, EXTRAPOLATED) | measured (MEASURED-PHYS) | difference |
|---|---|---|---|
| FFN 960, ms per token | 712.626, interval 683.91 to 741.34 | 704.853 (runs 704.846, 704.860) | -7.773 ms (-1.09%), inside the interval (20.95 ms above its floor) |
| 1344 control, same session | 836.201, interval 826.92 to 847.26 | 837.324 (runs 837.521, 837.127) | +1.123 ms, inside |
| paired difference (960 minus 1344) | -123.575 ms (-14.78%) | -132.471 ms (-15.82%) | **-8.896 ms residual (7.2% of the predicted drop)** |

Both pairs agree: ctrl_r1 to f960_r1 -132.675 ms, f960_r2 to ctrl_r2 -132.267 ms. Spread within a shape: 0.39 ms (control), 0.01 ms (960). The four 1344 controls of both batches span 837.017 to 837.521.

## Reading against the table fixed before the run

| residual at 960 | reading (registered) | this result |
|---|---|---|
| -4.25 to -2.55 | rate error (double the 1152 value) | no |
| -2.55 to -0.85 | fixed offset (same as 1152) | no |
| above -0.85 | not reproduced | no |
| **below -4.25** | **grows faster than the cut: non-linear, third width needed** | **-8.90 ms: yes** |

The 1152 residual was -1.72 ms (2.8% of that drop); the 960 residual is -8.90 ms (7.2%), 5.2 times larger for a cut twice as long. Two widths cannot tell a step between 1152 and 960 from a smooth super-linear curve.

## Build, host tests, console (CPU build, then the SC64 lock)

Build (niced, 7 s): `/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 scripts/build_heldout_x5_v6.py --builds g5l2 --engram real --pi-fast --text-pad 8192 --ffn 960 --output-root /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/a_prime/ffn0960` (path length equal to the control's `.../ffn1344`, 62 characters, so compiled-in path strings shift nothing). ROM sha256 `635d1933da9305e386fbf0b72f414e5a6e6a7eef9aa276c424c548fe95620030`, 13,582,336 bytes, build id `t64rom1:x5v6g5l2realf960585c39fb6f7502d7c1`, RDRAM estimate 6,563,232 (equal to Tick's figure; limit 8,357,228). Host oracle p5_steady: token 3835, logits CRC32 a983200d / 19dd76ec / e02d965d / 9ac5418c. Host tests (`test_heldout_x5_v6.py`, `test_heldout_x5_v6_engram_real.py`, `test_x5v6_moe_layout.py`) rerun at 11:58: **58 passed in 59 s**. The control is the same 1344 ROM as the first batch (sha256 `5c177b57de37fcc89d262bb7aa60feb5ddc22cea68d9f65d6609bece29e983cc`).

Console: gate `scripts/check_upstream_main_only.sh` ok; driver an unedited copy of `pifast_batch_v3.py` (sha256 `09c975e2...`) run as `V3_ROOT=<a_prime/cap960> V3_INDEX=ffn960_batch_v1.jsonl .venv/bin/python ffn960_batch_v1.py ctrl_r1=<ffn1344> f960_r1=<ffn0960> f960_r2=<ffn0960> ctrl_r2=<ffn1344>`; each session runs `scripts/run_heldout_x5_v6_physical.py --build <dir> --output <capture> --wait-lock 1800 --session-limit 900` inside `sc64_session` (lock, strict verifier, park ROM on exit). No git work during the batch. Console parked afterwards (no lock holder, no reservation at 12:27).

| run | start (PDT) | ROM FFN / sha prefix | strict verifier | errors | hold ms per token | steady ms | RDRAM highwater B |
|---|---|---|---|---|---|---|---|
| ctrl_r1 | 12:00:07 | 1344 / 5c177b57 | passed | 0 | 837.520619 | 822.837 | 8,126,704 |
| f960_r1 | 12:07:48 | 960 / 635d1933 | passed | 0 | 704.846016 | 690.346 | 7,228,056 |
| f960_r2 | 12:14:09 | 960 / 635d1933 | passed | 0 | 704.860395 | 690.290 | 7,228,056 |
| ctrl_r2 | 12:20:31 | 1344 / 5c177b57 | passed | 0 | 837.126848 | 822.902 | 8,126,704 |

Every run: `status completed`, `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1`, uploaded ROM sha256 equal to the build. RDRAM at 960: highwater 7,228,056, 369,424 B under the strict tier (7,597,480) and 1,129,172 B under the limit; 664,824 B above the estimate (same offset as at 1152 and 1344).

## Where the extra saving comes from (MEASURED-PHYS traces, all passing runs; unregistered analysis, scripts `analysis/` in the evidence folder)

Per token (the trace window holds 4 timed tokens). The measured token time is almost exactly CPU busy plus RSP busy (960: 314.5 + 378.3 = 692.8 against 690.3 steady), so the engine split is what matters:

| width | measured steady | CPU busy measured / Tick | RSP busy measured / Tick |
|---|---|---|---|
| 1344 (4 runs) | 822.875 | 357.15 / 355.23 (+1.91) | 468.12 / 467.64 (+0.48) |
| 1152 (2 runs) | 759.275 | 338.47 / 338.79 (-0.31) | 423.20 / 422.39 (+0.82) |
| 960 (2 runs) | 690.318 | 314.53 / 322.34 (**-7.82**) | 378.31 / 377.14 (+1.17) |

Tick's CPU busy falls 16.44 ms per 192-column step; the measured CPU falls 18.68 then 23.94 ms. RSP agrees within 1.2 ms at every width. Tick's PI busy and idle split differs from the trace's in opposite directions at every width, including 1344 (busy lower by 41 to 52 ms, idle higher by 35 to 55 ms; probably a difference in what the trace counts as PI busy, not investigated; token time is unaffected).

Stage time per token (trace STAGE_BEG/END, ms; steps are the drop for 192 columns):

| stage | 1344 | 1152 | 960 | step 1344 to 1152 | step 1152 to 960 |
|---|---|---|---|---|---|
| gemv | 441.05 | 392.72 | 345.72 | 48.33 | 47.01 |
| act | 75.14 | 63.47 | 52.37 | 11.67 | 11.10 |
| quant | 39.98 | 36.24 | 30.66 | 3.73 | **5.58** |
| epilogue | 29.30 | 29.00 | 25.50 | 0.30 | **3.50** |
| norm | 36.81 | 36.93 | 35.79 | -0.12 | **1.14** |
| attention stages, embed, head, rope, kvstore | unchanged within 0.5 | | | | |

GEMV and the activation stage are linear in width, as Tick assumes. Quantize, epilogue and norm drop faster in the second step: their second steps exceed their first by 6.3 ms in total, while gemv and the activation stage, with slightly smaller second steps, give back 1.9 ms; the steady-time step grows from 63.60 ms to 68.96 ms (Tick: 61.74 and 61.87). Stage names do not separate FFN from attention matrices for epilogue and norm, so which matrices these savings come from is not shown by this data.

**Hypothesis, not tested:** the FFN intermediate vector is 3,840 B at width 960, 4,608 B at 1152 and 5,376 B at 1344; the VR4300 data cache is 8 KiB, so the vector (or its pair) may stop evicting other data once it fits within half the cache. The kernel buffer layout was not read for this note. Widths 1024 (4,096 B) and 1088 (4,352 B) would bracket the 4 KiB point.

## What Tick's FFN scaling must change

1. The CPU-side FFN stage costs (activation, quantize, epilogue, norm) must stop scaling linearly in width below 1152: use the measured per-width stage table above for widths 960, 1152 and 1344 (this makes Tick exact at those three widths by construction, so they stop being held-out), and label any other width EXTRAPOLATED.
2. For widths below 1152 the registered interval must widen: at 960 the point bias is 7.8 ms and the paired-drop bias 7.2%; the current interval half-width (about 29 ms) held, but the point error is about 9 times the 1152 value (7.77 against 0.82 ms).
3. The held-out status of "FFN scaling" is: validated 1152 to 1344 (point error 0.1%, drop error 2.8%); at 960 inside the interval, point biased low, drop biased by 7.2%. Not validated below 1152.
4. Next test (own action, no new spend): a third width that discriminates the hypothesis, for example 1024 and 1088, predicted by Tick first with the measured table withheld, then run ABBA. Not started: the lane is paused on the owner's request relayed by zagent-lead at 12:19 PDT.

## Limits

Two widths, one shape, one day, two runs per width, one console. The stage analysis is unregistered and read after the result. The 1152 and 960 controls in two batches agree within 0.5 ms.

## Evidence

Private, never staged: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_aprime/` (`captures960/` strict.json, run_receipt.json, telemetry, traces, runner logs, index `ffn960_batch_v1.jsonl`, driver copy; `builds/ffn0960` ROM, manifest, expected oracle, build log; `tick_ffn960/` shapes and predictions; `analysis/` engines.py, stages.py and their outputs). Scratch copy `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/a_prime/`.
