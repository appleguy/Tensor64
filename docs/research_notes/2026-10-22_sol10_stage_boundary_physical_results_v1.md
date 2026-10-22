# SOL10 stage-boundary SD schedule, CDB3 g5l2 real Engram: physical results (2026-10-22)

**MEASURED-PHYS: strict PASS 3/3; same-ROM paired median SD schedule savings 7.976 ms/token.** New checkpoint on the physical N64 moves SD service from roughly 41 ms to roughly 30 ms after token start, but converts only 7.98 ms/token of that opportunity into wall-time savings. The frozen SIM's -11.646 ms/token point and engineering interval both **MISS**. No adjustment of the frozen forecast was made.

Scope: original N64 + Expansion Pak, SummerCart64 SC64A9NQ69, g5l2 dense FFN1344, **real Engram**, 128-token prompt. ROM sha256 `a64a7d2223306da1ba976c58230979d0e579aef04c4db75ebaf7a2e54c5ca2d1`. Build `Tensor64-Private/working/heldout_x5_v6_sol10/builds_stage_boundary_g5l2_v1/g5l2`, `--sd-stage-check`; default-off behavior unchanged. Same three cases run inside each ROM session: p5_steady, p5_sd8_hold_steady, p5_sd8_sched_steady. Wall time is the average of TOKEN_BEG periods 1 and 2 per session, followed by median across **three independently strict-PASS sessions**.

## Main result

| g5l2 real Engram case | Wall ms/token median [min, max] (MEASURED-PHYS) |
|---|---:|
| `p5_steady` (no SD) | 933.185 [933.154, 933.186] |
| `p5_sd8_hold_steady` | 951.181 [951.166, 951.223] |
| **`p5_sd8_sched_steady` + stage check** | **943.238 [943.189, 943.240]** |
| **Scheduled - hold, paired within each session** | **-7.976 [-7.985, -7.941] ms/token** |

Paired deltas in capture order: **-7.940704, -7.985291, -7.976437 ms/token**. Throughput improvement versus hold: **0.842%**, wall-period approximately **1.060 tok/s** scheduled (the no-SD control is faster at 933.185 ms/token). Scheduled adds ~10.05 ms/token over no-SD, not zero; SD cartridge-bus work is not magically hidden.

## Frozen SIM scored without refit

Frozen before the first physical upload: `benchmarks/n64/heldout_x5_v6/sol10_stage_g5l2_sim_predictions_v1.json`, SHA256 `e1956fb90c8be80cc6245c64455b867240b61c4d9869556b175e41f9537c817f`. This references the previously frozen CDB3 v4 SIM stage-boundary arm. The interval is an engineering 80%-target interval, **not empirically calibrated coverage**.

| Metric | SIM point [engineering interval] | Strict median | Score |
|---|---|---:|---|
| Sched - hold (ms/token) | -11.646 [-12.450, -10.842] | **-7.976** | **MISS**; residual +3.670 ms |
| Scheduled wall (ms/token) | 939.344 [937.540, 941.148] | **943.238** | **MISS**; residual +3.894 ms |
| Scheduled job reasons j=0..3 | [3,1,1,1] | [3,1,1,1], 3/3 | HIT |
| Scheduled SD deadline hits | [0,0,0,0] | [0,0,0,0], 3/3 | HIT |
| SD reads overlapping weight PI DMA | 0 | 0, 3/3 | HIT |

**Important:** the intervention works, but the SIM overestimates the savings by 3.670 ms/token. Job placement alone is not an adequate throughput prediction; model CPU/RSP work displaced by the synchronous stage callback and downstream PI issue timing before the next freeze.

## Mechanism and safety invariants

From the three strict trace captures, timed tokens j=1..3 (nine observations total): held L1 PI_COMPLETE median **29.731 ms**, first main-thread STAGE_BEG after that PI completion median **30.104 ms**, actual SD_JOB_BEG median **30.114 ms** (range 29.720–30.171). The first eligible stage is `act` or `epilogue` depending on relative RSP/PI completion ordering. Old scheduler's SD start was ~40.55 ms, and hold on the new ROM starts ~41 ms. SD job duration median across sessions **6.701 ms/token**, 6.694–6.723 range; scheduled ring fence wait median **105.690 ms/token**, 105.582–105.737 range.

All scheduled captures: four SD jobs per timed window, eight 512-byte sector reads per token, reason [3,1,1,1], **zero** forced SD deadlines, **zero** exposed SD PI wait, **zero** SD/weight PI overlap, and strict numerical checks pass. The same-ROM hold control has reason [3,2,2,2] and three forced deadlines per window. The SD service executes on the main thread, only with `sd_hold && !chain.pending`; the callback's sticky failure flag is checked at decoder boundaries.

Physical RDRAM high-water **8,118,384 B**, identical across cases. Below the hard 8,357,228 B limit by **238,844 B**; above the stricter 7,597,480 B tier by **520,904 B**. This is a strict PASS under the hard tier, not a claim that the stricter target was met.

## Raw evidence, reproducibility, and console lifecycle

All raw evidence is retained below `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_stage_boundary/`:

- s1: `20261022T155408Z_g5l2_stage_s1`, strict PASS (ROM a64a7d22)
- s2: `20261022T160240Z_g5l2_stage_s2_attempt1`, strict PASS (same ROM)
- s3: `20261022T161111Z_g5l2_stage_s3_attempt1`, strict PASS (same ROM)

Each contains `strict.json`, `run_receipt.json`, unfiltered guest USB log, SRAM telemetry, and per-case trace CSV/JSON. The validator checked numeric oracles and trace invariants independently. Legacy `extract_hardware_telemetry.py` emits an `invalid META schema` message on x5v6 SRAM, but the separate **x5v6 strict validator** parses SRAM correctly and reports PASS, so the legacy warning is not the grade.

Reproduce with `codesign/tools/score_sol10_stage_physical_v1.py <s1_path> <s2_path> <s3_path> --output <json_path>`. Frozen scoring output `Tensor64-Private/working/heldout_x5_v6_sol10/analysis_stage_boundary_v1/stage_score_3strict_final.json` SHA256 **96deb8123f2cb69aa910e3c7b23cbe797f064f50f9f1c9f180d3e6b42b4cde79**; it includes each capture's strict SHA256, ROM SHA256, per-session metrics, timing events, residuals, and grading. Host tests before this physical batch: **92 passed, 2 skipped**; baseline oracle JSON unchanged for all three cases; I-cache alias/hotset audits passed for the opt-in ROM.

One uncounted preflight at 16:10:17 UTC refused SC64 because t64-codesign briefly held the lock for a git-only operation; **no ROM upload occurred**. Once released, s3 ran normally. The SC64 session runner parked the console using pinned park ROM `019da4e5` after each accepted capture. Final SC64 status: no lock holder or reservation.

## Recommended next increment

First explain the **+3.670 ms/token SIM residual** using measured per-stage CPU/RSP and PI issue timelines. Distinguish SD-start timing from how much useful compute was displaced at the newly inserted synchronous callback. Then freeze an overlap-aware simulator prediction before testing alternative stage checkpoint placements. Keep this experimental variant default-off until the capacity/speed tradeoff and RDRAM strict-tier overage are resolved. Do not backfit the frozen stage SIM; preserve it as the preregistered miss.
