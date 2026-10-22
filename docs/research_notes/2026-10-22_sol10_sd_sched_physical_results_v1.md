# SOL10 v2 SD schedule on the physical console: g3l2 + g4l2 results (2026-10-22, v1)

ChatGPT repo-work job zd 20261021-230655-ae20 ported the SOL10 v2 schedule (d6bc9b1, branch `agent/sol10-sd-sched`), froze the SOL10 v3
SIM before any session, built the ROMs and ran 3 strict sessions per build. Its thread then stuck generating in turn 2 (page:
"Connection interrupted", no disk writes after 00:28 PDT), so t64-codesign wrote this note from the strict captures. Console SC64A9NQ69,
physical N64 + Expansion Pak, `scripts/run_heldout_x5_v6_physical.py` (sc64_session + reservation `chatgpt-sol10`, parked after each).

## Answer

**Moving the 8 Engram SD reads into the first PI-idle gap cuts 11.0 ms/token (g3l2) and 11.5 ms/token (g4l2) against the hold
schedule, MEASURED-PHYS, same ROM, paired per session.** The SD job still costs +8.4 / +7.8 ms against no SD: SD reads and PI DMA
share the cartridge bus, so the job (6.80-6.87 ms) can only be moved, not hidden. The schedule lands 1.2 ms (g3l2) and 1.7 ms (g4l2)
above the serialized bus floor (PI loads + SD job; ANALYTIC floor 567.365 / 754.161 ms from the frozen SIM file). Zero SD reads
overlapped a PI weight DMA in any of the 6 sessions (trace check), and no token hit the SD deadline.

| build | p5_steady (no SD) | p5_sd8_hold_steady | p5_sd8_sched_steady | sched - hold (per session) | sched - no SD |
|---|---|---|---|---|---|
| g3l2 (C4 3x2x2) | 560.182 [560.180, 560.220] | 579.620 [579.590, 579.631] | **568.585** [568.535, 568.723] | -10.897 / -11.056 / -11.046 | +8.40 |
| g4l2 (4x2x2) | 748.059 [748.044, 748.062] | 767.423 [767.351, 767.423] | **755.876** [755.811, 755.881] | -11.612 / -11.542 / -11.475 | +7.82 |

Wall ms/token = wall period (TOKEN_BEG to next TOKEN_BEG, mean of periods 1-2), median of 3 strict sessions [min, max]; all MEASURED-PHYS.
Build-to-build drift vs the 2026-10-21 x5 v6 ROMs (which had no sched case): hold +0.64 / +2.27 ms, no-SD -0.05 / +1.20 ms; the paired
within-ROM delta is the decision number.

Where the job lands (token 2, s2 g3l2 / s1 g4l2 traces): held L1 PI_COMPLETE +28.78 / +28.71 ms, SD_JOB_BEG +29.63 / +29.40, SD_JOB_END
+36.49 / +36.26, next PI_ISSUE +36.51 / +36.28. Timed tokens j=1..3 all `job_reason` 1 (scheduled gap); j=0 reason 3 (token-start idle).

## Scores vs frozen predictions

SOL10 v3 = SIM output (`codesign/tools/x5v6_phase_model_v3.py` via `sol10_sd_schedule_predict.py`, file
`benchmarks/n64/heldout_x5_v6/sol10_v3_sim_predictions.json`, sha256 5cde59b6..., committed d6bc9b1 before the first session; its
`status` field says ANALYTIC_PRE_PHYSICAL, but it is SIM output; the file stays unedited). SOL10 v2 = the 11:34 PDT 2026-10-21 ChatGPT
forecast (`zd 20261021-111515-4c6c/sol10_v2_predictions_frozen.json`, sha256 5a183e51...), an LLM forecast made before the 13:5x owner
rule (SIM, not LLMs, for times); it is scored as recorded.

| item | measured (MEASURED-PHYS) | v3 SIM point [80%] | v3 | v2 LLM point [80%] | v2 |
|---|---|---|---|---|---|
| g3l2 sched wall | 568.585 | 568.361 [567.365, 578.239] | HIT +0.22 | 568.5 [566.7, 577.5] | HIT +0.09 |
| g4l2 sched wall | 755.876 | 766.506 [755.008, 778.004] | HIT -10.63 | 755.6 [753.1, 765.5] | HIT +0.28 |
| g3l2 fence wait / token | 42.560 | 43.148 [42.500, 43.795] | HIT -0.59 | 49.5 [43, 58] | MISS -6.94 |
| g4l2 fence wait / token | 74.192 | 82.927 [81.683, 84.171] | MISS -8.74 | 81 [75, 89] | MISS -6.81 |
| g3l2 SD job ms | 6.868 | 6.978 [6.874, 7.083] | MISS -0.11 | 6.83 [6.4, 7.55] | HIT +0.04 |
| g4l2 SD job ms | 6.802 | 6.978 [6.874, 7.083] | MISS -0.18 | 6.86 [6.4, 7.55] | HIT -0.06 |
| deadline hits j=0..3 | [0,0,0,0] x 6 sessions | [0,0,0,0] | HIT | [0,0,0,0] | HIT |
| job reasons j=0..3 | [3,1,1,1] x 6 | [0,1,1,1] | MISS (j=0 only) | - | - |
| SD/PI overlap events | 0 | 0 | HIT | - | - |
| exposed SD PI wait | 0.0 ms | 0 [0, 0.2] | HIT | - | - |

v3 SIM 6/10 HIT, v2 LLM 5/7 HIT. **The g4l2 SIM residual has one cause:** the model takes the first main-thread RSP callback after the
held PI load from the pre-intervention hold trace, and on g4l2 the callback at +29.339 ms came 0.36 ms before L1 completed (+29.700), so
it assumed +40.842 ms. On the console, L1 completed at +28.71 and the job started at +29.38. The phase is a knife edge, not a constant.
SIM fix owed: derive the gap from the PI completion time plus the RSP callback cadence (MEASURED-PHYS: job start 0.69-0.85 ms after
L1 completion on both builds), not a fixed per-G phase; and add -0.11 to -0.18 ms to the SD job constant. The SIM's own test
`test_sol10_phase_breaks_optimistic_g4_early_poll_hypothesis` encodes the falsified g4 assumption; it tests the frozen model, so it
stays, and the recalibrated model must drop it.

## Memory

RDRAM high-water (ROM-emitted, all cases): g3l2 7,759,840 B, g4l2 7,846,240 B: over the strict tier by 162,360 / 248,760 B, under the
stretch limit 8,357,228 B. The sched case adds no memory over hold (same high-water in every case of a session).

## What it changes

- **CDB3 (S1 pick, g5l2, 950.99 ms MEASURED-PHYS with real Engram under the hold schedule):** if the same in-gap move carries to g5l2,
  CDB3 drops to ~940 ms (ANALYTIC, not measured). The g5l2 real-Engram sched run (task step 5) has not run; it needs a new frozen SIM
  file with the corrected phase rule first.
- **SD->SC64-BRAM lookahead stays off** for full-layer loads (171.2 vs 93.35 ms per weight DMA, `2026-10-21_cdb3_sd_bram_physical_results_v1.md`);
  serial in-gap scheduling is the SD path. The remaining ~6.8 ms/token of SD bus time can only go away with fewer or smaller SD reads
  (fewer Engram heads/orders, or rows prefetched into RDRAM a token ahead where the hash allows), not with a better placement.
- fresh3 t64_18 is now gradable: `glm_ds_prompts_20261021/fresh3_t64_16_18_scores_v1.md` (t64_18 section).

## Provenance

- Code: d6bc9b1 (reviewed by t64-codesign 2026-10-22: SD read only on the main thread after `rspq_wait` when `sd_hold && !pending`;
  `sd_service` re-polls under hold, then clears hold and issues the next load with interrupts off; ISR cannot issue under hold; new
  host test `test_sched_early_gap_and_resume`). Kernels staged from the builder's pinned `SOURCE_REF = 8e73370` (same as the
  2026-10-21 x5 v6 batch); console ROM `x5v6_main.c` sha256 = d6bc9b1's.
- ROMs: g3l2 `24d2981a2cc1541bb2c1e700fa9f4107fe5f7d8a3fbad44455e180a589ca2d50`, g4l2 `2bb407118845337915a3687eada5876024f63c5da035689c71f17f3bc150f3aa`.
- Counted captures (all `strict.json` passed, runner rc 0), under `Tensor64-Private/working/heldout_x5_v6_sol10/captures/`:
  g3l2 `20261022T065418Z_g3l2_s1_retry`, `20261022T070013Z_g3l2_s2_strict`, `20261022T070520Z_g3l2_s3_strict`; g4l2
  `20261022T071027Z_g4l2_s1_strict`, `20261022T071646Z_g4l2_s2_strict`, `20261022T072305Z_g4l2_s3_strict`. Driver log
  `remaining_sessions.driver.log` ("ALL REMAINING STRICT PASS").
- Not counted: `20261022T063801Z_g3l2_s1` (runner failed before upload: missing sc64deployer in the worktree `dist/`);
  `20261022T063918Z_g3l2_s1` (ROM ran to DONE, but the SRAM capture step's guard check failed because main moved; USB trace only).
  `capture.log` in every capture shows the legacy `extract_hardware_telemetry.py` "invalid META schema" line; the x5 v6 strict verifier
  reads the SRAM payload itself and is the gate.
- Scores: `codesign/tools/score_sol10_v3_predictions_v1.py` -> `heldout_x5_v6_sol10/scores/sol10_v3_score_v1.json` (private store).
- Tests rerun by t64-codesign 2026-10-22 in the worktree at d6bc9b1: `pytest codesign/tools/test_x5v6_phase_model_v3.py
  experiments/t64_quality/test_heldout_x5_v6.py` 57 passed; `test_x5v6_sched.c` PASS for G,R = 3,2 / 4,2 / 5,2 / 3,3. The job's own logs:
  host tests 41 passed 2 skipped, SIM tests 27 passed (`state/zd/20261021-230655-ae20/{host,sim}_tests.log`).
