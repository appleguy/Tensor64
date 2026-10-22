# CDB3 g5l2 real-Engram SOL10 SD schedule on the physical console (2026-10-22, v1)

t64-codesign. ROM `e8319b67a31d13c5384c2ba6a68fcadfaa5d251c16d6ba1afbe072f3cd78dc5c` (merged SOL10 schedule 15256d0, CDB3 g5l2 real
Engram; build `Tensor64-Private/working/heldout_x5_v6_sol10/builds_real_g5l2_v1/g5l2`). Frozen SIM prediction
`benchmarks/n64/heldout_x5_v6/cdb3_g5l2_sched_v4_sim_predictions.json` sha256 `ccf3dffd6283e931...` committed in b862e6f at 03:31 PDT,
before the first session (03:43 PDT). Console SC64 + physical N64 + Expansion Pak, `scripts/run_heldout_x5_v6_physical.py`
(sc64_session, reservation `t64-codesign`, strict verifier, parked after each session).

## Answer

**On CDB3 the merged SOL10 schedule saves only 0.49 ms/token against the hold schedule (MEASURED-PHYS, n=3 strict, median; per
session -0.438 / -0.485 / -0.585 ms).** g3l2/g4l2 saved 11.0/11.5 ms (bab1ca2) because there the held L1 load finishes before the
~29.4 ms RSP callback. On CDB3 it finishes at 29.91 ms (MEASURED-PHYS median), just after the 29.16 ms callback, so the SD job
waits for the next main-thread check at 40.55 ms (the "late" branch; the SIM knife edge in b862e6f). The SIM's predicted job
reasons, deadline hits and overlaps were all exact. Wall time was a HIT and the late-branch magnitude a MISS by +0.97 ms. The
frozen stage-boundary rule (also check at each STAGE_BEG) removes the knife edge for -11.646 ms SIM; that needs a ROM patch and
has not been tested.

| Metric | MEASURED-PHYS (n=3 median) | Frozen SIM (b862e6f) | Verdict |
|---|---:|---|---|
| branch | late (3/3) | P(early) 0.667 | Brier 0.445 |
| sched - hold ms/token | -0.485 | late -1.459 [-2.263, -0.655] | MISS, residual +0.97 |
| sched wall ms/token | 950.494 | 949.531 [947.727, 951.335] | HIT |
| hold wall ms/token | 950.983 | (input) | n/a |
| SD job start ms from TOKEN_BEG | 40.550 | late branch 40.57 callback | HIT |
| job reasons per token | [3,1,1,1] x3 | [3,1,1,1] | HIT |
| SD deadline hits | 0 | 0 | HIT |
| SD reads overlapping a PI DMA | 0 | 0 | HIT |

Score file: `Tensor64-Private/working/heldout_x5_v6_sol10/captures_g5l2_real/score_v1.json` (sha256 `dc18e049d0410d32...`), tool
`codesign/tools/score_cdb3_g5l2_sched_v4_v1.py` (committed 3452a2f after s1 was captured; it only reads the unchanged frozen file;
s3/s4 ran after it was committed).

## Sessions (all kept)

| Session | Capture (captures_g5l2_real/) | Strict | Note |
|---|---|---|---|
| s1 | 20261022T104303Z_g5l2_real_s1 | PASS | |
| s2 | 20261022T104946Z_g5l2_real_s2 | FAIL | USB trace truncated (1,752 vs 5,814 trace events in s1; guest SRAM record intact, CRC differs). The PI/SD overlap errors are derived from the truncated trace. Failed run, not used |
| s3 | 20261022T105934Z_g5l2_real_s3 | PASS | |
| s4 | 20261022T110609Z_g5l2_real_s4 | PASS | |
| (try1/try2) | 20261022T103209Z_g5l2_real_s1, *_try1/_try2 logs | not run | guard env and own reservation failed before any upload |

## SIM re-score of the SOL10 rows (check-point rule 02bf3f1, hold-trace inputs only)

The fixed g4 callback phase (+40.842 ms) was replaced by per-build MEASURED-PHYS check-point tables
(`sd_check_points_v1.json`): the SIM now runs the job at the first main-thread check after its own simulated PI completion of the
held load. Rerun 2026-10-22 04:0x PDT, 59/59 tests pass (`test_x5v6_phase_model_v3.py` + `test_score_x5v6_predictions_v1.py`).

| Build | SIM v3_fixed | SIM rsp_callbacks | MEASURED-PHYS | error v3 -> callbacks |
|---|---:|---:|---:|---|
| g3l2 sched | 568.361 | 568.156 | 568.585 | -0.22 -> -0.43 ms |
| g4l2 sched | 766.506 | 755.278 | 755.876 | +10.63 -> -0.60 ms |

These are retro checks: the check-point tables come from the same builds' hold traces, though never from the sched outcome.
CDB3 g5l2 above is the first held-out test of the rule. It got the branch right and was off by +0.97 ms in the late-branch
magnitude. Open SIM gap: where that ~1 ms goes (post-job resume or hold-case job placement).

## Next

1. Stage-boundary ROM patch (SD check at STAGE_BEG, default-off build flag so existing expected.json stay byte-identical); the
   frozen SIM row is `stage_boundaries` in b862e6f (-11.646 ms). Waits for the graphics branch (one agent branch at a time; its
   VI-off flag edits the same builder).
2. Explain the +0.97 ms late-branch residual before the next freeze.
