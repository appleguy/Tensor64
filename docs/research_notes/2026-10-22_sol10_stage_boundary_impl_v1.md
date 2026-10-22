# SOL10 stage-boundary SD checkpoint: implementation and host validation (2026-10-22)

**State: implemented, opt-in ROM BUILT, NOT PHYSICALLY RUN.** Branch `agent/sol10-sd-sched` in the single authorized SOL10 worktree. No canonical edits, push, or SC64 operation. This patch is the next increment after the 9/9 CDB3 timed-token main-thread `STAGE_BEG act` opportunities were identified in the existing three strict-PASS CDB3 captures.

## Change

- `X5V6_SD_STAGE_CHECK` opt-in flag, default OFF; builder `--sd-stage-check` allowed only for dense g5l2 with real Engram (non-BRAM). Legacy normal and VI-off builds with and without A2 (four staging combinations) yield **exactly the same staged main.c bytes** when flag OFF, tested against unmodified origin/main builder staging.
- Only `POL_SD_SCHED` on main-thread `STAGE_BEG` may call `sd_service(false)`, and only if `sd_pending && chain.sd_hold && !chain.pending`. The service rechecks the PI state internally. Never read from SD in the ISR; do not issue a new weight PI DMA until hold is released by the completed SD job.
- Failure is sticky: if the stage callback returns false from SD service, set `sd_stage_failed`. Checked boundaries in `rsp_gemv`, `stream_prepare_layer`, `stream_token_end`, and both prefill and timed `e_step` reject it. Because `stage_hook` itself returns void, this ensures no failed SD job can produce accepted case output. Host `test_x5v6_sd_stage_gate.c` injects failure and verifies it prevents further service and passes through the checked-boundary predicates.
- The generated oracle is unchanged: `expected.json` for all three cases is identical to the prior CDB3 g5l2 real Engram build `builds_real_g5l2_v1/g5l2`.

## Host and build evidence

- Host tests: `pytest experiments/t64_quality/test_heldout_x5_v6.py experiments/t64_quality/test_heldout_x5_v6_engram_real.py codesign/tools/test_x5v6_phase_model_v3.py`: **92 passed, 2 skipped**. Log: `Tensor64-Private/working/heldout_x5_v6_sol10/analysis_stage_boundary_v1/stage_host_tests.log`.
- New opt-in ROM: `Tensor64-Private/working/heldout_x5_v6_sol10/builds_stage_boundary_g5l2_v1/g5l2/x5v6_g5l2.z64`, SHA256 **a64a7d2223306da1ba976c58230979d0e579aef04c4db75ebaf7a2e54c5ca2d1**. ELF alongside it. The builder's I-cache alias and hotset audits passed. RDRAM conservative estimate **7,454,880 bytes**, not a physical high-water measurement.
- New pre-physical frozen **SIM** artifact: `benchmarks/n64/heldout_x5_v6/sol10_stage_g5l2_sim_predictions_v1.json`, SHA256 **e1956fb90c8be80cc6245c64455b867240b61c4d9869556b175e41f9537c817f**; generator `codesign/tools/freeze_sol10_stage_boundary_v1.py` copies the **already frozen, untouched** `rules.stage_boundaries.branches.early` output from `cdb3_g5l2_sched_v4_sim_predictions.json`. No LLM timing guesses or fitting to the new-stage physical result.
- SIM forecast (not hardware): new `sched - hold = -11.646 ms/token`, engineering interval [-12.450, -10.842]. Absolute scheduled wall **939.344 ms/token** [937.540, 941.148], subject to ROM layout offsets. Expected SD job reasons [3,1,1,1], zero deadlines and zero SD/PI overlaps. Baseline prior-ROM actual schedule - hold was -0.485 ms/token, but it did NOT have the new checkpoint.

## Physical acceptance still required

1. Re-check canonical/agent guards and SC64 reservation immediately before each hardware session. If origin/main has advanced, rebase the **clean committed** branch and re-run both guards. Never clean or stash canonical edits.
2. Run the new ROM only with the existing sc64_session physical runner and release the lease after each session. Stop immediately on first strict failure and preserve raw capture. Obtain **3/3 strict PASS** for all cases in the new ROM; trace zero SD/PI overlap, deadline zeros, unchanged numerical oracles, measured RDRAM high-water.
3. Score same-ROM paired `p5_sd8_sched_steady - p5_sd8_hold_steady` with mean TOKEN_BEG periods 1–2, then median across strictly passing sessions, versus the frozen SIM interval. Do not mistake stage-to-current-job gap (10.47 ms MEASURED-PHYS on the old ROM) for actual saved time.

**Limits:** This is BUILD + HOST verification, not an assertion of a physical speedup. The prior 9/9 stage checkpoints came from ROM e8319b67 (old schedule) and are a measured scheduling opportunity; the new ROM itself has no physical capture yet.
