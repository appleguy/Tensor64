# Task: event-based token simulator v1 (replay x5v6 ROM traces), 2026-10-22

Lead/reviewer: t64-codesign. Writer: local GLM/DS (glm-lead picks model and window; free, no paid inference). Engine choice and
reasons: `2026-10-22_event_sim_engine_verify_v1.md`. Owner basis (selector 09:26): "Event-based token sim (Recommended) ... I like
using CP-SAT for schedule search and Perfetto for timelines. Verify the SimPy choice." CPU pipeline modeling is out of scope (later).

## Deliverable
New package `codesign/event_sim/` (Python, SimPy 4.1.2; pin the version in the module and fail if another is installed), tests in
`codesign/event_sim/test_*.py` (`python3 -m pytest codesign/event_sim -q` from the repo root). No edits outside `codesign/event_sim/`
except a short results note. Commit in small steps to main with `git commit -- <paths>` only; never `git add -A`. A console batch
may be running: every tracked edit is written, committed and pushed in one command (an uncommitted tracked file stops the batch).

## Model
- Time = integer CP0 ticks (46,875,000 per second). Same-tick ordering rules are explicit and unit-tested.
- Resources: CPU main thread; ISR (preempts the main thread with `Process.interrupt`, costs its measured ISR_ENTER->EXIT time);
  RSP (one command at a time, FIFO); cart bus (weight PI DMA and SD reads mutually exclusive, at most one PI DMA in flight);
  ring slots (states LOADING/LOADED/READY as in EV_SLOT); cache ops and fences as CPU intervals.
- Input 1: x5v6 ROM trace CSV `t_ticks,engine_src,type,arg,detail` (enum `benchmarks/n64/heldout_x5_v6/x5v6_trace.h`).
  Build an operation graph from it: CPU stages (STAGE_BEG/END), RSP submits/waits, PI issue/complete per load k, SD jobs/reads,
  fences, cache ops, token boundaries. Durations per operation type come from a CALIBRATION trace, never from the trace being predicted.
- Input 2 (later, optional): Chakra plan nodes from `codesign/tensor64_codesign/chakra_plan.py`, so designs without a ROM can run.
- Policy is code, not data: the SD schedule policies (hold, sched with the gap rule, sched + stage-boundary check of 53fe4b5) are
  implemented in the model (read `x5v6_main.c` `sd_service`, `stage_hook`, `rsp_gemv`, `w7_chain_sd_gap_ready`), so a policy can
  be simulated on a trace recorded under another policy.
- Output: per-token wall, per-engine busy/idle, queue waits, invariant results, and a Perfetto JSON written via
  `codesign/tensor64_codesign/perfetto.py` with measured and simulated tracks side by side.

## Acceptance (in order; report each)
1. Synthetic unit tests with exact expected ticks: CPU/RSP overlap, one PI DMA, an SD read blocked by PI, 3-slot ring, ISR preemption.
2. Self-replay consistency (not validation): replay each SOL10 stage capture's hold trace with its own durations; token wall within 0.1%.
3. Held-out A (retrodiction, labelled so): calibrate only on `p5_steady` + `p5_sd8_hold_steady` of the SOL10 stage sessions
   (`/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_stage_boundary/{20261022T155408Z_g5l2_stage_s1,
   20261022T160240Z_g5l2_stage_s2_attempt1,20261022T161111Z_g5l2_stage_s3_attempt1}/trace/`), commit the prediction for
   `p5_sd8_sched_steady` (stage-check policy) BEFORE reading that case's trace, then score: MEASURED-PHYS sched-hold -7.976 ms/token;
   target |error| <= 0.8 ms (10% of the delta). Name the displaced operations that the analytic SIM (-11.646) missed.
4. Held-out B: same procedure for ROM e8319b67 (no stage check; strict-PASS sessions only:
   `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_g5l2_real/{20261022T104303Z_g5l2_real_s1,
   20261022T105934Z_g5l2_real_s3,20261022T110609Z_g5l2_real_s4}`; s2 failed strict, never use it; MEASURED-PHYS late branch -0.485 ms, see
   `2026-10-22_cdb3_g5l2_sched_physical_results_v1.md`).
5. Then (t64-codesign runs the console): a frozen prediction for one new stage-checkpoint placement, run 3x under sc64_session.

Labels: every number SIM / MEASURED-PHYS / ANALYTIC with a path. No LLM-estimated timings anywhere (owner 10-21 13:5x).
Stop and report if a trace field or policy rule is ambiguous; do not guess hardware behavior.
