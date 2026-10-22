# Event-based token simulator v1 (SimPy replay of x5v6 ROM traces): first implementation
class: repo-work
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
decision: Whether an event-replay SIM explains the schedule effects the analytic SIM missed (SOL10 stage checkpoint -7.976 vs SIM -11.646 ms/token; A2 router +6..13 vs SIM +2.38) within 10% of each delta, so later schedule and architecture picks use it. t64-codesign reviews every diff, merges, and runs all console checks.

Owner (selector 2026-10-22 09:26 PDT, verbatim): "Event-based token sim (Recommended) ... I like using CP-SAT for schedule search and
Perfetto for timelines. Verify the SimPy choice." Owner 10:2x: ChatGPT Web writes the first implementation; local GLM later tests
and audits it. Standing rule: times come from the simulator or the console, never from LLM estimates.

## Spec (read first, it is the contract)
`docs/research_notes/2026-10-22_task_event_token_sim_v1.md` (model, inputs, acceptance 1-5) and
`docs/research_notes/2026-10-22_event_sim_engine_verify_v1.md` (SimPy 4.1.2 conditions: integer CP0 ticks, explicit same-tick
ordering with exact-tick tests, model layer separate from the engine). Where this file and the spec differ, this file wins:
the writer is you (not GLM), and you commit on your own branch (not main).

## Where to work
- Your leased worktree: `/Volumes/NVM/AI_Agent_Runtime/worktrees/Tensor64-codesign-eventsim-20261022`, branch
  `agent/codesign-eventsim` (lease to 2026-10-23 10:37 PDT). Commit there with `git commit -- <paths>`; never `git add -A`, never push.
- New code only under `codesign/event_sim/` (plus one results note under `docs/research_notes/` at the end).
- Python: make a venv at `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-venv` with `simpy==4.1.2 pytest`; the package
  fails at import if another SimPy version is loaded. Tests: `<venv>/bin/python -m pytest codesign/event_sim -q` from the worktree root.
- Inputs are read-only: trace enum `benchmarks/n64/heldout_x5_v6/x5v6_trace.h`, ROM source `benchmarks/n64/heldout_x5_v6/x5v6_main.c`
  (`sd_service`, `stage_hook`, `rsp_gemv`, `w7_chain_sd_gap_ready`), `codesign/tensor64_codesign/perfetto.py` (write Perfetto through
  it), `codesign/tensor64_codesign/chakra_plan.py`, captures under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_*/`.

## Increments (one per turn; after each, answer with STATUS: CONTINUE and stop; I review and send the next turn)
1. NOW: trace parser + operation graph + engine model (CPU main thread, ISR via `Process.interrupt`, RSP FIFO, cart bus with PI and
   SD mutually exclusive and one PI DMA in flight, ring slots per EV_SLOT, cache ops/fences as CPU intervals) + acceptance 1
   (synthetic exact-tick tests: CPU/RSP overlap, one PI DMA, SD read blocked by PI, 3-slot ring, ISR preemption) + acceptance 2
   (self-replay of the 3 SOL10 stage sessions' `p5_sd8_hold_steady` traces with their own durations, token wall within 0.1%).
   Report: commits, test output, per-session self-replay error, and every trace field or policy rule you found ambiguous.
2. Held-out A (spec acceptance 3): calibrate on `p5_steady` + `p5_sd8_hold_steady` only; commit the frozen prediction JSON for
   `p5_sd8_sched_steady` (stage-check policy, sha256 in a SHA256SUMS) BEFORE opening that case's CSV/JSON; then score vs
   MEASURED-PHYS -7.976 ms/token (target |err| <= 0.8) and name the displaced operations.
3. Held-out B (spec acceptance 4).
4. Held-out C (A2 router placement: P1G / P2G / P3 / P3p captures under `heldout_x5_v6_a2moe/captures/`); I send its exact rules
   and scored numbers after my console batch finishes. Do not open those captures before that turn.

## Working rules
- Labels on every number: MEASURED-PHYS (capture path) / SIM (module + commit) / ANALYTIC / HYPOTHESIS. No guessed hardware
  behavior: stop and report an ambiguity instead.
- Do not poll inside a turn for more than ~10 minutes. A diagnosed stop is a good result.

## Never touch
The canonical checkout `/Volumes/NVM/AI_Coding_Projects/Tensor64` (read-only; a console batch runs from it and stops on any change);
git push; other branches and worktrees (`agent/codesign-a2p3` is mine); the N64 console and `sc64_*` scripts; WRX80;
`docs/research_notes/glm_ds_prompts_20261021/` (do not open). If something here blocks you, stop and report.
