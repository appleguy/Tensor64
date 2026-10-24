class: repo-work
decision: Whether Tick can price RSP microcode schedules including SU/VU dual issue, so the INT4 GEMV and softmax-style RSP kernels can be optimized in simulation before console time; t64-codesign (Tensor64 co-design Lead) reviews the diff and integrates it.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64

# RSP dual-issue model for Tick: implement, test, and use it to rank RSP kernel schedules (repo-work, locked worktree)

Owner question 2026-10-24: "Do we support optimizing RSP dual issue with Tick? Have ChatGPT Web work on it if not." Current answer (verified by t64-codesign): no. Tick prices RSP work as task occupancy from measured or declared cycle counts; the generic resource DAG note says it does not simulate RSP dual issue. Dual-issue rules exist only as plan text and as an Ares profiler.

Read first (Mac Pro, repo root above, via Desktop Commander):
- docs/research_notes/2026-10-22_pipe_microarch_scheduling_plan_v1.md (RSP model section: in-order, SU+VU pairing, register ready times, VCC/VCO/accumulator dependencies)
- codesign/ares_rsp_profiler/ (analyze_rsp_profile.py and its inputs: measured per-slot single/dual/stall classes from Ares; EMULATOR evidence, not physical)
- codesign/event_sim/ (engine, resource_dag.py, cpsat_schedule.py): how a task gets its duration today
- docs/research_notes/2026-10-24_tick_generic_resource_dag_for_neural_life.md (limits)
- benchmarks/n64 RSP microcode for the INT4 GEMV (find rsp_scaled_i4*.S) and /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-030614-4879/ (an earlier ChatGPT review with static_cycle_ledger.json, cycle_ledger.py, rsp_scaled_i4.wrap_candidate.S)
- /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-050012-1551/ (earlier Pipe v0 thread for the CPU side; reuse its structure, do not redo CPU)
- Primary sources in /Volumes/NVM/n64-research (read its AGENTS.md, then skills n64-rsp-and-sp-dma): pairing rules, 8-byte branch-target alignment, branch delay slot never dual-issues, VU result latency, load/move stalls. Quote file:line for each rule; mark any rule you cannot source as UNVERIFIED.

Do, in order:
1. Write codesign/event_sim/rsp_pipe.py (new file): an instruction-level in-order RSP issue model that takes a straight-line or looped instruction listing (text from objdump or .S) and returns cycles split into single-issue, dual-issue and stall cycles by cause. Rules table with source locator per rule and an evidence class per rule (SOURCE, EMULATOR, PHYSICAL).
2. Validate against the only independent data: (a) Ares profiler counts for the same kernel if the profile exists, (b) the MEASURED-PHYS RSP kernel timings already in the repo (find them: GEMV tile cycles in the e2e captures; cite file and value). Report the residual per kernel. Do not tune constants to hit one kernel; held-out check on a second kernel.
3. Wire it into Tick as an opt-in task duration source (default off, existing frozen predictions byte-identical: run the existing Tick tests and freeze checks before and after). Add tests (pytest, from repo root).
4. Use it: rank the baseline INT4 GEMV schedule against the candidate in the earlier ChatGPT review and at least two further reorderings you propose (software pipelining, VU/SU interleave to raise dual-issue slots). Output a table: variant, cycles per tile, dual-issue %, stall breakdown, evidence class SIM-PIPE-UNVALIDATED.
5. Say which single console measurement (a small RSP-only ROM, SC64 lock) would validate the model, with the ROM outline.

Definition of done: commits in the worktree only, tests pass, existing Tick tests unchanged, a RESULT.md in codesign/event_sim/ listing every rule with source, every residual, and what remains UNKNOWN. SIM and physical labels stay separate; Tick freezes immutable (no refit, no changes to cpsat_schedule, Sum frozen).
Never touch: the canonical checkout, any push, the console and the SC64 lock, running processes, other agents, /Volumes/NVM/Tensor64-Private writes, event_sim_freezes.
