class: repo-work
decision: Whether candidate student arms (factorised 16K head, Mamba2 hybrid layer, MoE/Engram variants) fit the N64 envelope in simulation before any GPU training, so the N64 gate can prune arms early; t64-codesign reviews the diff and integrates.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Price candidate distillation arms in Tick before training them (repo-work, locked worktree)

Owner words: "implement performance probes / synthetic execution plans for promising candidates before training when that isolates hardware viability efficiently" (project priority 4) and, 10-24 ~1:3x PM, "start building". v3 report section 10: "A teacher improving held-out BPB while causing an unacceptable ... ROM, memory, or N64 latency regression is not a practical winner."

Read first: codesign/event_sim/{README.md,RESULT.md,capacity.py,vocab_whatif.py if present,engine.py,policy.py,resource_dag.py}; docs/research_notes/2026-10-20_vocab_cost_n64_v1.md; the earlier ChatGPT head hand-off at /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-092928-97bb/head16k_tick_and_hardware_handoff.md (proposed versioned Tick events for the separate-input and low-rank 16K head); docs/HANDOFF_FALCON_RSP_SCAN_2026-10-03.md (Mamba2 hybrid on the console); docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md section 2.

Do, in order:
1. A new opt-in module codesign/event_sim/arm_pricing_v1.py that, from a small arm spec (layer shapes, head type and rank, vocabulary size, MoE experts, Engram table size, optional SSM layer with state size and conv width), returns ms/token, RDRAM peak and cartridge bytes, each value labelled MEASURED-PHYS (reused constants with source), SIM-TICK, ANALYTIC or UNKNOWN. Head variants: dense tied, low-rank r=128, separate-input row gather (272-byte rows over PI) at 8K, 12K, 16K, using the event kinds proposed in the hand-off.
2. SSM layer: price the conv and selective-scan operations per token as RSP vector work using the existing INT4 GEMV rate where the operation maps to it, and an explicit UNKNOWN with a stated range where it does not (scan recurrence, state read/write). Do not invent constants: every constant carries a source or an UNKNOWN range.
3. Output a table for the arms already in the Q16 packet plus a Mamba2-hybrid arm and a dense baseline; flag which are inside the 667-1000 ms/token envelope, which fit RDRAM, and which conclusions flip within the UNKNOWN ranges.
4. Default off; existing Tick tests and frozen files byte-identical (run them before and after); new tests for every pricing rule.

Definition of done: commits in the worktree only; existing tests unchanged and passing; RESULT.md with the table, every constant's source, and the UNKNOWN ranges. SIM, ANALYTIC and physical labels never mixed.
Never touch: the canonical checkout, any push, console/SC64, GPU or WRX hosts, writes under /Volumes/NVM/Tensor64-Private, running processes, other agents, codesign/event_sim/frozen, event_sim_freezes, Sum.
