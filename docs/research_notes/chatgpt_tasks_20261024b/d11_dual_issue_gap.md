class: repo-work
decision: Whether the RSP-only stopwatch ROM is worth console time and exactly which variants to run; t64-codesign reviews the diff and runs the ROM under the SC64 lock later. Not distillation: the owner chose this thread in a selector on 2026-10-24.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High
over-cap: owner 2026-10-24 ~1:3x PM: selector answer "Cross-tokenizer fixtures (Recommended), Dual-issue gap + stopwatch ROM" and "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Explain the RSP GEMV 827-cycle versus 1060.8-clock gap and write the RSP-only stopwatch ROM (repo-work, locked worktree)

Owner words (2026-10-24): "Do we support optimizing RSP dual issue with Tick? Have ChatGPT Web work on it if not." Result already integrated (bc05e542): Tick did not support it; Pipe v0 (codesign/event_sim/rsp_pipe.py) is opt-in and SIM-PIPE-UNVALIDATED. This continuation closes the open items in codesign/event_sim/RESULT.md.

Open items: the INT4 GEMV 2,048-MAC tile is 827 SIM-PIPE inner-body cycles but 1060.815 wall-equivalent RSP clocks from the measured 120.662 MMAC/s body rate (-233.815 clocks, -22.04%); the physical RSP-only stopwatch ROM is proposed, not built; two reorderings were not assembled or byte-checked.

Read first: codesign/event_sim/{RESULT.md,rsp_pipe.py,rsp_pipe_rank.py,rsp_pipe_ares_compare.py}; docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md; 2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md; the RSP microcode for the INT4 GEMV (rsp_scaled_i4*.S under benchmarks/n64) and the earlier review in /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-030614-4879/; /Volumes/NVM/n64-research (its AGENTS.md, then the n64-rsp-and-sp-dma and n64-physical-measurement skills). Console conventions: docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md and an existing probe such as benchmarks/n64/pi_dom1_soak_probe/ for ROM structure.

Do, in order:
1. List every candidate source of the 233.8-clock gap (DMA wait and command overhead per tile, outer-loop scale loads and accumulation stores, DMEM bank effects, RDRAM contention, clock-domain accounting of 62.5 MHz versus the measured body rate, the Pipe branch and alignment rules), each with a source locator and the evidence for or against, ranked. Quote file:line; mark UNVERIFIED anything you cannot source.
2. Assemble and byte-check the two reorderings that were only modelled (host build with the repo's N64 toolchain at $HOME/.local/share/n64-toolchain; arithmetic equivalence test against the C oracle in the repo's host tests). Report which are safe.
3. Write the RSP-only ABBA stopwatch ROM source under benchmarks/n64/ (new directory, benchmarks/n64/rsp_stopwatch_probe/): loop the exact GEMV inner body versus the alternate schedule, 8-byte-aligned and linked correctly, timed with a counter that the CPU reads, crash recovery installed (benchmarks/n64/crash_recovery.c as the first line of main), output over the existing USB debug path. Build it and run it in Ares only (emulator, not physical); document the exact command to run it on the console under the SC64 session manager, and which result would confirm each ranked cause.
4. Update the Pipe residual statement: what the physical run could and could not validate.

Definition of done: commits in the worktree only; existing tests unchanged and passing; RESULT addendum in codesign/event_sim/ or a new RESULT in the probe directory; ROM builds; Ares run log attached. Never present Ares as physical timing.
Never touch: the canonical checkout, any push, the physical console and the SC64 lock (do not run anything on hardware), GPU or WRX hosts, writes under /Volumes/NVM/Tensor64-Private, running processes, other agents, codesign/event_sim/frozen, Sum.
