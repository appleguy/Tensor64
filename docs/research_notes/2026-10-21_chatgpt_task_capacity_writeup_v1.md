# Tensor64 capacity answer: the largest capable N64-native model at 1.0-1.5 tok/s, with evidence
class: writeup
decision: The architecture pick and what to train next (long run, MoE, Engram, attention arms); t64-codesign checks every number against its source, then uses the writeup for the owner report and the ledger decision.

## The owner's question (2026-10-19, verbatim)
"Is there anything we can do to make the model larger and more capable before we invest in much more highly detailed training?"
with: "Are we fully utilizing the compute of both CPU and RSP", "pegging the data transfer busses (both RDRAM and PI Bus)", "using the
full space of SC64 SDRAM and ideally SD Card space up to 512MB", "Does our simulator allow us to iterate on more model design
concepts accurately?" Target 1.0-1.5 tok/s (667-1000 ms/token) on a physical N64 + 8 MiB Expansion Pak + SummerCart64.

## Sources (read through Desktop Commander; repo /Volumes/NVM/AI Coding Projects/Tensor64, read-only)
Start with `docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md` (tracker Q1-Q12) and `ULTRA_DECISION_LEDGER.md`
(entries 2026-10-19 onward). Then: `2026-10-19_capacity_candidates_pareto_v3.md`, `2026-10-21_whole_machine_resource_sweep_v1.md`,
`2026-10-21_x5v6_physical_results_v1.md`, `2026-10-21_sol11_engram_real_physical_results_v1.md`,
`2026-10-21_sd_pi_overlap_physical_results_v1.md`, `2026-10-20_rdram_physical_answers_v1.md`,
`2026-10-21_rdram_ras_physical_results_v1.md`, `2026-10-21_cdb3_rdram_map_v1.md`, `experiments/t64_quality/codesign_row_backlog_v1.json`
(rows, s1_pick_rule, design_moe_attention_v1), `docs/USER_REQUIREMENTS.md`, `docs/CURRENT_PROGRAM_STATUS.md`. Follow links from these
only as needed.

## Write (about 5,000 words, Markdown, in your task directory)
1. One-page answer: the recommended architecture and size, its ms/token and where the remaining headroom is, in plain language for a
   reader strong in hardware/performance and moderate in ML.
2. A Pareto table: candidates (dense C4, CDB1-3, MoE 8/14/26-top-2, attention arms, Engram variants) with stored params, active params,
   ms/token at the console, tok/s, SDRAM and SD bytes, RDRAM high-water, quality result (G2-val NLL delta vs control) where it exists.
   Every number carries its label MEASURED-PHYS / MEASURED-HOST-GPU / SIM / ANALYTIC and a path:line source. Mark missing cells "not
   measured", never fill them in.
3. Resource utilization per candidate: CPU, RSP, PI, RDRAM, SDRAM, SD, against what the sources measured, and which resource binds.
4. What the simulator can and cannot predict today (residuals vs held-out console runs, uncovered effects such as graphics contention).
5. The open decisions in order, each with the evidence that would settle it and what it costs (GPU-hours, console minutes).
6. Disagreements or errors you find in the sources: quote both sides with paths.

## Rules
No time or speed estimate of your own: only numbers from the sources, labeled. Read-only on every repository; write only in your task
directory. Never touch the console, SC64, USB, serial ports, SD card or WRX80.
