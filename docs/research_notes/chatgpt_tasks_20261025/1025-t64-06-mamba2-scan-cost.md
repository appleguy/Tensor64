class: writeup
decision: Whether the Mamba2 hybrid arm moves from gated to scheduled: the analytic RSP cost of the scan stage and the first probe ROMs to build; t64-codesign owns the arm, the owner decides the gate.
power: High

# Mamba2 decode on the N64 RSP: analytic cost model, state footprint and the cheapest probes

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md, docs/research_notes/2026-10-24_fast_pi_headroom_v1.md, docs/research_notes/2026-10-24_rsp_residual_account_and_probe_design_v1.md, docs/research_notes/2026-10-24_rsp_dma_stopwatch_physical_v1.md, codesign/event_sim/README.md. Find the production GEMV kernel with `rg --files -g 'rsp_gemv_pipeline_cached_wait.S'`. Measured constants to use (PHYS): fast PI 19.46 MB/s, RSP GEMV mix about 130 MMAC/s, 1060.8 clk per tile at stage scope; RSP has 4 KiB IMEM, 4 KiB DMEM and 8 lanes of 16 bits.

Do, in order:
1. Write the per-token decode recurrence of one Mamba2 (SSD) layer for candidate configurations at d=512 (state size, heads, d_state, conv width) and count multiply-adds, elementwise ops and bytes of state read and written in RDRAM per token.
2. Map each operation onto RSP vector instructions and the DMEM/IMEM limits; say whether the state fits in DMEM or must be tiled; estimate clk per token as ANALYTIC with every assumption listed.
3. Compare with attention decode cost and KV bytes at contexts 128, 256, 512, 1024 for the same d, and give the break-even context.
4. List the three smallest probe ROMs (kernel, input, expected measured quantity, falsifier) that would turn the ANALYTIC numbers into PHYS numbers, ordered by information gain.
Done when: report of at least 4,000 words; no clk number without its derivation.

## Latest evidence (added 2026-10-24 11:3x PM PDT, after this task was drafted; read before the steps above and use it)
- Scan-state precision (HOST numerical, no cost): docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md and experiments/mamba2_scan_precision_v1/. The repo's int16 scan arithmetic (Q15 r, c, B; floor((acc+16384)/32768), saturating; exact dot) tracks a float64 scan within a 0.03% median error on the Mamba2 initialisation prior, but on the trained public Mamba2-130M (24 layers, 24 heads x 64, N 128) the median is 0.19% with 5.2% of head-windows above 1%; INT8 state fails (42% median); a 20-bit state removes the excess (median 0.024%); clipping B and C makes it worse. A wider state means 32-bit words (double the state bytes and vector work, cost UNKNOWN), so price the scan both ways.
- Fixed-point scan-row reference now on main: codesign/mamba2_ref/ (commit 1dba74f1; scan stage only: Q15 state, B, r, c, Q14 C, floor rounding, saturating).
Owner question (verbatim, 2026-10-24 8:3x PM): "Does the new fast PI enable different model arch? Should Mamba2 be on the list?"

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
