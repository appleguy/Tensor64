class: tensor64-sol
decision: Which two prospective N64-native architectures get probe ROMs and simulator pricing first; t64-codesign owns the brief, the hardware lane builds the probes.
power: High

# Three prospective architecture family cards with frozen analytic predictions and a probe ladder

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Brief (SOL10/11 style). The architectures have no checkpoints; the point is to decide which ones deserve probe ROMs. Candidates: (i) a dense streamed INT4 trunk with Engram memory on the SD card; (ii) a mixture of experts with a lookahead router; (iii) a hybrid of state-space layers, sparse attention and Engram.

Read first: docs/CURRENT_PROGRAM_STATUS.md, docs/USER_REQUIREMENTS.md, docs/research_notes/2026-10-24_fast_pi_headroom_v1.md, docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, docs/research_notes/2026-10-14_moe_lookahead_routing_v1.md, docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md, docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md.

Do, in order:
1. For each candidate a card: parameter budget by component, cartridge layout, per-token PI bytes, RSP multiply-accumulates, DMA operation counts, state bytes, and the bound classification (PI-bound, RSP-bound or CPU-bound) using the repo's measured constants (cite each: fast PI 19.46 MB/s PHYS, RSP GEMV mix about 130 MMAC/s PHYS).
2. An ANALYTIC ms/token with interval per card and an empty `sim_tick` field to be filled by the simulator later. Freeze the numbers in a JSON in your task output directory (2026-10-25_architecture_family_cards_frozen_v1.json; t64-codesign commits it unchanged on receipt, so its hash is the freeze), with the assumptions that would invalidate them.
3. A probe ladder per card: smallest ROM, measured quantity, falsifier, order by information gain.
4. Recommend which two cards proceed and why.
Done when: three cards, the frozen JSON and the ladder exist in the task output directory.

## Latest evidence (added 2026-10-24 11:3x PM PDT, after this task was drafted; read before the steps above and use it)
- Scan-state precision (HOST numerical, no cost): docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md and experiments/mamba2_scan_precision_v1/. The repo's int16 scan arithmetic (Q15 r, c, B; floor((acc+16384)/32768), saturating; exact dot) tracks a float64 scan within a 0.03% median error on the Mamba2 initialisation prior, but on the trained public Mamba2-130M (24 layers, 24 heads x 64, N 128) the median is 0.19% with 5.2% of head-windows above 1%; INT8 state fails (42% median); a 20-bit state removes the excess (median 0.024%); clipping B and C makes it worse. A wider state means 32-bit words (double the state bytes and vector work, cost UNKNOWN), so price the scan both ways.
- Fixed-point scan-row reference now on main: codesign/mamba2_ref/ (commit 1dba74f1; scan stage only: Q15 state, B, r, c, Q14 C, floor rounding, saturating).
- Per-pack weight check on streamed weights is now measured on the console: the RSP lane-sum signature adds +64.06 clk/tile (docs/research_notes/2026-10-24_rsp_lane_sum_kernel_physical_v1.md) and +36.69 ms/token end to end (paired ABBA, 5 sessions, registered +33.4; docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md, commit 1fcdeced). Any ms/token you quote for a streamed design at fast PI must say whether it includes this check.
- DMA accounting (PHYS): docs/research_notes/2026-10-24_rsp_dma_stopwatch_physical_v1.md, 2026-10-24_rsp_dma_hide_arms_physical_v1.md, 2026-10-24_rsp_residual_account_and_probe_design_v1.md: blocking 128 B activation DMA costs about 68.5-68.7 clk/tile, async activation saves 22.5, and about 59 clk/tile of the stage time is still unexplained. Do not treat the PI/RSP split as settled beyond these.
- Mamba2 mixer facts re-read 2026-10-25 02:0x AM PDT (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T6-1..T6-3): at d 512, inner 512, head dim 64, N 64 the INT16 state is 64 KiB per layer (128 KiB at 32-bit) and 128 KiB of state is read and written per token per layer; attention INT8 K/V is 256 B per context token per layer, so state equals KV storage at context 256 (INT16) or 512 (32-bit) and KV traffic at 512 or 1,024; mixer parameters 859,800 against attention 655,360 (1.31x). No scan time has been measured physically: a card must say UNKNOWN for it, not an estimate.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
