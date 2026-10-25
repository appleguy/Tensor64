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

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
