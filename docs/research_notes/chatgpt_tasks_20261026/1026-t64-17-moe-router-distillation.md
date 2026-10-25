class: writeup
decision: Whether the student's MoE router should be trained or initialised from a teacher's routing, and how to make routing predictable enough for expert prefetch from the cartridge; the answer decides if the MoE arm needs a router-specific loss.
power: High

# Routers for a streamed MoE student: distillation, load balance and prefetchability

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the MoE arm streams experts from the cartridge, so a router whose choice is known one layer early lets the PI stream start before compute needs it. Earlier A2 experiments priced router choices and found where the physical gap sits.

Read first: docs/research_notes/2026-10-22_a2_3b_fixedset_verdict_v1.md, docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md, docs/research_notes/2026-10-22_a2_p2_router_host_fix_v1.md, docs/research_notes/2026-10-24_cpsat_v2_sd_router_choices_v1.md, docs/research_notes/2026-10-24_a2_fastpi_heldout_n3_result_v1.md.

Do, in order:
1. State the router design and its measured cost in the physical A2 runs (PHYS, file and section).
2. Evidence table (EXTERNAL, URL and date) on router training with KD, auxiliary-loss-free balancing, expert-choice versus token-choice, routing stability across layers, and look-ahead routing for offloaded experts.
3. Design the loss terms (balance, stability, prefetch-friendliness such as predicting layer L+1's choice from layer L's input) and the diagnostics that show a router is prefetchable.
4. Give the experiment on the cheapest GPU-free surrogate (a toy MoE on SYNTHETIC data with CPU numpy) that shows whether prefetch-friendly routing costs quality; ship the toy script in your task output.
Done when: report of at least 2,500 words, the toy runs, and a recommendation on whether the MoE arm adds a router loss.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The KD baseline keeps the router architecture fixed in the first contrast and measures expert load and reachability only: docs/research_notes/2026-10-25_kd_loss_schedule_chatgpt_report_v1.md section 7 (no validated teacher-to-router alignment exists). Say what evidence would justify a router-specific loss as a later arm, and what the single-teacher top-64 cache would have to carry to support it.
- Architecture cards landed and were audited (t64-codesign 2026-10-25 03:1x AM PDT, rows T8-1..T8-9 of docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md; frozen numbers in codesign/architecture_family_cards_v1/): the lookahead MoE geometry (shared FFN 704 + 1 of 10 experts F640, top-1, prev_token_early) is the A2 build that already ran on the console. Fast PI, n=3: 885.294 ms/token without SD and 913.856 with the SD stand-in (2026-10-24_a2_fastpi_heldout_n3_result_v1.md). The route is exact by construction (2026-10-14_moe_lookahead_routing_v1.md lines 7 and 12) and the router costs +0.108 ms/token under the slow-PI wait (2026-10-22_a2_cdb3moe_physical_results_v1.md), so do not propose a prefetch hit/miss study for this router. Open: real SD Engram plus MoE plus the per-pack check, and the 235,872 B RDRAM headroom, of which the combined build needs at least 184,655 B (rows T8-12; the hypothetical per-expert signature bank adds 14,400 B after the 80 B erratum, which would leave 36,817 B). The M card is anchored to the A2 PHYS numbers; do not add the dense +36.689 ms/token check cost to it as a known MoE cost (rows T8-13).

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
