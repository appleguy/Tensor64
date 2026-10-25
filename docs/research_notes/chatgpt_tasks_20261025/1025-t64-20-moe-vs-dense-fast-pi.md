class: writeup
decision: Whether the MoE arm continues now that fast PI changed the streaming economics, and the quality gain that would justify it; t64-codesign amends the MoE arm, the owner decides.
power: High

# MoE versus dense under fast PI: what the console already tells us and the threshold for keeping MoE

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md, docs/research_notes/2026-10-24_a2_fastpi_heldout_n3_result_v1.md, docs/research_notes/2026-10-14_moe_lookahead_routing_v1.md, docs/research_notes/2026-10-13_moe32_QAT_INT4_physical_next_gates.md, docs/research_notes/2026-10-22_a2_3b_fixedset_verdict_v1.md, docs/research_notes/2026-10-23_cdb3_10b_fixedset_review_v1.md.

Do, in order:
1. A table of what is PHYS, what is SIM-TICK and what is only predicted for the MoE arm on the console; quote the numbers with their files. Include the known fast-ROM bias of about 3 ms per token.
2. Evidence (EXTERNAL) on small MoE versus dense quality at equal active parameters and at equal total bytes, and on distilling into MoE students.
3. Decision matrix at fast PI (19.46 MB/s): expert streaming cost per token, the router accuracy or lookahead hit rate that is required, and the quality gain (in held-out loss or named eval points) that would justify keeping an MoE arm; state the threshold as a number with its derivation.
4. List what the existing physical runs cannot answer and the cheapest experiment for each.
Done when: report of at least 3,500 words with the decision matrix.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
