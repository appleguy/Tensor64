class: writeup
decision: Whether a looped or weight-shared block arm joins the architecture list, given the 64-512 MB cartridge capacity priority and that dense streaming is PI-bound; t64-codesign drafts the arm, the owner decides.
power: High

# Looped and weight-shared depth for a bandwidth-bound machine: evidence and N64 cost model

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, docs/research_notes/2026-10-24_fast_pi_headroom_v1.md, docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md (to see how an arm is specified), docs/CURRENT_PROGRAM_STATUS.md, docs/USER_REQUIREMENTS.md (the owner wants cartridge capacity of 64-512 MB used).

Do, in order:
1. Evidence (EXTERNAL) on looped or recurrent-depth and weight-shared transformers at or below 300M parameters: quality per parameter and per FLOP, whether distillation works with them.
2. N64 cost (ANALYTIC from repo constants, cited): a resident block run L times avoids PI streaming for L-1 passes but adds compute. Find the break-even where a looped design beats a streamed deep design in ms/token at equal FLOPs, at equal parameters and at equal cartridge bytes.
3. Address the tension with the owner's capacity goal: loops waste cartridge capacity, so evaluate the hybrid of a few resident looped blocks plus a large streamed memory (Engram or MoE experts).
4. Give two concrete arm specs and the cheapest experiment that settles quality at small scale (CPU or at most one GPU-hour later).
Done when: a report of at least 4,000 words with the break-even table.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
