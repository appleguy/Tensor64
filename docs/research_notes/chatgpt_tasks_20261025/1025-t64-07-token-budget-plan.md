class: writeup
decision: How large a teacher-covered slice of the 50B-token target corpus to request GPU time for when the KD pause lifts, and how many epochs the student sees; t64-training sizes the request from it.
power: High

# Data-constrained token budget plan for a 90M to 200M distilled student

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md, docs/research_notes/2026-10-22_kd_first_plan_v2.md, docs/research_notes/2026-10-23_teacher_route_cost_v1.md, docs/research_notes/2026-10-18_data_lead_cursor.md (for what the corpus holds), docs/USER_REQUIREMENTS.md.

Do, in order:
1. Evidence (EXTERNAL) on data-constrained scaling: repetition and epochs, token needs of 90M and 200M models under CE and under KD, quality saturation.
2. A planning table (ANALYTIC; every input sourced) for the number of student tokens, number of cached teacher positions and bytes, and GPU-hours for the three candidate teachers; show the sensitivity to the cache fraction (10 percent, 30 percent, 100 percent of the student tokens).
3. Recommend slice sizes and epoch counts with intervals, and name the one measurement that would most change them.
Done when: a report of at least 3,500 words and a table with no unsourced input.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
