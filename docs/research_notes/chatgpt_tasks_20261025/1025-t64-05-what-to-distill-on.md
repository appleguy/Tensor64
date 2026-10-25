class: writeup
decision: Whether the next KD pre-registration adds a teacher-generated-text arm (sequence-level distillation) next to the logit cache, and how big a teacher-covered data slice to request GPU time for once the owner lifts the pause.
power: High

# What to distill on: logit cache versus teacher-generated text versus both, with a cost model

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-23_teacher_route_cost_v1.md, docs/research_notes/2026-10-23_teacher_cache_writer_v1.md, docs/research_notes/2026-10-22_distillation_tokenizer_action_v1.md, docs/research_notes/2026-10-22_kd_first_plan_v2.md, docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md.

Do, in order:
1. Cost model (ANALYTIC, every input labeled with its source file) for a soft-label logit cache (positions times bytes per position) versus teacher-generated text (tokens generated times measured teacher throughput) for the three candidate teachers in the v3 report, in GPU-hours per student token.
2. Evidence (EXTERNAL) on sequence-level or synthetic-data distillation versus logit distillation for students up to about 200M parameters, including collapse and diversity risks.
3. Data-mix design: what share of the student token budget is teacher-covered and from which sources; read the data lead's corpus notes (docs/research_notes/2026-10-18_data_lead_cursor.md) for what exists.
4. Recommend whether to add a teacher-generated-text arm, with the pre-registerable measure and the sample size the repo's paired-seed power tool supports.
Done when: a report of at least 4,000 words and a cost table with no unlabeled input.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
