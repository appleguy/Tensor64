class: grading
decision: Whether the teacher benchmark v2 specification actually implements the v3 selection methodology before any GPU time is requested for it; t64-codesign fixes the spec, t64-training runs it.
power: High

# Blind grade: teacher benchmark v2 spec and eval design against the v3 methodology

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read only: docs/research_notes/2026-10-24_teacher_benchmark_v2_spec.md, docs/research_notes/2026-10-24_teacher_eval_design_v2_refine.md, and the methodology and criteria sections of docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md.

Do: list every requirement the v3 report states (base-only models, held-out target-domain text, KD-minus-CE gain per end-to-end GPU-hour, tokenizer compatibility, runtime feasibility on one 24 GB GPU, domain coverage, post-trained track kept separate, and any other you find). Grade each MET, PARTIAL or MISSING in the two spec documents with a line-quoted piece of evidence. Name the three highest-risk gaps. Do not propose a redesign and do not rewrite the spec.
Output: a markdown table and a JSON file with the same grades. One to three turns.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
