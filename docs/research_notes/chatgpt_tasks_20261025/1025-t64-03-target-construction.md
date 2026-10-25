class: writeup
decision: Which teacher-to-student target construction the 16K Qwen-derived student trial uses (first-piece projection, vocabulary-pruned teacher, chunk alignment or byte marginalisation); t64-codesign applies it to the draft, t64-training freezes it.
power: High

# Pruned teacher versus first-piece projection versus byte alignment for a teacher-derived 16K student

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-23_tokenizer_design_packet_v1.md, docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md, experiments/teacher_transfer_v1/{teacher_p1_map.py,pruned_qwen_tokenizer.py,measure_pruned_qwen.py,alm_loss.py,marginalization_fixture.py,RESULT.md}.

Do, in order:
1. Define each construction exactly: first-piece projection with renormalisation, vocabulary-pruned teacher (restrict the teacher to the student vocabulary subset and renormalise), ALM-style chunk alignment, byte-level marginalisation. For each, state which probability event the target represents.
2. For each: eligible-position fraction (use the measured repo numbers, cite them), bias direction, compute overhead, trainer implementation risk.
3. A CPU toy using the existing fixtures that measures distortion of each target against the exact marginal; label it TOY.
4. Recommend one construction and the cheapest experiment (CPU now, or at most one GPU-hour later) that separates the finalists.
Done when: a report of at least 3,500 words, the toy script as a draft in your task output directory, and the recommendation stated with its failure condition.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
