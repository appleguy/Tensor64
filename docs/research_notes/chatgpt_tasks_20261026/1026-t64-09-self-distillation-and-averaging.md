class: writeup
decision: Which cheap end-of-training quality steps (learning-rate decay shape, EMA, checkpoint averaging, self-distillation from the student's own best checkpoint) the next student runs include by default; t64-training adds them to the trainer lanes.
power: High

# Cheap final-stage gains for small students: decay shape, EMA, checkpoint averaging, self-distillation

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the student trainer, its resume memory and its lanes exist; gains from the final 10 to 20 percent of training are often larger than architecture tweaks at this size, yet we have not recorded a decision on any of them.

Read first: docs/research_notes/2026-10-22_training_resume_memory_v1.md, docs/research_notes/2026-10-23_task_l18d_normuon_1b_v1.md, docs/research_notes/2026-10-23_task_trainopt_diff_review_v1.md, experiments/teacher_transfer_v1/alm_self_distill.py, experiments/t64_quality/README_q16_trainer.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on warmup-stable-decay schedules, EMA and weight averaging for small LMs, model soups, and self-distillation or born-again training, with the effect sizes reported.
2. Mark which are already in our trainer (read the code, UNVERIFIED if not checked).
3. Rank the unadopted ones by expected gain per extra compute and risk to the paired-seed comparisons (an EMA that exists in one arm only is a confound: say how to apply it to all arms).
4. Recommend a default recipe and one ablation to confirm it.
Done when: report of at least 2,500 words and the ranked table.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
