class: writeup
decision: Which KD loss form, CE-to-KD schedule and arm set the next Tensor64 KD pre-registration uses for the 90M student; t64-codesign drafts it, t64-training freezes it once the owner lifts the KD pause.
power: High

# KD loss and schedule for the 90M student: what 2025-26 evidence adds beyond our v2 plan

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64): docs/research_notes/2026-10-22_kd_first_plan_v2.md, docs/research_notes/2026-10-17_gap_A_distillation_schedules_v2.md, docs/research_notes/2026-10-19_distillation_upstream_survey_v1.md, docs/research_notes/2026-10-23_kd_teacher_conditioning_v1.md, experiments/teacher_transfer_v1/alm_loss.py and kd_cache_v1.py.

Do, in order:
1. Evidence table (EXTERNAL, URL and date each) on loss form (forward KL, reverse KL, JSD or skew divergences, top-k truncated KL), CE:KD mixing, temperature, on-policy versus off-policy targets and CE-then-KD curricula, for students up to about 200M parameters. Keep only results at that scale or label them extrapolation.
2. List each assumption in kd_first_plan_v2 and mark it SUPPORTED, CONTRADICTED or UNTESTED by that evidence.
3. Write kd_toy_losses.py as a draft in your task output directory (this class is read-only on the repo; t64-codesign will place it) (CPU, numpy or torch CPU, under 5 minutes): a synthetic teacher and student pair with tail-heavy teacher distributions that shows how top-k forward KL, full forward KL and reverse KL behave. Label all output SYNTHETIC.
4. Recommend ONE default recipe and at most three arms, each with the measurement that separates it, using the effect sizes experiments/teacher_transfer_v1/paired_kd_power.py says we can detect.
Done when: a report of at least 4,000 words with citations, the toy script runs, and the arm list is complete.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
