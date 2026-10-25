class: writeup
decision: Whether the 90M student's KD recipe adds intermediate-layer (hidden-state or attention-relation) losses on top of logit KD, and with which projector, or stays logit-only; t64-codesign folds the answer into the next KD pre-registration draft.
power: High

# Hidden-state and relation distillation for a 90M student with a much wider teacher: does it beat logit-only KD?

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the planned teachers (Qwen-family MoE, Nemotron, Gemma) are 20 to 400 times wider than the 90M student; the cached targets are top-k logits only (no hidden states), so any intermediate loss needs a second, much more expensive cache or an online teacher pass.

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64): docs/research_notes/2026-10-22_kd_first_plan_v2.md, docs/research_notes/2026-10-23_kd_teacher_conditioning_v1.md, docs/research_notes/2026-10-23_teacher_cache_writer_v1.md, experiments/teacher_transfer_v1/{alm_loss.py,kd_cache_v1.py,transfer_init.py}.

Do, in order:
1. Evidence table (EXTERNAL, URL and date each, 2024-2026 preferred) on hidden-state matching, attention-map or relation distillation, projector design for width mismatch, and results at or below 150M student size.
2. Price it (ANALYTIC): extra cache bytes per token for the cheapest useful intermediate target versus the logit cache we already plan, and extra student-side compute per step.
3. Decide: logit-only, or add ONE intermediate loss. Name the arm, the layer-mapping rule, the projector, the loss weight schedule, and the measurement that separates it from logit-only given the effect sizes in experiments/teacher_transfer_v1/paired_kd_power.py.
Done when: a report of at least 3,000 words with citations and a one-paragraph recommendation that a pre-registration could copy.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
