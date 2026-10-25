class: writeup
decision: Which post-distillation instruction-tuning arms run first and what 'high quality' means in measured evals for a 90M model; t64-codesign amends the instruction-mix arm draft, t64-training schedules it.
power: High

# Instruction tuning a student of 100M parameters or less: data, template, loss masking and evals

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-24_arm_prereg_draft_instruction_mix_v1.md (including its amendments), docs/research_notes/2026-10-23_kd_replacement_prereg_draft_v1.md, docs/USER_REQUIREMENTS.md (the 1-2 tokens per second high-quality target), and the instruct pipeline notes under experiments/t64_quality.

Do, in order:
1. Evidence (EXTERNAL) for instruction tuning of language models up to about 200M parameters: data mixes, token counts, packing, loss masking, forgetting, and whether preference optimisation is viable at this size.
2. Design a minimal chat template that keeps the prompt token count low on the N64 (every prompt token costs a full forward pass at prefill; quote the repo's per-token cost note if one exists, otherwise mark UNKNOWN).
3. Propose at most three ordered instruct arms with sample sizes from the repo's paired-seed power tool.
4. Define the eval: six concrete eval sets with licence, CPU cost to run and what each can and cannot tell us about a 90M model.
Done when: report of at least 4,000 words; arm list and eval list complete.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
