class: writeup
decision: How a teacher should be used to train the student's MoE router/experts and Engram tables (and what to cache beyond top-k logits), as ranked pre-registrable experiments; t64-codesign turns the top ones into draft rows, t64-training runs them after the owner's distillation pause ends.
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Using the teacher for the Engram and MoE parts of the student

Owner words (10-23): "I want to know what factors were considered in steering the teacher selection; the tokenizer is critically important as well as our plan for how to use the teacher to actually focus training on the Engram and MoE aspects too (may not require those features exist in teacher, but that's an open question)". And 10-24 ~1:3x PM: "question assumptions, go deep".

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64, read-only): docs/research_notes/2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md (current hypotheses); 2026-10-19_capacity_maximization_plan_v1.md (Engram on SD, MoE shapes, Q tracker); 2026-10-24_teacher_selection_v3_fresh_eval_report.md section 9; 2026-10-23_kd_teacher_conditioning_v1.md. The three priority teachers are all MoE or hybrid (Qwen3.5-35B-A3B, Nemotron-3.5-Lightning-30B-A3B, Gemma-4-26B-A4B).

Do, in order:
1. Does Engram (a hashed n-gram table read per token from the cartridge) need a teacher at all? Compare initialising and training tables from plain corpus statistics, from CE gradients, and from teacher-conditioned statistics; what does the literature on n-gram memory layers, hashed embeddings and Engram-style lookups say at small scale?
2. MoE student: router distillation from MoE teachers (expert-choice agreement, load-balancing targets, expert specialisation by domain), sparse upcycling from a dense student, and whether teacher routing statistics transfer across architectures with different expert counts. What would it cost to cache (top-k logits only, plus router statistics, hidden-state summaries, n-gram conditional counts)?
3. A ranked list of at most 8 experiments by information per GPU-hour, each with: hypothesis, arms, cache fields needed, paired seeds, success threshold in bits per byte, falsifier, GPU-hour estimate labelled ESTIMATE, and the N64 consequence (RDRAM, cartridge bytes, ms/token) using repo numbers.
4. Which of these require the teacher to have MoE/Engram-like features and which do not; explicitly mark the owner's open question answered, unanswered or partly answered.

Definition of done: moe_engram_teacher_use_v1.md with sources, the ranked experiment table and a "what to cache" table. Separate cited results from repo measurements.
Never touch: repositories (read-only), downloads, GPU, other hosts, private data.
