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

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The base KD recipe is now drafted (audited, not frozen; KD stays paused): docs/research_notes/2026-10-25_kd_loss_schedule_chatgpt_report_v1.md with the audit in docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md (task 01 rows). Default: offline teacher-forced forward KL on canonical teacher tokenisation, projected top-64 plus one tail bucket, temperature 1, per-position loss (1 - lambda*M) CE + lambda*M KD with M the exact byte-boundary eligibility, lambda ramp 0 to 0.50 over the first 10%, hold, ramp to 0 over the last 10%. Toy: experiments/teacher_transfer_v1/kd_toy_losses.py (SYNTHETIC). For this task note that the CE control and every KD arm must share the same learning-rate schedule; the report found (Peng et al., ACL 2025, Table 5, re-read) that coupling the KD-weight schedule with a warmup-stable-decay learning rate was the best tested combination at 1.9B, so a decay-shape or averaging choice made here changes what the KD comparison means. Say which end-of-training steps are neutral across arms.
- Landed 10-25 (what-to-distill-on thread, row T5-7 in 2026-10-25_chatgpt_queue_c_disposition_v1.md): an exploratory teacher-generated-continuation arm is proposed there (5M accepted student tokens of a 50M pilot, one generation removed from the teacher, real text kept as the anchor). Gerstgrasser et al., arXiv 2404.01413 (checked 10-25): accumulating real plus synthetic data avoids collapse, replacing real data does not. If your self-distillation trains on student-generated text, say how it differs from that arm and keep the same anchor rule (real text is never replaced wholesale).
- Token-budget thread landed (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T7-1..T7-9; report docs/research_notes/2026-10-25_token_budget_full_report_chatgpt_v1.md): no abstract supports replaying cached teacher targets 2-4 times; the repeated-CE finding (up to 4 epochs behave like unique data, Muennighoff et al., JMLR 2025) is a cross-entropy result. The cheapest design on the table is fresh-20 / replay-2 / replay-4 / CE control at 50M student exposures with nested position sets. Say how your self-distillation or averaging proposal differs from teacher-cache replay, what extra data it needs, and what it costs in GPU hours.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
