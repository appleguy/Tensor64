class: tensor64-sol
decision: Which student geometries (width, depth, FFN ratio, vocabulary size, dense or MoE) are pre-registered first, from a quality predictor fitted only to runs we measured; t64-codesign owns the brief, t64-training schedules the arms.
power: High

# Student quality predictor with held-out validation and frozen predictions for candidate geometries

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Brief (SOL10/11 style). Read-only data: docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv and every measured training result you can find in docs/research_notes (search for verdict, fixedset and result notes, for example 2026-10-22_a2_3b_fixedset_verdict_v1.md and 2026-10-23_cdb3_10b_fixedset_review_v1.md). Private result files may be read only if a repo note names the path.

Do, in order:
1. A table of the measured runs you will use (config, tokens seen, vocabulary, result, source path). Never invent or round a result; if a number is missing say so.
2. Fit a small predictor of held-out loss against parameters, tokens and vocabulary size with explicit uncertainty. Hold out at least three runs and report the held-out error BEFORE predicting anything new.
3. Freeze predictions with intervals for at least six candidate geometries in a JSON in your task output directory (name it 2026-10-25_student_quality_predictor_frozen_v1.json); t64-codesign commits it unchanged on receipt, so its content hash is the freeze. The candidates must differ in more than one axis only where the data allows it; say where the predictor is extrapolating.
4. List the missing measurements that would most change the predictions.
Done when: script, JSON, held-out table and note exist in the task output directory.

## Latest evidence (added 2026-10-25 02:5x AM PDT, after this task was drafted; read before the steps above and use it)
- Token-budget thread landed (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T7-1..T7-9; report docs/research_notes/2026-10-25_token_budget_full_report_chatgpt_v1.md): the student exposure intervals in that report (90M student 4B-10B exposures = 44.44-111.11 tokens per parameter; 200M student 8B-20B = 40-100) are planning HYPOTHESES that no cited paper prescribes. Use them only as the grid a predictor must be validated on, never as measured saturation points, and say where your fit extrapolates beyond the measured Tensor64 runs.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
