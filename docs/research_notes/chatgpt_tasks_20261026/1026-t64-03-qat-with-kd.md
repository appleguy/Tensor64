class: writeup
decision: How INT4 quantisation-aware training combines with KD for the cartridge-resident student (when fake-quant switches on, what is learned, which scale form), so the first KD trial does not need a second training run for quantisation; t64-codesign drafts the arm.
power: High

# Quantisation-aware training together with distillation for INT4 cartridge weights

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the shipped model streams INT4 packed weights from the cartridge; earlier audits tested QAT weight error and a QAT head in isolation. Whether QAT should start from step 0, from a late fraction, or after KD is not decided.

Read first: experiments/t64_quality/{audit_G11_qat_weight_error_v1.py,audit_qat_head_causal_v1.py}, docs/research_notes/2026-10-22_kd_first_plan_v2.md, docs/research_notes/2026-10-24_arm_prereg_draft_instruction_mix_v1.md, docs/T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on QAT versus post-training quantisation at 4 bits for sub-200M models, QAT plus KD, learned versus fixed scales, group size effects, and straight-through estimator variants.
2. Read the two audit scripts and state exactly what they did and did not show (UNVERIFIED if not checked).
3. Propose the QAT schedule for the first KD trial (start step as a fraction of training, scale learning, group size, whether the teacher sees quantised inputs) and the cheapest CPU toy that would catch a bad choice before any GPU time.
4. List what the physical RSP INT4 path forces (group size, scale format), citing the repo.
Done when: report of at least 3,000 words and a one-page arm specification.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The base KD recipe is now drafted (audited, not frozen; KD stays paused): docs/research_notes/2026-10-25_kd_loss_schedule_chatgpt_report_v1.md with the audit in docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md (task 01 rows). Default: offline teacher-forced forward KL on canonical teacher tokenisation, projected top-64 plus one tail bucket, temperature 1, per-position loss (1 - lambda*M) CE + lambda*M KD with M the exact byte-boundary eligibility, lambda ramp 0 to 0.50 over the first 10%, hold, ramp to 0 over the last 10%. Toy: experiments/teacher_transfer_v1/kd_toy_losses.py (SYNTHETIC). The report adds two requirements that bear on QAT: compute the KD loss on the exact inference-compatible student logits (float-only KD can look good while the quantised model regresses), and compute the tail bucket with a stable log-sum-exp over all student ids outside the top-k, never one minus a rounded sum.
- Bit width and capacity audit (2026-10-25, rows T15-1..T15-8 of the queue C disposition; scripts in `experiments/bit_width_v1/`): the INT4 kernel executes 384 decode and 736 vector instructions per 2,048-MAC tile (89% of the 827-clock hot body; decode 52% of vector issues), and a streamed 2,048-MAC INT4 tile (1,032 B; CORRECTED 10-25 09:2x, my first note used a 258 B quarter-tile) needs 3,314 PI clocks at fast PI against the 1,060.82-clock stage, so packed INT3 (776 B, 24.8% fewer bytes per tile) shortens the streamed tile by 24.8% (still 20% with +256 decode clocks) while the G5L2 token path is CPU + RSP with PI hidden, so the token-level effect is unproven; a QAT arm that changes bit width must be justified by bytes and quality, with the paired INT3 versus INT4 draft in `2026-10-25_bit_width_capacity_report_chatgpt_v1.md` still unfrozen.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
