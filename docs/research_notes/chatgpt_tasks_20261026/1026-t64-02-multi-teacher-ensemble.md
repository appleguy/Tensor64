class: writeup
decision: Whether the Tensor64 student should be distilled from one teacher or from a small ensemble (domain-routed or logit-mixed), given a fixed total teacher-GPU-hour budget; t64-codesign feeds the answer into teacher selection v3 Stage B.
power: High

# One teacher or several: ensemble, routed and sequential teachers under a fixed cache budget

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the owner has said any model may be a teacher and asked for quality-versus-total-GPU-hour tradeoffs, not a fixed top-k cutoff. Cached logits are teacher-tokenizer specific; a second teacher with a different tokenizer needs its own projection map and cache.

Read first: docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md, docs/research_notes/2026-10-24_aggregated_rankings_luna_v1.md, docs/research_notes/2026-10-23_teacher_route_cost_v1.md, docs/research_notes/2026-10-23_teacher_cache_writer_v1.md, experiments/teacher_transfer_v1/{teacher_p1_map.py,tokenizer_compat_v3.py,bakeoff_compare.py}.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on multi-teacher KD: averaged logits, per-domain routing, sequential curricula (large then small), and agreement-filtered targets, with sizes and gains reported.
2. Cost model (ANALYTIC, stated constants): GPU-hours and cache bytes for 1, 2 and 3 teachers over the planned token budget, including the second tokenizer's projection loss.
3. A decision rule: the marginal quality a second teacher must add (in bits per byte, with the paired-seed noise floor from paired_kd_power.py) to beat spending the same GPU-hours on more tokens from the first.
4. Recommend one configuration for the first trial and one stopping rule.
Done when: report of at least 3,000 words, the cost table, and the decision rule as a formula with numbers.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The owner approved GPU teacher SCORING ONLY on 2026-10-25 (docs/research_notes/2026-10-25_task_teacher_scoring_fit_v1.md): wrx-lead measures one-card fit for the five contenders plus LFM2.5-24B-A2B-Base, then scores 2,998 staged documents (Stage A clean 499 + Stage B final 2,499) in bits per byte per document; no distillation, no cache, no cloud. Design your ensemble comparison so it can be read directly from those per-document receipts (same windowing for every model, original-byte denominators), and say which ensemble questions need receipts that do not exist yet.
- The KD baseline is drafted: docs/research_notes/2026-10-25_kd_loss_schedule_chatgpt_report_v1.md (single teacher, top-64 plus tail). State what a second teacher would change in its cache and loss.
- Target construction is now chosen for a single Qwen-derived 16K student (audited 00:4x AM PDT, docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md target-construction rows; report 2026-10-25_target_construction_chatgpt_report_v1.md): first-piece projection of the full teacher softmax on shared byte boundaries only, CE-only elsewhere. A second teacher with a different tokenizer needs its OWN projection map and its own shared-boundary set (shared student ends against Qwen-mix 16K: Qwen 90.77%, Nemotron 89.53%, Gemma 88.11%, LFM2.5 88.55%; 2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md), so two teachers supervise different subsets of positions; say how the loss mixes teachers at positions only one of them covers.
- Landed 10-25 (what-to-distill-on thread, rows T5-1/T5-2/T5-3 in 2026-10-25_chatgpt_queue_c_disposition_v1.md): teacher cost is not interchangeable. Only Qwen3.5-35B has a lead-reported cache rate (1,320/s, original receipt unaudited, unit written tok/s): about 2.10 GPU-h per 10M positions and 8.75 h per 41.6M. Nemotron and Gemma cache rates are UNKNOWN (prompt-processing arithmetic is not a cache rate). Price an ensemble from measured per-teacher rates or mark them UNKNOWN, and multiply queries by 1/(valid-target fraction): 79.43% on the old 8K plan.
- Token-budget thread landed (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T7-1..T7-9; report docs/research_notes/2026-10-25_token_budget_full_report_chatgpt_v1.md): per-teacher cache hours are rate-only until a cache rate is measured. Qwen3.5-35B at 1,320 attempted positions/s (HOST-GPU, unit unaudited) gives 13.68 / 41.04 / 136.78 h for 65M / 195M / 650M attempts; Nemotron and Gemma cost 18,055.56 / 54,166.67 / 180,555.56 hours divided by their measured rate r; to match Qwen per usable target r must be at least 1,320 x a_Qwen / a_teacher (a = aligned fraction, 0.794 on the old 8K plan). An ensemble multiplies cache cost by the number of teachers and needs a joint valid mask: price it per usable target, not per attempted position. Payload is 131 B per position (repo writer), not 192 B.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
