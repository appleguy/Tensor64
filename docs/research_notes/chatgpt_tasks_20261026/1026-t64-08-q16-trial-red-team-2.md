class: deep-review
decision: Whether the 16K-tokenizer, factorised-head student trial packet is ready to freeze, after a second independent red-team that assumes the first round's fixes were applied; t64-training freezes or returns it.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Second red-team round on the 16K student trial pre-registration packet

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the freeze packet and its review exist; the first red-team and the scorer work have been applied or are in progress. This round must read the CURRENT packet, not summaries.

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64): docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md, docs/research_notes/2026-10-24_q16_trial_prereg_draft_v1.md, docs/research_notes/2026-10-24_q16_head16k_prereg_review_v1.md, docs/research_notes/2026-10-24_q16_compact_trunk_manifest_v1.md, experiments/t64_quality/Q16_EXACT_ONCE_SCORER_README.md, experiments/t64_quality/README_q16_trainer.md.

Do, in order:
1. List every number in the packet that gates a decision (thresholds, seeds, steps, token counts) and check that each is derived, not asserted; mark UNVERIFIED where the derivation is missing.
2. Look for the failure classes that red teams usually find: a metric computed on different spans for different arms, a stop rule that can be gamed by checkpoint choice, a multiple-comparison problem across arms, an unblinded tuning split, a pass rule that the control arm can also meet.
3. Say which outcomes of the trial would change the decision and which would not (a decision table); if some outcome changes nothing, say so.
4. Return a ranked defect list with the exact edit proposed for each, no more than ten items.
Done when: the defect list and the decision table are in RESULT; do not edit the packet itself.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- Review the packet as it is when you start, not as the paths above describe it from memory: several of today's ChatGPT threads (code review of the cache and power code, the fair bits-per-byte scorer) may land fixes before this task is dispatched; their dispositions are appended to docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md. Also check the packet against the KD recipe draft docs/research_notes/2026-10-25_kd_loss_schedule_chatgpt_report_v1.md only where the trial involves a teacher (the CE-only trial does not).
- The byte-matched secondary row now has a scorer: experiments/teacher_transfer_v1/shared_byte_bpb.py (audited 01:1x AM PDT, scorer rows in 2026-10-25_chatgpt_queue_c_disposition_v1.md). Attack it as part of the trial: what the reset policy does to the 8K-vs-16K comparison (shorter context than the frozen 256-token primary at any budget under 1,017 bytes), what happens when no common boundary exists inside the budget (it fails closed with oversize=error), and the fact that the real tokenizer/checkpoint adapter and the frozen budget do not exist yet. The frozen primary is unchanged.
- Initialisation arms are now an optional pair in the freeze packet (Errata 2, added 2026-10-25 08:5x AM PDT): matched random vs teacher-projected inputs and rank-128 head under the A9 geometry only, behind a pinned v3 teacher; the 16,383 of 16,384 exact-row count was recomputed (injective, only the pad string absent) and a real 0.8B proxy table keeps 48.0 % of its energy at rank 128 after a 512-wide projection (`experiments/teacher_transfer_v1/init_table_spectrum_RESULT.json`, energy shares, HOST). Attack the pair: does adding it change the seed budget or confound the head screen, and is the sqrt-singular-value split with an effective-matrix scale target (random baseline entry std 0.00453) fair to R0?

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
