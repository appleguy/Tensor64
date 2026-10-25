class: repo-work
decision: Which on-disk codec the teacher soft-label cache uses (top-k, dtype, tail mass, index width) to fit the planned token budget in the disk caps; t64-codesign reviews the diff and t64-training adopts the codec in the cache writer.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Soft-label cache codec: bytes per token versus distillation fidelity

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the teacher cache stores a sparse distribution per token position over a 16K-class student vocabulary mapped from a 150K-class teacher vocabulary. The existing writer and audit are in experiments/teacher_transfer_v1; disk caps are about 1 TB per host. A smaller codec means more tokens fit.

Read first: experiments/teacher_transfer_v1/{kd_cache_v1.py,soft_label_mass.py,soft_label_cache_audit.py,soft_label_cache_audit_RESULT.md,teacher_cache_packet.py}, docs/research_notes/2026-10-23_teacher_cache_writer_v1.md.

Do, in order:
1. State the current record layout and its bytes per position (read the code).
2. Implement a codec module (new file next to kd_cache_v1.py) with the knobs: top-k, probability dtype (fp16, 8-bit log-scale, 4-bit), index width, tail-mass handling (one residual bucket or none), temperature stored or applied at write. Lossless round trip for the integer parts, a bounded error for the quantised parts, both tested.
3. A fidelity harness on SYNTHETIC logits from a heavy-tailed generator and on any public fixture already in the repo (no Private reads): KL and top-1 agreement versus bytes per position for at least eight settings.
4. A table of cache size at 1B, 5B and 20B tokens per setting and a recommendation with its cost.
Done when: at least 20 tests pass in your worktree (quote counts) and RESULT holds the table.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The recipe now asks for top-64 plus one tail value per aligned position at temperature 1 (docs/research_notes/2026-10-25_kd_loss_schedule_chatgpt_report_v1.md sections 3-4, 11): a cache built at T = 1 cannot be re-tempered exactly from sparse entries, so T must be fixed before the build. Record the original teacher token ids (never decoded strings), the projection-map hash, the projectable mass M separately from the conditional tail, and fail closed on NaN, duplicate ids or inconsistent sums. Top-32, top-64 and top-128 are all candidates until a bounded mass diagnostic exists on the final teacher: price all three bytes per position and say which the codec must support.
- Eligibility is byte-boundary exact; 81.6% to 87.9% of student positions qualify on the audit corpus (2026-10-23_kd_teacher_conditioning_v1.md), so size the cache per eligible position, not per token.
- The cache writer today clamps the projectable mass at 1e-12 and keeps only the SUM of mass-in-projection (experiments/teacher_transfer_v1/kd_cache_v1.py lines 112-124, audited): a row with almost no projectable mass would become a confident label, and lower percentiles of the mass cannot be reported. Design the codec to store the projectable mass per eligible position (it is the Z_P1 that the target-construction audit asks to report with lower percentiles and per domain), a stated floor below which the row is marked unusable, and per-reason drop counts. Price the extra bytes per position.
- Landed 10-25 (what-to-distill-on thread, rows T5-1..T5-8 in 2026-10-25_chatgpt_queue_c_disposition_v1.md): the repo writer's plain top-32 record costs 131 B per allocated position (uint16 student id + fp16 log prob per entry, fp16 tail, uint8 valid; 4k + 3, so 67 B at k = 16 and 259 B at k = 64; kd_cache_v1.py lines 136 and 187-190) = 1.31 GB per 10M, 5.45 GB per 41.6M, 85.15 GB per 650M positions (ANALYTIC; experiments/teacher_transfer_v1/distill_data_cost_model.py, 28 tests). An earlier version of this line said 192 B (uint32 teacher ids), which the writer does not use; correct it only if your codec stores teacher ids. The repo's KD design caches every labelled position, so size the codec at 41.6M-50M positions, not 10M. Only 79.43% of positions on the old 8K plan carry a valid target (about 90.8% at the Qwen-mix 16K shared boundaries): store the mask and quote bytes per VALID position as well as per queried position.
- Landed 10-25 (independent review thread, rows T10-1..T10-6 in 2026-10-25_chatgpt_queue_c_disposition_v1.md; code cherry-picked b7e16e4a, 12e47225): `soft_label_cache_audit.py` now rejects zero student probabilities, an impossible tail (rank-32 probability 0 with positive tail), zero retained top-k mass after quantisation, and non-integral or k > vocabulary storage dimensions; `storage_bytes` models a fixed record and is NOT the real writer format (131 B per position at k = 32), so price the codec from the writer and measured bytes. 119 tests pass for the audit, the paired analysis and the review file.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
