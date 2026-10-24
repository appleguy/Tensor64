class: repo-work
decision: Which soft-label cache format (top-k, tail handling, log-probability quantisation) preserves the distillation signal, and the default k to pre-register; t64-codesign reviews the diff and integrates, t64-training adopts the format in the v3 cache.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Soft-label cache audit: top-k, tail and quantisation distortion (repo-work, locked worktree)

Owner words (2026-10-24 ~1:00 PM): "Replace arbitrary throughput and top-k cutoffs with measured quality-versus-total-GPU-hour tradeoffs ... validate soft-label alignment and quantization". v3 report section 6: "a top-32 list of teacher token IDs is not automatically a valid top-32 list of student token IDs"; section 9 step 5: cache fields include projectable_mass and residual_tail_mass; section 12: quantisation quality gate.

Read first: docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md sections 6, 9, 12; experiments/teacher_transfer_v1/{kd_cache_v1.py,t64_cache_hf.py,alm_loss.py,teacher_p1_map.py} and tests; docs/research_notes/2026-10-23_kd_teacher_conditioning_v1.md. Real teacher distribution samples, if any chunk is readable on this host: look under /Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/cache_writer_20261023/ and /Volumes/NVM/AI_Agent_Runtime/tmp/mac-lead/ (read-only; if none exists say so and use synthetic families, clearly labelled).

Do, in order:
1. Write experiments/teacher_transfer_v1/soft_label_cache_audit.py (CPU, numpy): for a set of teacher distributions (real samples if found, plus synthetic families calibrated to their entropy and top-k mass curves), compute distortion of cached targets versus exact: KL, cross-entropy gap and total variation, for k in {16, 32, 64, 128}, tail modes (drop, uniform residual, single residual bucket, renormalised), log-probability quantisation (fp16, bf16, int8 linear, int8 in log space, uint8 per-row scaled), and projection to the student vocabulary through a P1-style map (mass lost to excluded ids).
2. Gradient fidelity: cosine similarity between the student-logit gradient under exact targets and under cached targets, per setting.
3. Storage per position in bytes for each setting and the resulting size for 41.6M and 650M positions; recommend a default format and k as a hypothesis with intervals, and name what real data would be needed to confirm it.
4. A verifier mode that checks a cache record's normalisation and reconstruction error and exits non-zero beyond a stated tolerance; unit tests for all of the above, plus a test that mismatched-id KL is refused.

Definition of done: commits in the worktree only; tests pass with existing tests unchanged (`python3 -m pytest experiments/teacher_transfer_v1/tests --basetemp=<scratch dir>`); RESULT.md with the distortion tables, the recommendation, and every UNKNOWN. Label synthetic results SYNTHETIC, real-sample results HOST-MEASURED with the sample provenance.
Never touch: the canonical checkout, any push, console/SC64, GPU or WRX hosts, weight downloads, writes under /Volumes/NVM/Tensor64-Private, running processes, other agents, frozen packets and maps.
