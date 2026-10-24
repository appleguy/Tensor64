class: deep-review
decision: Which assumptions in the v3 teacher-selection plan and the Q16 pre-registration packet are unsupported, and which cheap CPU experiments or edits to the pre-registration falsify or protect them; t64-codesign applies the edits to its drafts, t64-training to the freeze.
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Adversarial audit of the distillation plan's assumptions

Owner words (2026-10-24 ~1:3x PM): "question assumptions, go deep". Owner (1:00 PM): "Replace arbitrary throughput and top-k cutoffs with measured quality-versus-total-GPU-hour tradeoffs. Freeze new disjoint evaluation datasets, validate soft-label alignment and quantization, then use controlled paired-seed CE-versus-KD experiments and physical Nintendo 64 measurements to select the winner."

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64, read-only): docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md; 2026-10-24_q16_trial_prereg_freeze_packet_v1.md; 2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md; 2026-10-23_kd_teacher_conditioning_v1.md; 2026-10-23_kd_row_b2_50_q9b_prereg_draft_v1.md (history); 2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md; experiments/teacher_transfer_v1/ (P1 policy, alm_loss.py, marginalization_fixture.py, kd_cache_v1.py).

Do, in order:
1. List at least 15 assumptions, explicit and hidden. Candidates to test, add your own: a ~90M student can absorb teacher information in 41.6M-50M training tokens; KD beats CE at this scale; top-32 plus tail suffices; bits-per-byte equalises tokenizers; P1 first-token projection is harmless; Q4/NF4 teacher logits approximate bf16; teacher base likelihood predicts transfer; equal steps versus equal GPU-hours; the 8K versus 16K student confounds the comparison; three paired seeds are enough; data disjointness holds; hard-label or sampled-continuation distillation is dominated; context-length mismatch between teacher and student; temperature and alpha choices; on-policy versus off-policy targets; teacher domain mismatch with N64 use (short conversational turns).
2. For each: where it appears (file and line), evidence for and against (primary sources, 2025-2026 preferred), risk (impact x uncertainty), the cheapest falsifier (CPU-only where possible), and the exact edit to the pre-registration or manifest that protects it.
3. Write at least three small failing-test or script drafts that falsify or guard the highest-risk assumptions using the repo's code (for example tie handling in the projection, EOS and BOS handling across teachers, tail-mass accounting under quantisation). Drafts go in the task directory; do not edit the repository.
4. Rank the five assumptions whose failure would waste the most GPU-hours and say which experiment order retires them earliest.

Definition of done: assumptions_audit_v1.md (table + ranking + proposed pre-registration edits as a patch-style list) and the test drafts. Separate what is measured in this repo from what is cited from papers.
Never touch: repositories (read-only), downloads, GPU, other hosts, private data.
