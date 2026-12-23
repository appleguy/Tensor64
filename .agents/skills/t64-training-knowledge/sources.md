# CDB plans and surveys · October 2026

The dated entries below are in `docs/research_notes/` unless noted. For the later N1 cycle, see [the training guide](SKILL.md).

## Plans and reviews
- `2026-10-21_moe_engram_long_and_distillation_plan_v1.md`: t64-training's MoE + Engram long-run and distillation plan.
- `2026-10-21_moe_engram_long_training_principal_notes_v1.md`: N64 shape constraints for MoE, ranked techniques (upcycling,
  dropless, aux-loss-free balancing, pre-gated routing, granularity), review of plan v1 (base confound).
- `2026-10-22_kd_first_plan_v2.md` + `2026-10-22_kd_first_plan_v2_principal_review_v1.md`: untouched-teacher cached KD.
- `2026-10-19_teacher_transfer_workstream_plan_v1.md`: teacher-onto-8K-tokenizer transfer (Stage 0-3), proof thresholds.
- `2026-10-21_cdb3_long_run_spec_v1.md`: the 10B-token CDB3 run (schedule, data mix, extra checkpoints).
- `2026-10-19_capacity_maximization_plan_v1.md`: the owner's capacity questions and the co-design tracker.
- `ULTRA_DECISION_LEDGER.md`: every pre-registration and verdict, dated (search the arm id or "PRE-REGISTRATION").
- `ASSUMPTIONS_REGISTER.md`, `2026-10-19_codesign_assumption_audit_v1.md`: premises and which ones went stale.

## Literature surveys (open-book, primary sources cited inside)
- `2026-10-19_distillation_upstream_survey_v1.md`: KD methods, cross-tokenizer KD (ALM, ULD, ...).
- `2026-10-19_engram_learning_and_tokenizer_transfer_survey_v1.md`: n-gram/hashed-memory learning, count init, sparse
  optimizers, SCONE-style tables, tokenizer transfer (ZeTT, FOCUS).
- `2026-10-20_training_efficiency_survey_v1.md`: optimizer, schedule and batch techniques ranked for our scale.
- `2026-10-19_eval_instrument_upstream_survey_v1.md` + `2026-10-19_eval_instrument_v1_receipt_v1.md`: why fixed-set NLL,
  not MC600.
- `2026-10-20_qwen_subset_tokenizer_v1.md`: mapping a Qwen teacher onto our 8K vocabulary.
- Older background: `2026-10-10_moe_64mb_cartridge_optimization.md`, `2026-10-10_engram_retrieval_slm.md`,
  `2026-10-10_looped_transformer_training_dynamics.md`, `2026-10-10_slm_pretraining_bitwidth_scaling_laws.md`.

The October Mac Pro paths were `/Volumes/NVM/t64-ml-research` and `/Volumes/NVM/n64-research`. On Studio use the workspace locations below.

## Finding the current sources

The [ML research guide](../t64-ml-research/SKILL.md) points to the local paper and code archive. On Studio its home is `research/t64-ml-research/` in the Tensor64 workspace. Read the archive in place. Keep commits local and leave it without a remote.

For console evidence, use [the hardware archive](../n64-reference-research/SKILL.md), [physical measurements](../physical-evidence/SKILL.md) and [co-design records](../codesign-provenance/SKILL.md). The Studio hardware collection is in `research/n64-research/`.

Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11
