# Plans, pre-registrations and surveys (all under `docs/research_notes/` unless noted)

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

## Private library (Mac Pro only, read in place, never copy or upload)
`/Volumes/NVM/t64-ml-research` (skill `.agents/skills/t64-ml-research`): papers, model cards and source notes with URL,
version and SHA-256 in `SOURCES.json`; start at `README.md`, `INDEX.md`, `RESEARCH_MAP.md`.

## Hardware side
`.agents/skills/codesign-provenance`, `physical-evidence`, `n64-reference-research`; corpus `/Volumes/NVM/n64-research`.
