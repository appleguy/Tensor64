# Tensor64 v3 teacher candidate manifest freeze

Frozen at 2026-10-25 21:45 PDT after the Qwen panel report and Nemotron retry status were recorded. This freezes the v3 candidate inventory and metadata only. Qwen and Nemotron remain eligible; Gemma remains eligible but unscored pending verified GGUF lineage to HF base revision `24548b62`. No shortlist or winner is frozen.

The frozen JSON is [`2026-10-25_teacher_v3_candidate_manifest_frozen_v1.json`](2026-10-25_teacher_v3_candidate_manifest_frozen_v1.json). Its SHA-256 is recorded in `ULTRA_DECISION_LEDGER.md`. The source draft was `2026-10-24_teacher_v3_candidate_manifest_draft_v1.json`, SHA-256 `1a618c2a2342aef8f590e8f2795589fbb8d305cdd372867a9f267ad480805e55`.

Scoring status: Qwen has valid Stage A/B per-document scores, reported in `2026-10-25_teacher_score_qwen_owner_retry_v1.md`; the single authorized Nemotron Q4_K_M retry stopped before scoring at 455 MiB free, below the 500 MiB guard. Therefore no pairwise `p_mix` or composite is available. All affected Qwen results remain `UNCLEAN` for the missing item-level disjointness receipt and 178 locked-evaluation hits. General, SimpleWiki, and Facts remain unmapped; no crosswalk is claimed.
