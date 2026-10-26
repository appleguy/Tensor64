# Tensor64 v3 teacher candidate manifest freeze

Frozen at 2026-10-25 21:45 PDT after the Qwen panel report and Nemotron retry status were recorded. This freezes the v3 candidate inventory and metadata only. Qwen and Nemotron remain eligible; Gemma remains eligible but unscored pending verified GGUF lineage to HF base revision `24548b62`. No shortlist or winner is frozen.

The frozen JSON is [`2026-10-25_teacher_v3_candidate_manifest_frozen_v1.json`](2026-10-25_teacher_v3_candidate_manifest_frozen_v1.json). Its SHA-256 is recorded in `ULTRA_DECISION_LEDGER.md`. The source draft was `2026-10-24_teacher_v3_candidate_manifest_draft_v1.json`, SHA-256 `1a618c2a2342aef8f590e8f2795589fbb8d305cdd372867a9f267ad480805e55`.

Scoring status recorded at the 2026-10-25 21:45 PDT freeze: Qwen had valid Stage A/B scores; the then-current Nemotron attempt had stopped before scoring, so `p_mix` was unavailable. The owner later authorized one more same-route Nemotron retry, which completed and is reported with the paired comparison in [`2026-10-26_teacher_comparison_pmix_qwen_nemotron_v1.md`](2026-10-26_teacher_comparison_pmix_qwen_nemotron_v1.md). The manifest JSON remains unchanged. All affected scores/composite remain `UNCLEAN` for the missing item-level disjointness receipt and 178 locked-evaluation hits. General, SimpleWiki, and Facts remain unmapped; no crosswalk is claimed.
