# t64-training cursor
Updated: 2026-10-26 02:00 PDT (restart 14)

## Goal
No active t64-training Codex or zd goal. The shared teacher-scoring objective is complete; `zd goal status t64-training` returned complete at 02:00 PDT. Do not replace it while every remaining item is gated. Owner's latest scope is teacher scoring/performance work only through WRX admission; no training, cloud spend, or hardware changes.

## Now
- Shared Qwen/Nemotron report is complete in docs/research_notes/2026-10-26_teacher_comparison_pmix_qwen_nemotron_v1.md (commit de1e4449; SHA-256 446cb145f036762201b432ce19434eea0f6042db7526a55301fcb01591acb2f7). Stage A clean 499, Stage B full 2,499, unflagged 2,420; domain rows and per-document artifacts are included.
- Owner-selected result is p_mix only (100%, AA 0%). Paired 10,000-replicate source-cluster bootstrap, seed 20261025, gives Qwen empirical win probability 1.000 on each panel. Both teachers remain eligible; no shortlist freeze.
- Scores/composite remain UNCLEAN: item-level split-disjointness receipt is missing and the General training index has 178 locked-eval hits. General, SimpleWiki and Facts are unmapped; no crosswalk. Some domain bootstrap support is sparse.
- The sole shared Nemotron retry completed exit 0, finite, retries 0, no guard stop, OOM, fatal WHEA or driver reset. Reconciled WRX and local evidence is under /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/leafpatch_retry2_20261025/; receipt GPU-label mismatch is disclosed in FINAL_REPORT.md. No duplicate run is needed or authorized.
- The v3 candidate inventory (not a shortlist) remains frozen at SHA-256 a9dc74f6551c0bef1caefb61f5defcf75083587dcf207772cb9a29a139d06031; the post-score confirmation is in docs/research_notes/ULTRA_DECISION_LEDGER.md.
- WRX last reported no active scoring/training process after finalization at 01:22 PDT. Recheck host queue and admission before any new GPU work.
- Canonical local main is ff288d69, nine commits ahead of origin/main. Preserve unrelated canonical changes: tools/cache_sentinel/README.md; PI probe build/output files under benchmarks/n64/pi_dom1_soak_probe and benchmarks/n64/pi_timing_sweep_probe; untracked experiments/teacher_transfer_v1/student_teacher_vocab_map.py. The report commit is already in local main.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Gemma score requires GGUF lineage to HF base 24548b62, unless owner directs otherwise | wrx-lead | waiting | Verify conversion lineage, then seek fresh WRX admission |
| T5 | Run the pre-registered single-flag training screen | t64-training, wrx-lead | blocked | Owner reopens training; run only after fresh WRX admission |
| T6 | Controlled local trainer-vs-llm.c comparison | wrx-lead, t64-training | blocked | Owner reopens training; after pause drill and fresh WRX admission; no cloud |
| T8 | Check delivery of report-link push | fleet-operator | watch | Delivery unconfirmed; fleet-operator said push was requested twice; do not resend |
| T11 | Elastic-depth pause/resume drill | t64-training, wrx-lead | blocked | Owner reopens training; first resolve exact trainer path and source hash, then obtain WRX admission |
| T12 | Nemotron Super VL teacher/performance tests, base only (owner ask O13-O16; tuned arm goes to Mac) | t64-codesign, wrx-lead, t64-training | waiting | Verify Base-BF16 download, tokenizer and component hashes; coordinate route with wrx-lead and obtain fresh admission; use one shared test set, no cross-route speed comparison |

## Triggers
- When t64-codesign supplies the verified Nemotron Super VL Base-BF16 inventory and wrx-lead selects a supported route and admits the host, perform the owner-requested base-only performance/scoring tests with one shared run set.
- When the owner reopens training, run the elastic-depth pause/resume drill, trainer-vs-llm.c comparison and pre-registered screen serially, each with fresh WRX admission.
- When Gemma GGUF lineage to HF base 24548b62 is verified or the owner directs otherwise, retain both existing candidates and seek fresh WRX admission before any Gemma score.
- If a report correction is requested, preserve the score receipts; no GPU rerun without a new owner decision.

## Standing rules
- WRX controls GPU admission. Corrected PCIe Event 17 is informational against the machine baseline; fatal/uncorrected WHEA or driver reset stops.
- No cloud or paid spend; no training while the pause applies. Do not repeat A/C or any completed score run.
- For teacher scoring, use owner-approved p_mix only; preserve UNCLEAN and unmapped-strata disclosures. Keep both eligible; no early freeze.
- Gemma stays held pending lineage. Super VL WRX work is base-only; coordinate its large-model runtime route with WRX and codesign before any launch.

## Pointers
- Goal file (completed objective): /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
- Combined report: docs/research_notes/2026-10-26_teacher_comparison_pmix_qwen_nemotron_v1.md
- Decision ledger: docs/research_notes/ULTRA_DECISION_LEDGER.md
- Frozen v3 inventory: docs/research_notes/2026-10-25_teacher_v3_candidate_manifest_frozen_v1.json
- Score evidence: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/
- Training log: docs/research_notes/t64-training/LOG.md
- Pause/resume plan: docs/research_notes/2026-10-25_trial_pause_resume_plan_v1.md
- Super VL owner asks and candidate findings: docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md and docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md
