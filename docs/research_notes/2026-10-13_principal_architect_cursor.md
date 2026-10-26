# t64-training cursor
Updated: 2026-10-26 01:29 PDT (restart 13)

## Goal
Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`. Complete the shared Qwen/Nemotron scoring report and v3 inventory ledgering; keep training and other GPU work gated until the owner reopens it.

## Now
- The sole authorized shared Nemotron retry finished exit 0, finite, 0 retries, no guard stop, OOM, fatal WHEA or driver reset. No duplicate run is needed or authorized.
- Combined report `docs/research_notes/2026-10-26_teacher_comparison_pmix_qwen_nemotron_v1.md` records Stage A clean 499, Stage B full 2,499, unflagged 2,420, five-domain raw-byte rows, per-document evidence, hashes and health.
- Owner selector is 100% p_mix with 0% AA. The paired 10,000-replicate bootstrap (seed 20261025) gives Qwen win probability 100% in all three panels; result remains descriptive and both teachers remain eligible, with no shortlist freeze.
- Scores and composite are UNCLEAN: missing item-level disjointness receipt across the data splits and 178 locked-eval hits in General training index. General, SimpleWiki and Facts are unmapped; no crosswalk. Sparse cluster support makes some domain intervals degenerate.
- After reporting, reverified frozen v3 candidate inventory JSON SHA `a9dc74f6551c0bef1caefb61f5defcf75083587dcf207772cb9a29a139d06031`; appended post-score status in `docs/research_notes/ULTRA_DECISION_LEDGER.md`. Candidate inventory freeze does not freeze a shortlist.
- Qwen and Nemotron shared runs are terminal; no t64-training process or GPU job is active. Preserve all WRX receipts under `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/`.
- Current report changes are in this lane's leased worktree; canonical main remains dirty from unrelated work. Review and integrate only this lane's paths.
- Gemma remains held pending lineage to HF base `24548b62`. Baseline for student relevance is a fresh CE-only student. Pause drill, trainer-vs-llm.c comparison and single-flag screen remain gated until owner reopens training.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Verify Gemma GGUF lineage to HF base 24548b62 before scoring | wrx-lead | waiting | Resume only when conversion lineage is verified or owner directs otherwise; obtain WRX admission |
| T5 | Run the pre-registered single-flag training screen | t64-training, wrx-lead | waiting | Owner reopens training; require fresh WRX admission |
| T6 | Run the controlled local trainer-vs-llm.c comparison | wrx-lead, t64-training | waiting | After pause drill and owner reopening; no cloud spend |
| T8 | Check report-link push delivery | fleet-operator | watch | Push was requested; delivery is unconfirmed; do not resend |
| T11 | Complete elastic-depth pause/resume drill | t64-training, wrx-lead | waiting | Owner reopens training; resolve exact pinned trainer path/hash first |

## Triggers
- When the owner reopens training -> run the elastic-depth pause/resume drill, comparison and pre-registered screen serially with fresh WRX admission.
- When Gemma GGUF lineage to HF base 24548b62 is verified -> retain both candidates eligible and seek WRX admission before any scoring.
- If a report correction is requested -> preserve the existing score receipts; no GPU rerun without a new owner decision.

## Standing rules
- AO-011: WRX controls GPU admission; corrected Event 17 is informational against machine baseline; fatal/uncorrected WHEA or driver reset stops.
- AO-020: No cloud or paid spend for this work.
- AO-054: Python is permitted in the training lane; explain it in a README when adding a script.
- Owner 10-25: teacher work is scoring-only; no training, duplicate run, Gemma route before lineage, hardware-setting or restart changes.
- Owner 10-26: retain p_mix at 100%, AA at 0%; preserve UNCLEAN disclosures and do not freeze a shortlist.

## Pointers
- Goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`
- Combined report: `docs/research_notes/2026-10-26_teacher_comparison_pmix_qwen_nemotron_v1.md`
- Decision ledger: `docs/research_notes/ULTRA_DECISION_LEDGER.md`
- Frozen v3 inventory: `docs/research_notes/2026-10-25_teacher_v3_candidate_manifest_frozen_v1.json`
- Qwen report: `docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md`
- Paired bootstrap outputs: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/paired_pmix_analysis_v1/result_retry2_20261026/`
- Score receipts: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/`
- Training log: `docs/research_notes/t64-training/LOG.md`
- Pause/resume plan: `docs/research_notes/2026-10-25_trial_pause_resume_plan_v1.md`
