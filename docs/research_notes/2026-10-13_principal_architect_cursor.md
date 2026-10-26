# t64-training cursor
Updated: 2026-10-25 23:24 PDT (restart 12)

## Goal
Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt` (current scoring-only continuation; `zd goal status t64-training` verified active at 23:20 PDT).
Complete the shared teacher score comparison, then resume Outcome D only after owner reopening. WRX owns GPU admission and scheduling.

## Now
- Owner selector relayed 21:57 PDT authorizes one additional Nemotron Lightning Q4_K_M GPU0 score run with the 500 MiB free-memory guard removed. Keep actual OOM, fatal/uncorrected WHEA, driver-reset and admission-failure stops; no BIOS, clock or power changes.
- WRX read-only poll at 23:21:41 confirms the sole retry2 still live, runner PID 40692 / scorer PID 40844 at batch 1211 of 2882. Same Q4_K_M artifact/tokenizer/IDs/panel, CUDA0, 54/54 layers, isolated b11846 leafpatch, 1,024-token batch / 8 sequences; 431 MiB free. No OOM, nonfinite, retry, hard WHEA, driver reset, or exit; corrected Event17 94/15m is informational. Exact output dir: `T:\z-scratch\t64q1\teacher_score_20261025\runs\nemotron35_base_q4km_gpu0_leafpatch_retry2_20261025`. No final health, score, receipt, or per-document rows. No restart or duplicate; next action is to await this same run's final receipt.
- Previous Nemotron retry loaded 54/54 layers but stopped pre-score at 455 MiB free under the former guard. No score rows/receipt; isolated b11846 patch only, installed runtime untouched; stock settings. Evidence `teacher_scoring/evidence/leafpatch_retry_20261025/RESULT.md`, SHA-256 `575f03d071685fdeb1ae2d857871653b510c532601c1b3399e065d888b30834f`.
- Qwen report `2026-10-25_teacher_score_qwen_owner_retry_v1.md`: Stage A clean 499 / 2,588,362 bytes / 0.839243058963 BPB; Stage B full 2,499 / 8,661,677 / 0.818059832311; unflagged 2,420 / 8,290,724 / 0.818206050628. Read-only manifest joins by doc ID, domain and bytes have zero mismatches. Source-cluster support is sparse in QA and recent-encyclopedic: each has one Stage A cluster; Stage B has 12 QA clusters and one recent-encyclopedic cluster in both full and unflagged panels. Disclose this limitation with p_mix.
- Re-read eval strategy §1/§7: for teacher score uncertainty, resample whole documents within domain and cluster by page/work; use paired Qwen/Nemotron documents and fixed manifest raw-byte shares for the five-domain DW-BPB. Qwen rows expose the exact `doc_id` join to Stage A/B manifests. A DuckDB read-only join at 23:24 verified Stage A clusters: books 103, QA 1, recent encyclopedic 1, science 100, web-edu 99; Stage B unflagged: books 429, QA 12, recent encyclopedic 1, science 493, web-edu 457. Report sparse support (especially singleton recent-encyclopedic); no bootstrap has been run without Nemotron rows.
- Selector: p_mix 100%, p_AA 0%; p_mix is pairwise 10,000-replicate document/source-cluster bootstrap win probability on five-domain raw-byte DW-BPB. AA v4.3.2 is PUBLIC MEASUREMENT at zero weight. Composite awaits Nemotron rows. Mark affected scores/composite UNCLEAN; disclose missing item-level disjointness receipt and 178 locked-eval hits. General, SimpleWiki, Facts unmapped; no crosswalk.
- Keep Qwen and Nemotron eligible; no shortlist freeze. Candidate inventory manifest is frozen at SHA `a9dc74f6551c0bef1caefb61f5defcf75083587dcf207772cb9a29a139d06031`; confirm/re-freeze and ledger SHA after complete score reporting. Gemma held pending GGUF lineage to HF base `24548b62`. Baseline is a fresh CE-only student.
- GPU0 L6/L7 profile and G2 shard inventory are complete. Profile: 100 steps, exit 0, 13,107,200 tokens, 79,269 logged tok/s, nonfinite 0, peak 8.65 GB. Step-20 trace during warmup: 42.31% CUDA-kernel-active; 2.36x is an all-gaps-removed bound, not a measured roofline. Shard inventory SHA `7c4be057793489fec3a1a536290030107621358c41d6b82c71ddd060029deb35`.
- Outcome D remains gated: elastic-depth pause/resume drill, local trainer-vs-llm.c comparison, then preregistered single-flag screen only after owner reopens training. A/C are decided and ledgered; do not redo. No training/cloud/paid spend under scoring-only scope.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Verify Gemma GGUF lineage to base 24548b62; score only if authorized | wrx-lead | waiting | Conversion receipt or owner direction |
| T2 | Compute p_mix and report paired per-document panels/domain rows | t64-training | waiting | Valid Nemotron receipt and exact Qwen pairing |
| T3 | Freeze v3 manifest and ledger SHA after score reporting | t64-training | waiting | Complete score report; confirm the frozen manifest matches |
| T5 | Run preregistered single-flag training screen | t64-training, wrx-lead | waiting | After drill/comparison and owner reopening |
| T6 | Run controlled local trainer-vs-llm.c comparison | wrx-lead, t64-training | waiting | After drill and owner reopening; no cloud |
| T7 | Verify active goal | t64-training | waiting | Active scoring-only continuation confirmed by `zd goal status` at 23:20 PDT; recheck after restore |
| T8 | Verify report-link push delivery | fleet-operator | watch | Already requested; do not resend |
| T11 | Complete elastic-depth pause/resume drill | t64-training, wrx-lead | waiting | Owner reopens training; verify pinned trainer path/hash |
| T12 | Complete the sole authorized Nemotron GPU0 retry without free-memory guard | wrx-lead | waiting | Same PIDs live at 1211 of 2882 at 23:21:41 PDT; await final score, health, and per-document receipts; no further retry authorized |

## Triggers
- When WRX reports retry start or completion -> verify the same model/panel/IDs/route and preserve health, telemetry, and per-document receipts; no duplicate or further retry.
- If valid Nemotron rows arrive -> reproduce Stage A/B/full and unflagged panels/domain rows, compute selected p_mix, and report UNCLEAN disclosures.
- After complete score reporting -> confirm v3 manifest freeze, ledger its SHA, and send the concise owner result line.
- When owner reopens training -> run the drill, comparison and screen serially after fresh WRX admission.
- On coordinated fleet restore -> re-read this cursor and current goal; verify the exact same WRX PIDs/output directory and any final receipts before local analysis. No new jobs while this consolidation pause holds.

## Standing rules
- AO-011: WRX controls GPU admission; corrected Event 17 is informational against baseline; fatal/uncorrected WHEA or driver reset stops.
- AO-020: No cloud or paid spend for this work.
- AO-054: Python is allowed in this training lane; explain it in a README when adding a script.
- Owner 10-25: score-only scope; no training, Gemma route, duplicate run or hardware setting changes. One additional Nemotron retry is specifically authorized.

## Pointers
- Goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`
- Decision ledger: `docs/research_notes/ULTRA_DECISION_LEDGER.md`
- Qwen report: `docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md`
- Retry admission: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/nemotron_retry2_admission_20261025.json`
- Nemotron evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/`
- Development log: `docs/research_notes/t64-training/LOG.md`
- Pause/resume plan: `docs/research_notes/2026-10-25_trial_pause_resume_plan_v1.md`
