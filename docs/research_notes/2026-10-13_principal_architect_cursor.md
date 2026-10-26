# t64-training cursor
Updated: 2026-10-25 21:48 PDT (restart 7)

## Goal
Active goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
Complete shared teacher scoring/reporting; then finish the separately gated Outcome D sequence. WRX owns admission and GPU scheduling.

## Now
- The one authorized Nemotron Lightning Q4_K_M GPU0 retry is complete and failed its 500 MiB memory guard: all 54 layers loaded, but only 455 MiB remained, so it stopped before scoring. No rows or score receipt exist; no fatal/uncorrected WHEA or driver reset, Event17=0 vs baseline 24/15m. Scratch b11846 only; installed runtime untouched; stock/unmodified GPU policy. WRX's valid regenerated patch SHA is `A71CD96821413ADC566F336732C5CDE010F6A32AEE84016EEF054EAFA4A0C890`; evidence report SHA `575f03d071685fdeb1ae2d857871653b510c532601c1b3399e065d888b30834f`. Single retry exhausted; no further run without new owner direction.
- Qwen baseline report: `docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md`; Stage A 499 / 2,588,362 bytes / 0.839243058963 BPB; Stage B full 2,499 / 8,661,677 / 0.818059832311; unflagged 2,420 / 8,290,724 / 0.818206050628. Domain rows and artifact hashes are recorded there.
- Owner selector: p_mix 100%, p_AA 0%; p_mix is pairwise 10,000-replicate document and source-cluster bootstrap win probability on five-domain raw-byte DW-BPB. Report AA v4.3.2 as PUBLIC MEASUREMENT at zero weight. p_mix/composite are unavailable because Nemotron has no score rows. Keep Qwen and Nemotron eligible; shortlist remains open. Gemma stays unscored pending verified GGUF lineage to HF base `24548b62` or owner direction.
- All affected scores and the composite are UNCLEAN: the item-level training-evaluation disjointness receipt is missing; disclose 178 locked-evaluation hits. General, SimpleWiki and Facts remain unmapped; claim no crosswalk.
- After reporting the available score status, froze the v3 candidate inventory only (no shortlist selection); its SHA is in the decision ledger. Qwen/Nemotron eligibility remains open.
- GPU0 L6/L7 profile is complete: 100 steps, exit 0, 13,107,200 tokens, 79,269 logged tok/s, nonfinite 0, peak 8.65 GB. Step20 capture was during 1,000-step warmup: 5.911 s wall, 2.501 s CUDA kernels, 42.31% active; 2.36x is only an impossible all-gaps-removed bound, not a roofline. Receipt SHA `f8da08edc1cf3ebd431f7fc8149bf81434ca914ed79856c06e5a16d9a0a3fed9`; trace SHA `41e5170830f34534414f9c666ca35f9ae4795b50a118f57938605341561f6e2b`.
- G2/SimpleWiki/Facts shard inventory is complete: SHA `7c4be057793489fec3a1a536290030107621358c41d6b82c71ddd060029deb35`; 21 outputs match manifests. Its path is recorded in the Qwen report and ledger.
- Prior L6/L7 screen failed promotion: throughput 1.10x, drift `D=-0.0223667` exceeds `0.0198732`. The separate `--moe-fast compact` screen is preregistered with float `elapsed_s` and fixed loss, finite, memory and WHEA gates.
- Outcome D is gated: after owner reopens training and comparison, run the three-run 200-step compact 8K pause and resume drill (plan §5.1), then WRX trainer-vs-llm.c comparison, then the single-flag screen, with fresh admission and no overlap. No local llm.c build is pinned. No training or non-scoring GPU work under the current scoring-only scope.
- Goal replacement to p_mix 100%, p_AA 0% is scheduled for the t64-training pane; verify with `zd goal status t64-training` when that pane is idle. Canonical main has unrelated dirty files; current leased worktree is `agent/t64-training-active-goal-reconcile-20261025`.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Verify Gemma GGUF lineage to base 24548b62; score only if authorized | wrx-lead | waiting | Conversion receipt or owner direction |
| T2 | Compute p_mix and report paired per-document panels/domain rows | t64-training | waiting | Owner direction after the single Nemotron retry failed; any new GPU work requires WRX admission |
| T5 | Run preregistered single-flag training screen | t64-training, wrx-lead | waiting | After drill and comparison plus separate owner reopening |
| T6 | Run controlled local trainer-vs-llm.c comparison | wrx-lead, t64-training | waiting | After drill and separate owner reopening; no cloud |
| T7 | Verify replacement active goal | t64-training | waiting | When pane is idle, query zd goal status |
| T8 | Verify report-link push delivery | fleet-operator | watch | Already requested; do not resend |
| T11 | Complete elastic-depth pause/resume drill | t64-training, wrx-lead | waiting | Owner reopens training; verify pinned trainer path/hash and Python runtime |

## Triggers
- On owner direction for next teacher-scoring path -> obtain fresh WRX admission; preserve the same panel/data receipts and avoid duplicate scoring.
- If valid Nemotron per-document rows become available -> reproduce all three panels, retain domain rows, compute selected 10,000-replicate p_mix, and report UNCLEAN disclosures.
- Score-status report and candidate-inventory freeze are complete; shortlisted winner remains undecided and p_mix is unavailable.
- When owner reopens training and comparison -> run the queued drill, trainer comparison and screen in order after WRX admission.

## Standing rules
- AO-011: WRX owns GPU admission; corrected Event 17 is informational against machine baseline; fatal/uncorrected WHEA or driver reset stops.
- AO-020: No cloud or paid spend for this work.
- AO-054: Python is allowed in this training lane; explain its use in a README when adding a script.
- Owner 10-25: score only; no training, BIOS, clocks, voltage, power, reboot, duplicate run or Gemma route under current authorization.

## Pointers
- Goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`
- Ledger: `docs/research_notes/ULTRA_DECISION_LEDGER.md`
- Qwen report: `docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md`
- Scoring evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring`
- Development log: `docs/research_notes/t64-training/LOG.md`
- Training pause plan: `2026-10-25_trial_pause_resume_plan_v1.md`
