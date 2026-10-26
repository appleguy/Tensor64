# t64-training cursor
Updated: 2026-10-25 21:26 PDT (restart 4)

## Goal
Active goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
Complete the owner-authorized single shared Nemotron Lightning teacher-scoring run set. WRX owns admission and scheduling; no duplicate evaluation run.

## Now
- The first Nemotron Lightning base Q4_K_M attempt on GPU0, RTX 4090, exited at 21:14:39 PDT after 16 seconds with 0xC0000409. No score, per-document file, or receipt was produced; preserve it as a failed diagnostic.
- WRX diagnosed a Q5_0 token-embedding scheduler placement error (op NONE): source defaults `dev_input` to CPU, while the scorer override placed the embedding on CUDA0. A one-line candidate diff is preserved but not applied or built; WRX is waiting for owner clearance before runtime changes or retry. If cleared, keep the same model, IDs, panel, GPU and CUDA route, then require fresh admission.
- Last admission at 21:23:58 PDT: queues empty, no trainer/scorer, GPUs idle at 23/168/0 MiB; Colibri health timed out with no active request on GPU2. Event17 only in the 15-minute window; no hard event.
- Failure identity, exact hashes, route, health and telemetry are in the latest ledger entry and evidence folder. README changed during diagnosis: current local SHA is `2b078719...`; earlier local and relayed hashes were superseded by that update.
- Owner selected 100% p_mix and 0% p_AA; report AA v4.3.2 PUBLIC MEASUREMENT alongside with zero weight. p_mix is the pairwise 10,000-replicate document and source-cluster bootstrap win probability on five-domain raw-byte DW-BPB.
- Qwen baseline: Stage A clean 499 / 2,588,362 bytes / 0.839243058963 BPB; Stage B full 2,499 / 8,661,677 / 0.818059832311; Stage B unflagged 2,420 / 8,290,724 / 0.818206050628. Domain rows and artifact hashes are in the Qwen report.
- All affected panels and composite are UNCLEAN: no item-level train-eval disjointness receipt; disclose 178 locked-evaluation hits. General, SimpleWiki and Facts remain unmapped; claim no crosswalk.
- Keep Qwen and Nemotron eligible and do not freeze a shortlist. Gemma remains eligible but unscored pending verified GGUF lineage to HF base 24548b62 or owner direction.
- Training, cloud spend, other GPU work, the pause drill, trainer comparison and single-flag screen remain outside this scoring-only authorization. No BIOS, clocks, voltage, power or reboot changes.
- Goal replacement is scheduled for the correct t64-training pane; verify with zd goal status t64-training after the pane becomes idle.
- Git: documentation checkpoint was cherry-picked to canonical main as `da93f74`; canonical still has unrelated dirty paths, which remain untouched. The clean task lease is being retired after this cursor refresh; create a fresh lease for any follow-on repository edit.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Verify Gemma GGUF lineage to base 24548b62; then score if authorized | wrx-lead | waiting | Conversion receipt or owner direction |
| T2 | Compute pairwise p_mix and report panels and domain rows with UNCLEAN disclosures | t64-training | waiting | Valid Nemotron per-document receipt and exact Qwen with Nemotron pairing |
| T3 | Freeze the v3 manifest and ledger its SHA after score reporting | t64-training | waiting | After required reporting |
| T5 | Run the preregistered single-flag training screen | t64-training and wrx-lead | waiting | Owner reopens training work; use fresh admission and no overlap |
| T6 | Run controlled local trainer-vs-llm.c comparison | wrx-lead and t64-training | waiting | Owner reopens non-scoring GPU work; no cloud |
| T7 | Verify replacement active goal | t64-training | waiting | After pane becomes idle, query zd goal status t64-training |
| T8 | Verify report-link push delivery | fleet-operator | watch | Already requested; delivery unconfirmed; do not resend |
| T11 | Complete elastic-depth pause and resume drill | t64-training and wrx-lead | waiting | Owner reopens training; verify pinned trainer path/hash and Python runtime first |

## Triggers
- When owner clears the candidate runtime change -> WRX may apply/build the isolated one-line scheduler fix; continue the same Nemotron scoring workstream only after fresh admission. Preserve the failed attempt and stop on fatal or uncorrected WHEA or driver reset.
- When valid receipts arrive -> reproduce Stage A, Stage B and unflagged panels, retain domain rows, compute the selected 10,000-replicate p_mix, and report UNCLEAN disclosures.
- After reporting -> freeze the v3 manifest, ledger its SHA, and mail the result line to fleet-operator.
- When the owner reopens training or other GPU work -> resume only the separately queued drill, comparison or screen after fresh WRX admission.

## Standing rules
- Owner selector: 100% recorded-mix five-domain DW-BPB p_mix; AA v4.3.2 PUBLIC MEASUREMENT has 0% weight (owner 10-25).
- Report Stage A clean 499, Stage B full 2,499, and Stage B unflagged 2,420; retain domain byte rows and exact manifest and sidecar hashes.
- Mark affected scores and composite UNCLEAN; disclose missing item receipt and 178 locked-evaluation hits; keep General, SimpleWiki and Facts unmapped (owner 10-25).
- Keep both candidates eligible and do not freeze a shortlist before scoring and reporting completion (owner 10-25).
- WRX owns GPU admission; corrected Event 17 is informational against baseline, while fatal or uncorrected WHEA or driver reset stops (AO-011; owner 10-25).
- Current scope is scoring only: no training, cloud or paid spend, BIOS, clocks, voltage, power, reboot or Gemma until lineage or owner direction (owner 10-25).

## Pointers
- Goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
- Score and decision history: docs/research_notes/ULTRA_DECISION_LEDGER.md
- Qwen panels and provenance: docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md
- Landscape and base-vs-instruct report: docs/research_notes/2026-10-25_trainer_model_landscape_and_base_checkpoints_v1.md
- Scoring evidence: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/
- Development log: docs/research_notes/t64-training/LOG.md
- Pause and resume protocol: 2026-10-25_trial_pause_resume_plan_v1.md
