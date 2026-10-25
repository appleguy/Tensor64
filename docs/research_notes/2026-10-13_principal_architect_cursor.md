# T64 training — current execution cursor
Updated: 2026-10-25 11:34 PDT | Agent: Codex Luna xhigh | Status: active; WRX scoring in progress

## Objective and authority
Complete the owner-approved teacher comparison and one profile-informed single-flag screen. Repo `AGENTS.md`, the decision ledger, owner selectors, and WRX queue admission govern. Do not redo A/C: MoE+Engram helps at 3B tokens (N3B VERDICT); seed 1997, >3B and upcycling remain untested. Cloud path is `.agents/skills/runpod-community-pods`.

## Current decisions
- Blend: 80% recorded-mix DW-BPB over the five Stage A/B domains + 20% AA v4.3.2 PUBLIC MEASUREMENT. Preserve domain rows; list General, SimpleWiki, and Facts as unmapped; claim no crosswalk.
- Score despite missing item-level receipt/disjointness proof. Mark affected scores/composite UNCLEAN and disclose the missing receipt and 178 locked-eval hits. Keep both teachers eligible; no early freeze. Freeze v3 manifest and ledger its SHA after the required panel reporting. Baseline is a fresh CE-only student.
- Corrected PCIe Event 17 is machine baseline; monitor baseline-plus-delta and do not block on Event 17 alone. Fatal/uncorrected WHEA stops. Preserve host/GPU admission and t64-training run-window gates.
- Hold Gemma until GGUF conversion lineage to HF base `24548b62` is verified. No cloud spend for the current local trainer comparison; do not access the owner's account, funds, or keys.

## Current state (last verified; recheck before acting)
- Git: canonical/origin main was `d79cb78d` at this refresh's start; this snapshot was prepared in leased worktree `agent/t64-training-qwen1131-progress` based on that commit. Prior task documentation commits are pushed and their source leases were integrated by cherry-pick. Preserve unrelated canonical dirt (cache-sentinel README, PI probe outputs, cursor rewrite prompt, vocab-map script).
- Latest read-only WRX receipt at 11:31:13 PDT shows Qwen35 Base Q4_K_M scorer PID 17004 active on GPU1/4090 at 1481/1575 batches. Latest supervisor sample (11:30:56) has Event 17=6/15m, equal to baseline 6, with no hard/fatal WHEA, driver reset, nonfinite/retry, or guard signal. Final score/health receipt is pending; recheck before acting.
- WRX sequence: finish Qwen cleanly, then GPU0 L6/L7 log-only 100-step profile after queue/window admission, then shard hash list, then controlled local trainer/llm.c comparison without overlap. Event 17 count does not gate these; host/GPU admission still does.
- Profile semantics confirmed from `train_t64cs.py`/`step_profiler.py`: `--torch-profile-dir` records one complete optimizer step, then continues. For this requested 100-step run, use `--steps 100 --torch-profile-step 20` (step 20 is zero-based/the 21st update). Capturing at step 100 needs 101 total steps; default LR warmup is 1,000 steps, so neither point is post-LR-ramp. WRX acknowledged this command and will run after Qwen exits, GPU0 is available, and no host gate is active.
- Gemma GGUF SHA `6991c775c658917fd144e3bdf14c9c40f09b3622049cdeb2e543135e74724508` lacks source revision/base marker. Local HF snapshot `24548b62` and tokenizer match do not prove conversion lineage. Evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/gemma_gguf_metadata.json`, `gemma_provenance_assessment.txt`.
- Panels: Stage A clean 499; Stage B full 2,499; unflagged 2,420. Five domains are web-edu, books, QA, science, recent encyclopedic. Raw-byte weights for all three panels are verified in `teacher_ranking_selector_proposal.md` and the ledger; Stage B unflagged uses sidecar SHA `f98545b1…`, with 79 unique `matched >= 80` IDs from 279 candidates and exact ID/domain matches. A and B manifest checksum receipts pass `zhash -c`. Training strata General/SimpleWiki/Facts remain unmapped. Missing item receipts/disjointness proof affects all scored results; retain the 178-hit disclosure.
- `prepare_score.py` read-only review confirms `matched >= 80`, exactly 79 Stage B flags, and checks both panels' expected counts, unique document IDs, manifest identity, byte counts, and document SHA-256 before scoring.
- Existing selector proposal: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-091647-3046/teacher_ranking_selector_proposal.md`; public AA values are estimated assistant variants, not exact base scores. Preserve PUBLIC MEASUREMENT label.
- Public-benchmark containment is INTERIM for the Q16 head-screen mix, not the final student mix. Exact/8-word union flags: ARC-Easy 13/2376, ARC-Challenge 11/1172, SciQ 5/1000, PIQA 24/1838, HellaSwag 4/10042, CSQA 2/1221, LAMBADA 0/5153; BLiMP 10/67000 pairs. Counts are lower bounds. Re-run the same declared rule after the final shard list is known. MMLU, WinoGrande, and BoolQ are pinned but have no item export, so are NOT SCANNED. Evidence: `docs/research_notes/2026-10-25_public_set_containment_q16_mix_v1.md` section 5 (commit `f28d29fe`).
- Outcome D: quantify training-step gap to GPU ceiling from the profile; pre-register one single-flag screen and float-resolution rule before running it. Earlier S3 is terminal FAIL: 1.10x throughput; `D=-0.0223667` outside `±0.0198732`.
- Landscape report: `docs/research_notes/2026-10-25_trainer_model_landscape_and_base_checkpoints_v1.md`; push notification was accepted by fleet-operator, delivery unconfirmed. Latest RunPod account/pod check is 2026-10-24 (0 pods); this comparison remains local/no-cloud.
- Updated goal replacement is pending on the confirmed `t64-training` lane at `wQ:pX`: `zd goal replace` wrote the current goal text and its helper is waiting for this Codex pane to become idle. `zd goal status` still returns the earlier goal; verify delivery after this turn before relying on goal state. Mac heavy containment scan remains held pending mac-lead's quiet-window release; PID 2394 is not ours. KD/cache/Nemotron smoke remain paused. No BIOS/clock/voltage/reboot changes.

## Open items and next actions
| Item | State | Next action |
|---|---|---|
| Qwen score | WRX active; latest receipt 1481/1575 at 11:31:13 PDT | Await final score/health receipt; retain UNCLEAN data disclosure |
| Gemma | Held | Obtain conversion record tying GGUF SHA to HF base `24548b62`; then score only if verified |
| Panels and freeze | Exact panel weights verified; no scores / no freeze | Report all panels after scoring; preserve the UNCLEAN disclosure, then freeze and ledger v3 manifest SHA |
| GPU0 profile and local comparison | Queued behind Qwen | Follow WRX order and host/GPU/window admission; no overlap or cloud spend |
| Outcome D screen | Waiting on profile | Pre-register flag, arms and float-resolution rule before running |
| Goal state | Replacement helper working; status still stale at 11:21 PDT | Recheck `zd goal status t64-training`; ensure selectors and active objective match this cursor |

## Pointers
Decision ledger: `docs/research_notes/ULTRA_DECISION_LEDGER.md`; development log: `docs/research_notes/t64-training/LOG.md`; teacher evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/`; selector proposal and task result: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-091647-3046/`.
