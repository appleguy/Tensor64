# T64 training — current execution cursor
Updated: 2026-10-25 11:11 PDT | Agent: Codex Luna xhigh | Status: active; WRX scoring in progress

## Objective and authority
Complete the owner-approved teacher comparison and one profile-informed single-flag screen. Repo `AGENTS.md`, the decision ledger, owner selectors, and WRX queue admission govern. Do not redo A/C: MoE+Engram helps at 3B tokens (N3B VERDICT); seed 1997, >3B and upcycling remain untested. Cloud path is `.agents/skills/runpod-community-pods`.

## Current decisions
- Blend: 80% recorded-mix DW-BPB over the five Stage A/B domains + 20% AA v4.3.2 PUBLIC MEASUREMENT. Preserve domain rows; list General, SimpleWiki, and Facts as unmapped; claim no crosswalk.
- Score despite missing item-level receipt/disjointness proof. Mark affected scores/composite UNCLEAN and disclose the missing receipt and 178 locked-eval hits. Keep both teachers eligible; no early freeze. Freeze v3 manifest and ledger its SHA after the required panel reporting. Baseline is a fresh CE-only student.
- Corrected PCIe Event 17 is machine baseline; monitor baseline-plus-delta and do not block on Event 17 alone. Fatal/uncorrected WHEA stops. Preserve host/GPU admission and t64-training run-window gates.
- Hold Gemma until GGUF conversion lineage to HF base `24548b62` is verified. No cloud spend for the current local trainer comparison; do not access the owner's account, funds, or keys.

## Current state (last verified; recheck before acting)
- Git: canonical main and origin/main were `90434ae4` at work start. This status refresh is in leased worktree `agent/t64-training-qwen1106-cursor` based on `90434ae4`; canonical unrelated dirt remains (cache-sentinel README, PI probe outputs, cursor rewrite prompt, vocab-map script). Preserve it.
- WRX last reported Qwen35 Base Q4_K_M on GPU1/4090, scorer PID 17004, at 1171/1575 batches (11:06 PDT). Event 17 was 6/15m, matching run-start baseline 6; no hard/fatal WHEA, driver reset, or guard stop. No final finite/retry receipt or score yet. Treat as a timestamped report, not live state.
- WRX sequence: finish Qwen cleanly, then GPU0 L6/L7 log-only 100-step profile after queue/window admission, then shard hash list, then controlled local trainer/llm.c comparison without overlap. Event 17 count does not gate these; host/GPU admission still does.
- Gemma GGUF SHA `6991c775c658917fd144e3bdf14c9c40f09b3622049cdeb2e543135e74724508` lacks source revision/base marker. Local HF snapshot `24548b62` and tokenizer match do not prove conversion lineage. Evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/gemma_gguf_metadata.json`, `gemma_provenance_assessment.txt`.
- Panels: Stage A clean 499; Stage B full 2,499; unflagged 2,420. Five domains are web-edu, books, QA, science, recent encyclopedic. Existing raw-byte totals: A 2,588,362; B full 8,661,677. B unflagged weights need exact 79-ID containment sidecar and recomputation. Training strata General/SimpleWiki/Facts remain unmapped. Missing item receipts/disjointness proof affects all relevant results; retain the 178-hit disclosure.
- Existing selector proposal: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-091647-3046/teacher_ranking_selector_proposal.md`; public AA values are estimated assistant variants, not exact base scores. Preserve PUBLIC MEASUREMENT label.
- Outcome D: quantify training-step gap to GPU ceiling from the profile; pre-register one single-flag screen and float-resolution rule before running it. Earlier S3 is terminal FAIL: 1.10x throughput; `D=-0.0223667` outside `±0.0198732`.
- Landscape report: `docs/research_notes/2026-10-25_trainer_model_landscape_and_base_checkpoints_v1.md`; push notification was accepted by fleet-operator, delivery unconfirmed. Latest RunPod account/pod check is 2026-10-24 (0 pods); this comparison remains local/no-cloud.
- Updated goal replacement was scheduled for the confirmed `t64-training` lane; verify `zd goal status t64-training` after helper delivery. Mac heavy containment scan remains held pending mac-lead's quiet-window release; PID 2394 is not ours. KD/cache/Nemotron smoke remain paused. No BIOS/clock/voltage/reboot changes.

## Open items and next actions
| Item | State | Next action |
|---|---|---|
| Qwen score | WRX active; last 1171/1575 | Await final score/health receipt; retain UNCLEAN data disclosure |
| Gemma | Held | Obtain conversion record tying GGUF SHA to HF base `24548b62`; then score only if verified |
| Panels and freeze | No scores / no freeze | Obtain exact 79-ID sidecar; compute unflagged weights; report all panels, then freeze manifest SHA |
| GPU0 profile and local comparison | Queued behind Qwen | Follow WRX order and host/GPU/window admission; no overlap or cloud spend |
| Outcome D screen | Waiting on profile | Pre-register flag, arms and float-resolution rule before running |
| Goal state | Replace scheduled | Recheck `zd goal status t64-training`; ensure selectors and active objective match this cursor |

## Pointers
Decision ledger: `docs/research_notes/ULTRA_DECISION_LEDGER.md`; development log: `docs/research_notes/t64-training/LOG.md`; teacher evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/`; selector proposal and task result: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-091647-3046/`.
