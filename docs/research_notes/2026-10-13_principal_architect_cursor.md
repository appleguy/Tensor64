# t64-training cursor
Updated: 2026-10-26 21:22 PDT (restart 17)

## Goal
- Active goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt.
- Current instruction: Continue only the approved shared scoring work; never launch a duplicate run.
- Decide whether pinned Nemotron-3.5-Super-VL-120B-A12B Base-BF16 is viable through one WRX-admitted, route-labeled 64-document teacher-forced and raw top-32-write set. Base only; no tuned NVFP4 on WRX, student training, shortlist freeze, quantization, duplicate run, cloud or paid work, or hardware changes.

## Now
- Mac inventory verified: HF revision 5d80455a9bf1305b898a1088f8824b02ba451c93, 88 files / 248,937,457,506 B, tokenizer SHA-256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299. Not verified staged on WRX.
- Static route assessment is unchanged: Transformers 5.8.1 custom nemotron_h_omni auto-map and no-split blocks; no validated unquantized route on native Windows with RTX 4090 or RTX 3090. Generic Accelerate dispatch is not proof. Assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md.
- Memory numbers are hypotheses only: estimated routed experts 215.25 GiB; stale 233.64 GiB free-host sample leaves 18.39 GiB before runtime and OS; estimated 16.56 GiB non-experts on a 24,564 MiB GPU leaves 7.43 GiB before KV cache or activations.
- Latest WRX evidence remains stale: 08:36 Oct 26 checkpoint reports no live scoring or training process, retry3 wrapper failed before model load, Base-BF16 unstaged and no supported route. No current admission or route proof; do not infer current GPU or job state. Evidence: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md.
- Live rig lists this role at t64-training@t64, running with attention_required and process_identity_ambiguous. This tool shell has no OPENRIG_SESSION_NAME; rig whoami without a named session cannot resolve identity; attach to the already-bound node was refused. The prior thread UUID 01a173d9-ad09-7c33-b77e-0451e65891dd belonged to the parked flt tenure; current UUID or resume token is unverified. Direct read-only request reached operator-agent@kernel without sender identity. Durable identity-resolution qitem qitem-20261027042154-ac9b82cb75c988c2 is persisted to operator-agent@kernel and pending; no WRX status yet. Do not impersonate, relaunch flt, or launch another seat.
- Current context is Codex Luna xhigh at /Volumes/NVM/AI_Coding_Projects/Tensor64; filesystem is unrestricted and approvals disabled. No run started by this turn. WRX activity remains UNKNOWN until fresh evidence.
- Git: canonical main at 85d2e245; tracked worktree clean; unrelated untracked .openrig/ preserved.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T12 | Super VL Base-BF16 route, staging and shared performance and scoring set | t64-training, wrx-lead | waiting | After operator verifies the live seat and recipient, request current WRX route, staging and admission; one shared set only |
| T5 | Profile-informed single-flag screen | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T6 | Trainer-vs-llm.c comparison | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T11 | Elastic-depth pause and resume drill | t64-training, wrx-lead | waiting | Keep gated until training is reopened; then verify source and admission |
| T1 | Gemma lineage to HF base 24548b62 | wrx-lead | waiting | Verify lineage or receive owner direction before scoring |
| T8 | Landscape-report push delivery | fleet-operator | watch | Delivery unconfirmed; do not resend |

## Triggers
- When operator resolves this seat identity and verifies the WRX destination -> request read-only current route, staging, artifact hashes, clocks, host and GPU memory, and admission.
- When WRX proves a supported Base-BF16 route, matching staged artifact and tokenizer, adequate measured memory and fresh admission -> coordinate exactly one shared 64-document teacher-forced plus raw top-32 write set; retain per-document results, output bytes and throughput, peak RAM/VRAM, finite/retry/WHEA/driver guards, and route labels.
- If route support, staging, or memory or admission is not proven -> report unresolved and wait; do not substitute quantization or another model.
- If owner reopens training -> do T11, then T6 and T5 serially after fresh WRX admission; A and C are complete and must not be repeated.

## Standing rules
- Base-BF16 only for Super VL on WRX; no tuned NVFP4, training, quantization, duplicate run, cloud/paid spend, or hardware changes.
- WRX owns GPU admission. Corrected PCIe Event 17 is informational against machine baseline; fatal or uncorrected WHEA or driver reset stops.
- Keep both candidates eligible through approved reporting; do not freeze a shortlist. Preserve UNCLEAN and locked-eval disclosures on existing reports.
- Use rig only for coordination and launching; do not call removed zd or zagent entry points or resume work in retired flt. Verify the seat and recipient before attributed messages.

## Pointers
- Goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
- Super VL owner asks and verified Base-BF16: docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md; docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md
- Route assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md
- Last WRX checkpoint: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md
- Training log: docs/research_notes/t64-training/LOG.md
