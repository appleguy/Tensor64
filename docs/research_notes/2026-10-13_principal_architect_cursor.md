# t64-training cursor
Updated: {{dt}} (park checkpoint)

## Goal
- Active goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt.
- Current instruction: read-only preflight and coordination only until the approved Base-BF16 route, staging, and fresh WRX admission are evidenced; launch no duplicate work.
- Decide whether pinned Nemotron-3.5-Super-VL-120B-A12B Base-BF16 is viable through one WRX-admitted, route-labeled 64-document teacher-forced and raw top-32-write set. Base only; no tuned NVFP4 on WRX, student training, shortlist freeze, quantization, duplicate run, cloud or paid work, or hardware changes.

## Now
- Mac inventory verified: HF revision 5d80455a9bf1305b898a1088f8824b02ba451c93, 88 files / 248,937,457,506 B, tokenizer SHA-256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299. Not verified staged on WRX.
- Static route assessment is unchanged: Transformers 5.8.1 custom nemotron_h_omni auto-map and no-split blocks; no validated unquantized route on native Windows with RTX 4090 or RTX 3090. Generic Accelerate dispatch is not proof. Assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md.
- Memory numbers are hypotheses only: estimated routed experts 215.25 GiB; stale 233.64 GiB free-host sample leaves 18.39 GiB before runtime and OS; estimated 16.56 GiB non-experts on a 24,564 MiB GPU leaves 7.43 GiB before KV cache or activations.
- Latest WRX read-only note relayed by an unknown sender says Colibri is reachable at 127.0.0.1:19201 but no Tensor64 data is staged; it requests an exact data manifest and destination. This is not a fresh WRX route-support or GPU-admission receipt. The last durable WRX admission/route evidence is stale (see evidence pointer below); do not infer current GPU/job state.
- The approved performance-test proposal says “a fixed 64-document subset of the staged documents” but names no exact subset manifest, selector, or WRX destination. The older 8-KiB logit-write protocol is for different teachers and does not supply this Super VL panel. Therefore there is no actionable approved staging request with exact source/destination; staging cannot be called unnecessary because the goal still requires input data. Do not copy, fetch, scan, load, or run pending an owner-selected/approved exact panel and WRX destination.
- Rig resolves this pane by canonical session name `t64-training@t64` (logical node `native.t64-training`, node ID `01M5XRJ2MWA9XA7T0VR7CPXEG3`, registered tmux pane `%44`, observed PID 47866), but process identity remains `process_identity_ambiguous`. Rig has no native session UUID, Codex resume token/command, or permission-mode detail (`resumeType=null`, `resumeCommand=null`, context usage unavailable). Prior UUID `01a173d9-ad09-7c33-b77e-0451e65891dd` belongs to retired flt, not this pane. Never guess a resume ID or attach/launch another seat. Configured runtime is Codex `gpt-6-luna`, effort `xhigh`; cwd `/Volumes/NVM/AI_Coding_Projects/Tensor64`; environment reports filesystem unrestricted and approvals disabled. The rig activity view shows one background terminal of unknown identity; leave it untouched. No command or GPU job was started by this turn. A one-line park receipt was sent to fleet-operator@flt with `rig send`; tool reports delivery without sender identity. Pane remains intact because native UUID/resume command are unavailable and identity is ambiguous; `/quit` was not sent.
- Git: canonical main at `44064726`; tracked worktree clean; unrelated untracked `.openrig/` preserved.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T12 | Super VL Base-BF16 route, exact 64-document panel, staging and shared performance/scoring set | t64-training, wrx-lead | waiting | Owner must identify/approve the exact existing panel manifest/selection and WRX destination; then WRX verifies route, staged model/data, and fresh admission; one shared set only |
| T5 | Profile-informed single-flag screen | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T6 | Trainer-vs-llm.c comparison | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T11 | Elastic-depth pause and resume drill | t64-training, wrx-lead | waiting | Keep gated until training is reopened; then verify source and admission |
| T1 | Gemma lineage to HF base 24548b62 | wrx-lead | waiting | Verify lineage or receive owner direction before scoring |
| T8 | Landscape-report push delivery | fleet-operator | watch | Delivery unconfirmed; do not resend |

## Triggers
- When operator resolves the pane's current native identity/resume information -> preserve this same session; do not guess or relaunch.
- When owner pins an exact existing 64-document dataset/manifest (or deterministic subset recipe) and WRX destination -> WRX may assess staging read-only; no transfer until separately authorized/needed.
- When WRX proves a supported Base-BF16 route, matching staged model/tokenizer/data, adequate measured memory and fresh admission -> coordinate exactly one shared teacher-forced plus raw top-32 write set; retain per-document results, output bytes/rates, memory, finite/retry/WHEA/driver guards, and route labels.
- If route support, exact panel, staging, memory, or admission is not proven -> report unresolved and wait; do not substitute quantization or another model.
- If owner reopens training -> do T11, then T6 and T5 serially after fresh WRX admission; A and C are complete and must not be repeated.

## Standing rules
- Base-BF16 only for Super VL on WRX; no tuned NVFP4, training, quantization, duplicate run, cloud/paid spend, or hardware changes.
- WRX owns GPU admission. Corrected PCIe Event 17 is informational against machine baseline; fatal or uncorrected WHEA or driver reset stops.
- Keep both candidates eligible through approved reporting; do not freeze a shortlist. Preserve UNCLEAN and locked-eval disclosures on existing reports.
- Use rig only for coordination and launching; do not call removed zd or zagent entry points or resume work in retired flt. Verify the seat and recipient before attributed messages.
- Latest owner order: “Park and exit completely. 1) At your next safe point (no tool, job, BIOS or boot step mid-flight; finish or park it cleanly) write your latest state into ONE compacted cursor at your normal cursor path (under 24 KB: goal, verified state, live resources, blockers, next 1-3 actions, your exact native thread/session UUID, exact restart command, owner asks verbatim) plus a short log entry. 2) Send me a one-line receipt: rig send fleet-operator@flt \"<seat> parked: cursor <path> uuid <id>\". 3) Then exit your agent process (/quit for Codex). Do not start new work and do not resume goals.” UUID/resume command remain unavailable, so report this specific identity blocker rather than fabricate either value. Receipt send was delivered without sender identity; do not claim verified attribution or a clean exit.
- Incoming unknown-sender question (not owner authorization): “Is there an approved staging request for this resumed data goal? If yes, please identify the exact existing dataset/manifest and destination; if none, confirm no staging is required. I will not copy, fetch, scan, load, or run anything.” Finding: no exact approved panel/destination is recorded; do not claim that staging is unnecessary.

## Pointers
- Goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
- Super VL owner asks and verified Base-BF16: docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md; docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md
- Route assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md
- Last WRX checkpoint: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md
- Training log: docs/research_notes/t64-training/LOG.md
