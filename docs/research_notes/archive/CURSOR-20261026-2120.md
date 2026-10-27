# t64-training cursor
Updated: 2026-10-26 19:25 PDT (restart 17)

## Goal
- Paused by owner. Source: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`.
- Outcome when reopened: decide whether the pinned Nemotron-3.5-Super-VL-120B-A12B Base-BF16 is a viable Tensor64 teacher through one WRX-admitted, route-labeled 64-document teacher-forced and raw top-32-write set. Base only; never load tuned NVFP4 on WRX, train a student, freeze a shortlist, or duplicate a score run.
- Parent instruction, verbatim: “Read and follow /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt as the active goal. Continue only the approved shared scoring work; never launch a duplicate run.” Goal status is paused; do not resume absent owner direction.

## Now
- Base identity recorded verified on Mac: HF revision `5d80455a9bf1305b898a1088f8824b02ba451c93`, 88 files / 248,937,457,506 B, tokenizer SHA-256 `d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299`; source note `docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md` §4g. Not staged on WRX.
- Static route check: config uses Transformers 5.8.1, custom `nemotron_h_omni` auto-map; routed experts are tensors inside no-split blocks. Generic Accelerate dispatch does not prove support on WRX native Windows / RTX 4090 Ada / RTX 3090 Ampere. No validated unquantized route or Super VL run.
- Memory arithmetic only, not a fit test: routed experts 215.25 GiB; the old 233.64 GiB free-host sample leaves 18.39 GiB before runtime/OS; 16.56 GiB non-experts on a 24,564 MiB GPU leaves 7.43 GiB before KV/activations/runtime. Those samples are stale; no fresh admission.
- Last WRX report: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md` (queues idle at that snapshot; Lightning retry3 wrapper failed before model load; Super VL unstaged). Do not infer current WRX state from it. No WRX reply to the latest read-only route/admission request was recorded before parking.
- Codex `/ps` reported one background terminal. Codex `/stop` stopped the listed background terminal; its tool wrapper returned `UnknownProcessId` after closure. Follow-up `rig ps` still showed this seat running; the targeted local process check found no matching scoring/training command. The active Codex process is PID 71979, thread `01a173d9-ad09-7c33-b77e-0451e65891dd`; no other job was stopped.
- Native seat: rig `flt` / logical `native.t64-training` / `t64-training@flt`; rig id `01M5XADJB6ZDHE3754GZ5E9RBV`. Codex thread UUID `01a173d9-ad09-7c33-b77e-0451e65891dd`; resume type `codex_id`, resume token present, identity verified. Historical Herdr alias `claude`, pane `wQ:pX`. Current capture shows GPT-6-Luna xhigh; rig effort reports xhigh, while rig model metadata is unknown. Current shell/files permissions unrestricted, approvals disabled; rig next-launch plan is danger-full-access / approvals never; native settings are otherwise unverified.
- Exact restart command after owner reopens this paused goal: `OPENRIG_HOME=/Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/openrig /Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/npm/bin/rig launch flt native.t64-training` (uses the managed Codex resume identity; do not use a fresh-seat launch).
- Canonical repo is `main` at `f69a7422`. Preserve unrelated untracked `.openrig/` and `docs/research_notes/archive/CURSOR-20261026-1915.md`; this cursor and `docs/research_notes/t64-training/LOG.md` are the only paths to update for this park.
- Verbatim owner route ask, O15: “Let's use just the base for teacher testing. Can the instruction tuned checkpoint move to the back if it is possible to run there, or is there an MLX version of it?” O16: “To the Mac”. Verbatim park order:

  > Park and exit completely. 1) At your next safe point (no tool, job, BIOS or boot step mid-flight; finish or park it cleanly) write your latest state into ONE compacted cursor at your normal cursor path (under 24 KB: goal, verified state, live resources, blockers, next 1-3 actions, your exact native thread/session UUID, exact restart command, owner asks verbatim) plus a short log entry. 2) Send me a one-line receipt: rig send fleet-operator@flt "<seat> parked: cursor <path> uuid <id>". If rig is not on your PATH use /Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/npm/bin/rig with OPENRIG_HOME=/Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/openrig (the rig is now named flt; seats are role@flt). 3) Then exit your agent process (/quit for Codex, /exit for Claude, end the agy conversation for agy seats). Do not start new work and do not resume goals. We resume later only if needed; this also avoids cold cache reads.
- Coordination/launch only through rig. Do not call removed `zd`, `zagent-peer`, `zagent-new`, `zagent-self-clear`, `zagent-relaunch-lead`, `goalctl`, `herdr-goal`, `lead-keepwarm`, `zagent-jobs`, or `agyh`, including by repo path. If rig cannot perform needed goal control or another task, send that gap to `fleet-operator@flt` with `rig send`.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T12 | Super VL base-only shared route/performance set | t64-training, wrx-lead | waiting | Owner reopens; WRX provides supported route, staging and fresh admission; then one shared 64-document set |
| T5 | Single-flag screen | t64-training, wrx-lead | waiting | Owner reopens training; then fresh WRX admission |
| T6 | Trainer-vs-llm.c comparison | t64-training, wrx-lead | waiting | Owner reopens training; then fresh WRX admission |
| T11 | Pause/resume drill | t64-training, wrx-lead | waiting | Owner reopens training; then verify source and obtain fresh admission |
| T1 | Gemma lineage to HF base 24548b62 | wrx-lead | waiting | Verify lineage or receive owner direction, then fresh admission |
| T8 | Landscape-report push delivery | fleet-operator | watch | Delivery unconfirmed; do not resend |

## Triggers
- While goal remains paused -> no work or goal resumption.
- When owner explicitly reopens -> re-read this cursor and goal file; use `rig ps --nodes`, then request current WRX route, staging, GPU/host memory and admission. The 08:17 snapshot is stale.
- When WRX proves an unquantized supported Base-BF16 route and stages it with fresh admission -> one shared fixed 64-document teacher-forced test plus raw top-32 logits-write proxy; capture per-document rows, bytes, rates, peak RAM/VRAM and finite/retry/WHEA/driver guards; write route-specific viability report.
- If no supported route or memory headroom is demonstrated -> report no test/viability unresolved; do not substitute quantization or another model.
- When owner reopens training -> resume T11, then T6 and T5 serially after fresh WRX admission. A/C are complete; do not repeat them.

## Standing rules
- Owner goal is paused; never resume without owner direction.
- Base BF16 only for Super VL on WRX; no tuned NVFP4, training, cloud/paid work, quantization, duplicate run, or hardware setting change.
- WRX owns GPU admission. Corrected Event 17 is informational; fatal/uncorrected WHEA or driver reset stops.
- Use `rig` for agent coordination and launching; preserve other seats and unread held messages.
- Keep existing UNCLEAN labels, unmapped-strata disclosures, both teacher candidates eligible, and no early shortlist freeze.

## Pointers
- Goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`
- Super VL owner asks and verified Base-BF16: `docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md`; `docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md`
- Route assessment: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md`
- Last WRX checkpoint: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md`
- Training log: `docs/research_notes/t64-training/LOG.md`
