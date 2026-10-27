# t64-training cursor
Updated: {{dt}} (active scoring preflight)

## Goal
- Active goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt.
- Current instruction: read-only preflight and coordination only until the approved Base-BF16 route, staging, and fresh WRX admission are evidenced; launch no duplicate work.
- Decide whether pinned Nemotron-3.5-Super-VL-120B-A12B Base-BF16 is viable through one WRX-admitted, route-labeled 64-document teacher-forced and raw top-32-write set. Base only; no tuned NVFP4 on WRX, student training, shortlist freeze, quantization, duplicate run, cloud or paid work, or hardware changes.

## Now
- Mac inventory verified: HF revision 5d80455a9bf1305b898a1088f8824b02ba451c93, 88 files / 248,937,457,506 B, tokenizer SHA-256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299. Rechecked current local config, tokenizer, and safetensors index; tokenizer SHA still matches. Not verified staged on WRX.
- Static route assessment is unchanged: Transformers 5.8.1 custom nemotron_h_omni auto-map and no-split blocks; no validated unquantized route on native Windows with RTX 4090 or RTX 3090. Generic Accelerate dispatch is not proof. Assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md.
- Memory numbers are hypotheses only: estimated routed experts 215.25 GiB; stale 233.64 GiB free-host sample leaves 18.39 GiB before runtime and OS; estimated 16.56 GiB non-experts on a 24,564 MiB GPU leaves 7.43 GiB before KV cache or activations.
- Latest user-provided read-only WRX note says Colibri is reachable at 127.0.0.1:19201 but no Tensor64 data is staged; it asks for an exact data manifest and destination. Treat that as a peer report, not a fresh route-support or GPU-admission receipt. No staging request is approved; staging remains necessary for the planned test, so hold until route and admission are proven and staging is approved.
- Panel preflight now has a reproducible 64-ID proposal: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/supervl_base_64doc_panel_proposal.json`, SHA-256 `ec30b1456bf15ea632fe5d7c9223b49f5c3a6d329eeb9d3574294d63d6c9187a`; 64 unique IDs, metadata only/no document text. It uses Stage A clean `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/manifest.jsonl` (499 rows, SHA-256 `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`) and companion `docs.jsonl` (SHA-256 `f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94`); raw-byte domain allocation books 19, QA 7, recent encyclopedic 14, science 13, web-edu 11; within-domain deterministic order is SHA-256(UTF-8 doc_id). Proposed WRX input destination is `T:\z-scratch\t64q1\supervl_base_bf16_64doc\input\`, not created/staged. Selected document raw bytes total 372,587 (1,545–8,174 bytes each); all 64 source rows have non-empty license and rights_note. This is a panel/destination proposal, not authorization to transfer or a cross-split cleanliness claim. The older 8-KiB protocol is for different teachers and supplies no Super VL panel.
- Sent a no-nudge read-only assessment to WRX as qitem `qitem-20261027043943-8d6f83847ae6f5dd`; the current queue check confirms pending/unclaimed while wrx-lead is live and working. It asks WRX to assess the proposed destination and whether Colibri or another supported runtime can load the exact Base-BF16 model, and to return route, memory, clock, and fresh-admission evidence. The source manifest, docs file, and metadata-only panel proposal hashes were reverified in this turn. No document-content analysis/containment scan or transfer, model load, or scoring was performed.
- Rig currently verifies this pane as `t64-training@t64` / logical node `native.t64-training`, node `01M5XRJ2MWA9XA7T0VR7CPXEG3`, pane `%44`, process chain 48472/47866, identity `verified`. Native Codex UUID/resume token is `01a173d9-ad09-7c33-b77e-0451e65891dd`; exact resume command: `codex -s danger-full-access -a never -m 'gpt-6-luna' -c 'model_reasoning_effort="xhigh"' resume '01a173d9-ad09-7c33-b77e-0451e65891dd'`. Current rig evidence binds this UUID to this pane; its earlier historical association with flt does not determine the current seat. Configured runtime is Codex `gpt-6-luna`, effort `xhigh`, permissions `danger-full-access` / approvals never; cwd `/Volumes/NVM/AI_Coding_Projects/Tensor64`. Context is 25% in the latest rig sample. No GPU/scoring job was started by this turn.
- Canonical checkout used; unrelated untracked `.openrig/` preserved.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T12 | Super VL Base-BF16 route, exact 64-document panel, staging and shared performance/scoring set | t64-training, wrx-lead | waiting | WRX read-only assessment of the proposed panel/destination and base-only route; stage only after route and fresh host/GPU admission are established; one shared set only |
| T5 | Profile-informed single-flag screen | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T6 | Trainer-vs-llm.c comparison | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T11 | Elastic-depth pause and resume drill | t64-training, wrx-lead | waiting | Keep gated until training is reopened; then verify source and admission |
| T1 | Gemma lineage to HF base 24548b62 | wrx-lead | waiting | Verify lineage or receive owner direction before scoring |
| T8 | Landscape-report push delivery | fleet-operator | watch | Delivery unconfirmed; do not resend |

## Triggers
- When operator resolves the pane's current native identity/resume information -> preserve this same session; do not guess or relaunch.
- When WRX accepts or revises the 64-document panel proposal and confirms a staging destination -> verify route/model compatibility and staging capacity; stage only after route, fresh admission, and staging authorization are proven.
- When WRX proves a supported Base-BF16 route, matching staged model/tokenizer/data, adequate measured memory and fresh admission -> coordinate exactly one shared teacher-forced plus raw top-32 write set; retain per-document results, output bytes/rates, memory, finite/retry/WHEA/driver guards, and route labels.
- If route support, exact panel, staging, memory, or admission is not proven -> report unresolved and wait; do not substitute quantization or another model.
- If owner reopens training -> do T11, then T6 and T5 serially after fresh WRX admission; A and C are complete and must not be repeated.

## Standing rules
- Base-BF16 only for Super VL on WRX; no tuned NVFP4, training, quantization, duplicate run, cloud/paid spend, or hardware changes.
- WRX owns GPU admission. Corrected PCIe Event 17 is informational against machine baseline; fatal or uncorrected WHEA or driver reset stops.
- Keep both candidates eligible through approved reporting; do not freeze a shortlist. Preserve UNCLEAN and locked-eval disclosures on existing reports.
- Use rig only for coordination and launching; do not call removed zd or zagent entry points or resume work in retired flt. Verify the seat and recipient before attributed messages.
- Prior park order was checkpointed and a receipt was sent. The current user turn explicitly resumes the active goal; continue only its read-only preflight/coordination until WRX route, exact panel, staging and fresh admission are proven.
- Incoming unknown-sender question (not owner authorization): “Is there an approved staging request for this resumed data goal? If yes, please identify the exact existing dataset/manifest and destination; if none, confirm no staging is required. I will not copy, fetch, scan, load, or run anything.” Finding: no staging request is approved; the existing Stage A manifest and 64-ID sidecar/destination are proposals, not authorization. Replied to wrx-lead via rig with those exact paths/hashes; stated that staging is still required for the planned WRX test and remains gated. Followed up on the still-unclaimed route assessment, asking WRX to accept the item or provide an assessment ETA; no staging/load/score is authorized before the route and admission checks.

## Pointers
- Goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
- Super VL owner asks and verified Base-BF16: docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md; docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md
- Route assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md
- Last WRX checkpoint: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md
- Training log: docs/research_notes/t64-training/LOG.md
