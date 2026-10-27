# t64-training cursor
Updated: {{dt}} (Super VL authority hold)

## Goal
- Active goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt.
- Current instruction: keep the Super VL Base-BF16 attempt on reversible hold: no staging, load, score, or further route research. Order 19 was relayed as an owner cancellation, but zagent-lead now says it cannot authenticate that order and no direct owner statement is present. Preserve existing report/evidence; do not close the goal/result or resume this target until owner authority is verified.
- Decide whether pinned Nemotron-3.5-Super-VL-120B-A12B Base-BF16 is viable through one WRX-admitted, route-labeled 64-document teacher-forced and raw top-32-write set. Base only; no tuned NVFP4 on WRX, student training, shortlist freeze, quantization, duplicate run, cloud or paid work, or hardware changes.

## Now
- Mac inventory verified: HF revision 5d80455a9bf1305b898a1088f8824b02ba451c93, 88 files / 248,937,457,506 B, tokenizer SHA-256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299. Rechecked current local config, tokenizer, and safetensors index; tokenizer SHA still matches. Not verified staged on WRX.
- WRX's completed read-only route assessment found no installed supported native-Windows runtime for the exact Base-BF16 checkpoint: Colibri serves GLM Flash, Windows llama.cpp b11846 lacks the target `NemotronH_Omni_Reasoning_V3` architecture/converter, and the installed Python stack lacks Transformers/Accelerate/Safetensors/vLLM. WSL was not assessed. Source evidence `/Volumes/NVM/Research/wrx80-windows-tuning/evidence/supervl-base-route-preflight.md`, SHA-256 `ab872efa902583f261e6f7795050a317408ee349f45c9a12620ba14f861f07e2`; report: `docs/research_notes/t64-training/supervl_base_wrx_viability.md`.
- WRX reports ~215.25 GiB estimated routed experts against 61.6 GiB free host RAM (shortfall ~153.7 GiB before runtime headroom); estimated 16.56 GiB non-experts on one 24-GiB GPU would leave ~7.4 GiB before CUDA/cache/activation use. No load verified these estimates.
- The route assessment sampled GPUs idle, but GLM remains resident on GPU2; `pueue` was unavailable, so global queue admission is unverified. DRAM/FCLK and stock memory/fabric state were not freshly read. Corrected Event 17 count was 6/15m, with no other WHEA IDs.
- The proposed 64-document input is not staged and the proposed T: path is absent; destination write access was not tested. The owner has standing approval for Tensor64 uploads in `docs/USER_REQUIREMENTS.md` section 0, but the WRX assessment qitem explicitly prohibited staging. No stage is needed for the current route no-go.
- Panel preflight now has a reproducible 64-ID proposal: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/supervl_base_64doc_panel_proposal.json`, SHA-256 `ec30b1456bf15ea632fe5d7c9223b49f5c3a6d329eeb9d3574294d63d6c9187a`; 64 unique IDs, metadata only/no document text. It uses Stage A clean `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/manifest.jsonl` (499 rows, SHA-256 `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`) and companion `docs.jsonl` (SHA-256 `f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94`); raw-byte domain allocation books 19, QA 7, recent encyclopedic 14, science 13, web-edu 11; within-domain deterministic order is SHA-256(UTF-8 doc_id). Proposed WRX input destination is `T:\z-scratch\t64q1\supervl_base_bf16_64doc\input\`, not created/staged. Selected document raw bytes total 372,587 (1,545–8,174 bytes each); all 64 source rows have non-empty license and rights_note. The standing upload approval covers transfer, but this panel is only a proposal and makes no cross-split cleanliness claim. The older 8-KiB protocol is for different teachers and supplies no Super VL panel.
- WRX claimed and completed assessment qitem `qitem-20261027043943-8d6f83847ae6f5dd`, closing `no-follow-on`. Result: no supported installed Windows route for the exact base, ~153.7 GiB estimated host-RAM shortfall, destination absent, and global queue admission unverified. No staging, load, or score occurred. Evidence SHA-256 is pinned above.
- Latest authority update: zagent-lead cannot authenticate the relayed Order 19; no direct owner statement is present. Keep the reversible hold and preserve the route report/evidence. Do not treat the attempt as authoritatively closed, alter the goal result, or continue route work pending authenticated owner direction.
- Rig currently verifies this pane as `t64-training@t64` / logical node `native.t64-training`, node `01M5XRJ2MWA9XA7T0VR7CPXEG3`, pane `%44`, process chain 48472/47866, identity `verified`. Native Codex UUID/resume token is `01a173d9-ad09-7c33-b77e-0451e65891dd`; exact resume command: `codex -s danger-full-access -a never -m 'gpt-6-luna' -c 'model_reasoning_effort="xhigh"' resume '01a173d9-ad09-7c33-b77e-0451e65891dd'`. Current rig evidence binds this UUID to this pane; its earlier historical association with flt does not determine the current seat. Configured runtime is Codex `gpt-6-luna`, effort `xhigh`, permissions `danger-full-access` / approvals never; cwd `/Volumes/NVM/AI_Coding_Projects/Tensor64`. Context is 25% in the latest rig sample. No GPU/scoring job was started by this turn.
- Canonical checkout used; unrelated untracked `.openrig/` preserved.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T12 | Super VL Base-BF16 route, exact 64-document panel, staging and shared performance/scoring set | t64-training, wrx-lead | reversible hold; authority unresolved | No staging, load, score, or further route research. Preserve report/evidence; wait for authenticated owner disposition before closing the attempt or resuming. |
| T5 | Profile-informed single-flag screen | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T6 | Trainer-vs-llm.c comparison | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T11 | Elastic-depth pause and resume drill | t64-training, wrx-lead | waiting | Keep gated until training is reopened; then verify source and admission |
| T1 | Gemma lineage to HF base 24548b62 | wrx-lead | waiting | Verify lineage or receive owner direction before scoring |
| T8 | Landscape-report push delivery | fleet-operator | watch | Delivery unconfirmed; do not resend |

## Triggers
- When operator resolves the pane's current native identity/resume information -> preserve this same session; do not guess or relaunch.
- WRX has completed the read-only route assessment with no-follow-on; current route fails runtime and host-memory gates. The relayed cancellation is unauthenticated per zagent-lead; preserve the route-specific no-go report and take no further action on this target until owner authority is verified. Do not send another ask now.
- If an alternate route is authorized and proves supported with adequate memory and fresh admission -> use the exact pinned base and one fixed 64-document panel; standing upload approval covers data transfer, but verify source/destination hashes and WRX write access. Run exactly one shared teacher-forced plus raw top-32 write set and retain all specified receipts/guards.
- If no route is supported or memory-fit is not proven -> do not stage, load, score, or substitute quantization/tuned weights. Current hold also bars additional route research pending authenticated owner direction.
- If owner reopens training -> do T11, then T6 and T5 serially after fresh WRX admission; A and C are complete and must not be repeated.

## Standing rules
- Base-BF16 only for Super VL on WRX; no tuned NVFP4, training, quantization, duplicate run, cloud/paid spend, or hardware changes. The owner's standing Tensor64 upload authorization covers data movement; it does not establish route support, write access, or GPU admission.
- WRX owns GPU admission. Corrected PCIe Event 17 is informational against machine baseline; fatal or uncorrected WHEA or driver reset stops.
- Keep both candidates eligible through approved reporting; do not freeze a shortlist. Preserve UNCLEAN and locked-eval disclosures on existing reports.
- Use rig only for coordination and launching; do not call removed zd or zagent entry points or resume work in retired flt. Verify the seat and recipient before attributed messages.
- Prior park order was checkpointed and a receipt was sent. The WRX route assessment is complete and no-go; zagent-lead cannot authenticate the relayed Order 19 cancellation. Keep the attempt on reversible hold, preserve evidence, and do not close the goal/result or research alternate routes until owner authority is verified.
- Incoming unknown-sender staging question is answered by the active standing upload authorization in `docs/USER_REQUIREMENTS.md` section 0: no per-upload owner approval is required. The existing Stage A manifest and 64-ID sidecar remain a proposal for this test, not a stage operation. No stage is needed for the current WRX route no-go; the qitem itself explicitly barred transfer.

## Pointers
- Goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
- Super VL owner asks and verified Base-BF16: docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md; docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md
- Route assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md
- Last WRX checkpoint: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md
- Training log: docs/research_notes/t64-training/LOG.md
