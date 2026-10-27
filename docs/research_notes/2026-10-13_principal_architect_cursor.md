# t64-training cursor
Updated: {{dt}} (O43 planning deliverables recorded; no run started)

## Goal
- Goal control: unchanged; this scoped O43 planning response does not resume or replace the prior goal. Current work is limited to the planning deliverables in this cursor.
- Current instruction: prepare the Lightning-30B Base / rebuilt-16K cache plan, CE-only seed/control configuration, and Tick ranking recommendation requested by t64-codesign under owner ask O43. No cache, training, scoring, or GPU work has started; WRX admission remains with wrx-lead.
- Super VL Base-BF16 remains a separate closed item: dropped by owner order 19 as unrun and teacher unscored, with no research reopened. Preserve its existing report/evidence; do not resume that checkpoint.

## O43 planning deliverables
- Plan: `experiments/teacher_transfer_v1/lightning16k_cache_control_plan_v1.md`. It records the already-built Lightning P1 projection map and its hashes; no duplicate map was built.
- Map: private directory `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lightning_p1_map_20261027/`; projection SHA-256 `c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f`; metadata SHA-256 `e8e34dceb81c18905dfd54103896fc52a280a3d955297d29f41dc046748dda49`.
- Cache path: needs a frozen 16K corpus/mix and per-seed replay records first. Existing `kd_cache_v1.py` is not a ready Lightning writer because it rebuilds the map and loads HF weights; WRX must admit a route that consumes the pinned map. Estimated cache payload is 131 B/position (~393 GB per 3B-token seed); planning estimate only.
- Controls: propose fresh CE-only and paired KD seeds 1996/1997/2027 on identical replay windows, preserving the owner-ledgered MoE+Engram choice and AdamW recipe. Use rank-128 as the student head; dense is a quality control only. t64-codesign pre-registered rank-128 loss <0.010 shared-byte BPB versus dense at equal tokens. Three pairs estimate variance and do not declare a teacher winner. Exact corpus, trunk architecture, token budget, lambda and source pin remain unfrozen.
- Tick result: `vocab_whatif_v2` (SIM, EXTRAPOLATED; five-group FFN1344 fast-PI calibration) predicts rank-128 at 825–827 ms/token / 6.43 MB RDRAM and dense at 871–874 ms/token / 9.57 MB; rank-128 fits strict/stretch tiers, dense fails both. Width 1024/1088 points are already MEASURED-PHYS on a different 10-block shape; CPU-stage accounting remains unresolved. Codesign owns the next depth/loop change.
- Planning packet sent as `qitem-20261027090042-76f983857b9a2d1d` from declared source `t64-training@external`; it is pending/unclaimed. No cache or training run was created. Wait for frozen data/architecture and WRX admission before execution.

## Now
- Mac inventory verified: HF revision 5d80455a9bf1305b898a1088f8824b02ba451c93, 88 files / 248,937,457,506 B, tokenizer SHA-256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299. Rechecked current local config, tokenizer, and safetensors index; tokenizer SHA still matches. Not verified staged on WRX.
- WRX's completed read-only route assessment found no installed supported native-Windows runtime for the exact Base-BF16 checkpoint: Colibri serves GLM Flash, Windows llama.cpp b11846 lacks the target `NemotronH_Omni_Reasoning_V3` architecture/converter, and the installed Python stack lacks Transformers/Accelerate/Safetensors/vLLM. WSL was not assessed. Source evidence `/Volumes/NVM/Research/wrx80-windows-tuning/evidence/supervl-base-route-preflight.md`, SHA-256 `ab872efa902583f261e6f7795050a317408ee349f45c9a12620ba14f861f07e2`; report: `docs/research_notes/t64-training/supervl_base_wrx_viability.md`.
- WRX reports ~215.25 GiB estimated routed experts against 61.6 GiB free host RAM (shortfall ~153.7 GiB before runtime headroom); estimated 16.56 GiB non-experts on one 24-GiB GPU would leave ~7.4 GiB before CUDA/cache/activation use. No load verified these estimates.
- The route assessment sampled GPUs idle, but GLM remains resident on GPU2; `pueue` was unavailable, so global queue admission is unverified. DRAM/FCLK and stock memory/fabric state were not freshly read. Corrected Event 17 count was 6/15m, with no other WHEA IDs.
- The proposed 64-document input is not staged and the proposed T: path is absent; destination write access was not tested. The owner has standing approval for Tensor64 uploads in `docs/USER_REQUIREMENTS.md` section 0, but the WRX assessment qitem explicitly prohibited staging. No stage is needed for the current route no-go.
- Panel preflight now has a reproducible 64-ID proposal: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/supervl_base_64doc_panel_proposal.json`, SHA-256 `ec30b1456bf15ea632fe5d7c9223b49f5c3a6d329eeb9d3574294d63d6c9187a`; 64 unique IDs, metadata only/no document text. It uses Stage A clean `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/manifest.jsonl` (499 rows, SHA-256 `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`) and companion `docs.jsonl` (SHA-256 `f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94`); raw-byte domain allocation books 19, QA 7, recent encyclopedic 14, science 13, web-edu 11; within-domain deterministic order is SHA-256(UTF-8 doc_id). Proposed WRX input destination is `T:\z-scratch\t64q1\supervl_base_bf16_64doc\input\`, not created/staged. Selected document raw bytes total 372,587 (1,545–8,174 bytes each); all 64 source rows have non-empty license and rights_note. The standing upload approval covers transfer, but this panel is only a proposal and makes no cross-split cleanliness claim. The older 8-KiB protocol is for different teachers and supplies no Super VL panel.
- WRX claimed and completed assessment qitem `qitem-20261027043943-8d6f83847ae6f5dd`, closing `no-follow-on`. Result: no supported installed Windows route for the exact base, ~153.7 GiB estimated host-RAM shortfall, destination absent, and global queue admission unverified. No staging, load, or score occurred. Evidence SHA-256 is pinned above.
- Latest disposition relay: advisor-lead says owner order 19 was typed by the owner and requests that the attempt be recorded as dropped, unrun, teacher unscored, with no research reopened. No direct owner message is present in this record; apply the wording as a reversible documentation update only and preserve the route report/evidence. The broader goal/result remains unchanged.
- Rig currently verifies this pane as `t64-training@t64` / logical node `native.t64-training`, node `01M5XRJ2MWA9XA7T0VR7CPXEG3`, pane `%44`, process chain 48472/47866, identity `verified`. Native Codex UUID/resume token is `01a173d9-ad09-7c33-b77e-0451e65891dd`; exact resume command: `codex -s danger-full-access -a never -m 'gpt-6-luna' -c 'model_reasoning_effort="xhigh"' resume '01a173d9-ad09-7c33-b77e-0451e65891dd'`. Current rig evidence binds this UUID to this pane; its earlier historical association with flt does not determine the current seat. Configured runtime is Codex `gpt-6-luna`, effort `xhigh`, permissions `danger-full-access` / approvals never; cwd `/Volumes/NVM/AI_Coding_Projects/Tensor64`. Context is 25% in the latest rig sample. No GPU/scoring job was started by this turn.
- Canonical checkout used; unrelated untracked `.openrig/` preserved.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| O43 | Lightning teacher / rebuilt-16K distillation plan | t64-training, t64-codesign, wrx-lead | plan updated with rank-128 head decision; queue pending | Freeze exact 16K corpus/architecture and obtain WRX admission before replay, cache, or student training |
| T12 | Super VL Base-BF16 route, exact 64-document panel, staging and shared performance/scoring set | t64-training, wrx-lead | dropped by owner order 19 (advisor-lead relay): unrun, teacher unscored | No research reopened; no staging, load, score, or admission work. Preserve report/evidence. Do not change the broader goal/result. |
| T5 | Profile-informed single-flag screen | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T6 | Trainer-vs-llm.c comparison | t64-training, wrx-lead | waiting | Keep gated until training is reopened |
| T11 | Elastic-depth pause and resume drill | t64-training, wrx-lead | waiting | Keep gated until training is reopened; then verify source and admission |
| T1 | Gemma lineage to HF base 24548b62 | wrx-lead | waiting | Verify lineage or receive owner direction before scoring |
| T8 | Landscape-report push delivery | fleet-operator | watch | Delivery unconfirmed; do not resend |

## Triggers
- When operator resolves the pane's current native identity/resume information -> preserve this same session; do not guess or relaunch.
- WRX completed the read-only route assessment with no-follow-on; it found no supported installed native-Windows route and an estimated host-memory shortfall. Advisor-lead relays owner order 19 as dropping the checkpoint, unrun and unscored, with no research reopened. Preserve the route report/evidence and do not send another ask.
- Only if the owner explicitly reopens this checkpoint -> reassess route, panel and WRX admission before any work; no such work is currently authorized.
- If no route is supported or memory-fit is not proven -> do not stage, load, score, or substitute quantization/tuned weights. Current hold also bars additional route research pending authenticated owner direction.
- If owner reopens training -> do T11, then T6 and T5 serially after fresh WRX admission; A and C are complete and must not be repeated.

## Standing rules
- Base-BF16 only for Super VL on WRX; no tuned NVFP4, training, quantization, duplicate run, cloud/paid spend, or hardware changes. The owner's standing Tensor64 upload authorization covers data movement; it does not establish route support, write access, or GPU admission.
- WRX owns GPU admission. Corrected PCIe Event 17 is informational against machine baseline; fatal or uncorrected WHEA or driver reset stops.
- Keep both candidates eligible through approved reporting; do not freeze a shortlist. Preserve UNCLEAN and locked-eval disclosures on existing reports.
- Use rig only for coordination and launching; do not call removed zd or zagent entry points or resume work in retired flt. Verify the seat and recipient before attributed messages.
- Prior park order was checkpointed and a receipt was sent. Advisor-lead relays owner order 19 as dropping Super VL Base-BF16 unrun and unscored, with no research reopened. No direct owner message is present in this record; retain that provenance note, preserve evidence, and leave the broader goal/result unchanged.
- Incoming unknown-sender staging question is answered by the active standing upload authorization in `docs/USER_REQUIREMENTS.md` section 0: no per-upload owner approval is required. The existing Stage A manifest and 64-ID sidecar remain a proposal for this test, not a stage operation. No stage is needed for the current WRX route no-go; the qitem itself explicitly barred transfer.

## Pointers
- Goal: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt
- Super VL owner asks and verified Base-BF16: docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md; docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md
- Route assessment: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/nemotron_supervl_base_route_assessment_20261025.md
- Last WRX checkpoint: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/evidence/codex_daemon_restart_checkpoint.md
- Training log: docs/research_notes/t64-training/LOG.md
