# t64-training cursor
Updated: 2026-10-25 12:31 PDT (restart 3)

## Goal

Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`. Complete the owner-selected Qwen and Gemma comparison and the profile-informed Outcome D screen; preserve UNCLEAN disclosures and keep both teacher candidates eligible until scoring and reporting are complete.

## Now

- Qwen 35B A3B Base Q4_K_M completed on WRX80 GPU1, RTX 4090, at 11:39:02 PDT; exit 0, finite, retries=0, with no nonfinite, guard stop, fatal or uncorrected WHEA, or driver reset.
- Measured BPB: Stage A clean has 499 docs and 2,588,362 bytes; BPB 0.839243058963. Stage B full has 2,499 docs and 8,661,677 bytes; BPB 0.818059832311. Stage B unflagged has 2,420 docs and 8,290,724 bytes; BPB 0.818206050628.
- All Qwen panels are UNCLEAN because the item-level training-evaluation disjointness receipt is missing; disclose 178 locked-eval hits. GGUF metadata says Base but Q4_K_M conversion lineage is not fully pinned. Run manifest SHA-256: `52055134e36008433f7c644928c8deecd055b3a8bdec7d2b43bb90fb297ccf75`; detailed domain rows and artifact hashes are in the Qwen report.
- Gemma remains eligible but unscored until its GGUF lineage to HF base `24548b62` is verified. No paired composite, shortlist, or manifest freeze yet.
- Owner method: Composite = 80 percent p_mix + 20 percent p_AA; p_mix is paired source-cluster and document bootstrap win probability on five-domain raw-byte DW-BPB; p_AA is AA v4.3.2 PUBLIC MEASUREMENT. Keep General, SimpleWiki, and Facts unmapped; claim no crosswalk.
- GPU0 run2 profile completed 100 steps at 11:50:44 PDT, exit 0, nonfinite=0, 13,107,200 tokens, final loss 6.3731, 79,269 logged tok/s, 8.65 GB peak. Step20 trace was 5.9115 s wall / 2.5013 s CUDA kernels / 42.31% kernel-active; the 57.69% outside-kernel share gives a mathematical 2.36x gap-elimination bound for this instrumented warmup step, not a roofline or speedup forecast. Full receipt and interpretation are in the Qwen report.
- Final G2 shard inventory is available: 21 outputs match their manifests and the 86 GB general.bin content hash was computed. Inventory SHA-256 is `7c4be057793489fec3a1a536290030107621358c41d6b82c71ddd060029deb35`.
- Before GPU work, pre-registered a three-run 200-step compact 8K-anchor GPU0 pause/resume drill in `2026-10-25_trial_pause_resume_plan_v1.md` §5.1. After codesign's recommendation, superseded the flat-depth vector before launch with elastic depth 1-2 over two max loops to test Python RNG restore. WRX's preflight found the specified E: script path missing and its old profile scratch copy hash mismatching canonical main; drill is held until WRX finds source at commit 2dfcf999 / SHA bc9376a6… and recovers the profile Python executable. No t64-training GPU job started. Latest WRX report (12:16): no trainer/scorer; GPU0 free; GPU1 idle except desktop display; GLM resident idle on GPU2; Event17 corrected-only in the last 30m; no fatal/uncorrected WHEA or reset. Exact resume point: verify script path/hash and run2 Python identity, then after WRX admits, start U1 in `F:\z-tmp\s1\pause_resume_gpu0_20261025\U1\save`; U2/P/P-resume paths and argv remain in §5.1. No checkpoint exists because the drill has not started. Queue afterward: local trainer-vs-llm.c if source is available, then the pre-registered screen, never overlapping. Final mix is not frozen, so containment rerun stays held pending final manifest and Mac-readable text/token-shard path.
- Profile-informed `--moe-fast compact` single-flag CE screen is pre-registered in the ledger with float `elapsed_s` throughput, 1.05x gate and frozen loss/finite/memory/WHEA rules; keep it queued until after the pause drill and trainer-vs-llm.c comparison or WRX confirms llm.c cannot be built locally under existing selectors.
- Corrected PCIe Event 17 is machine baseline; use baseline-plus-delta, do not block on it alone. Fatal or uncorrected WHEA or driver reset stops. Keep host/GPU admission gates.
- Stage A/B manifests and sidecar checksums are verified. Stage B uses `matched >= 80` for 79 flagged IDs; the unflagged panel contains 2,420 docs.
- Public benchmark containment is INTERIM for the Q16 head-screen mix; rerun after final shard list. MMLU, WinoGrande and BoolQ are NOT SCANNED. Evidence is in `docs/research_notes/2026-10-25_public_set_containment_q16_mix_v1.md`.
- Goal file was rewritten to the latest selector and drill state; `zd goal replace` PID 36488 is pending for this Codex pane and immediate status still returned the prior objective. Verify delivery after the owner pause lifts and the pane becomes idle. Fleet-operator says landscape push requests were already sent twice and Qwen report push was requested; delivery is unconfirmed, and no further request should be sent.
- Preserve unrelated canonical dirt: cache-sentinel README, PI probe builds and ROMs, cursor rewrite prompt, and vocab-map script. Continue editing only in the leased worktree and integrate only owned paths.

## Open items

| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Verify Gemma GGUF lineage to HF base `24548b62`, then score it under the approved panels | wrx-lead | waiting | Resume only after a conversion receipt or manifest proves source lineage |
| T2 | Compute paired bootstrap and the owner-weighted composite without dropping UNCLEAN disclosure | t64-training | waiting | Requires valid Gemma results; no early shortlist |
| T3 | Freeze v3 manifest and ledger SHA after required panel reporting | t64-training | waiting | Complete scoring and reporting first; retain unmapped-strata and 178-hit notes |
| T4 | Finish GPU0 profile, trace analysis, and shard inventory | wrx-lead | done | Receipt, float throughput denominator, trace interpretation, and shard hashes recorded |
| T5 | Pre-register one profile-informed single-flag screen with float-resolution rule | t64-training | done | `--moe-fast compact` screen and fixed gates ledgered before run |
| T6 | Run controlled local trainer comparison on 4090 and 3090 without overlap | wrx-lead | waiting | After pause drill; inventory found no pinned llm.c checkout/build |
| T11 | Three-run GPU pause/resume drill | t64-training / wrx-lead | blocked | After the owner reopens work, WRX must verify source at commit 2dfcf999 / expected file SHA, recover run2 Python executable, and admit GPU0; then start at U1 in §5.1; no checkpoint exists |
| T7 | Verify delivery of replacement active goal | t64-training | waiting | After the owner reopens work and the pane becomes idle, recheck `zd goal status t64-training` |
| T8 | Track delivery of requested report-link push notifications | fleet-operator | watch | Landscape and Qwen report pushes were requested; delivery unconfirmed; do not resend |
| T9 | Re-run public benchmark containment against final training shard list | t64-codesign | waiting | Start after shard list is frozen; preserve current scan as interim |
| T10 | Open Mac CPU containment scan quiet window | mac-lead | blocked | Remain idle until mac-lead explicitly opens a quiet window |

## Triggers

- After the owner reopens work, when WRX verifies source/Python identity and admits GPU0 -> run U1, U2, P and P-resume serially; preserve save and pause receipts.
- When pause drill completes -> use WRX's local trainer-vs-llm.c inventory to determine whether the comparison can proceed without staging/cloud spend.
- After the comparison or a local-availability blocker -> run the already pre-registered single-flag screen with no overlap.
- When Gemma lineage is verified -> resume its scoring and produce paired results and composite; preserve UNCLEAN labels.
- When all required panels are reported -> freeze the v3 manifest and ledger its SHA.
- After the owner reopens work and this pane becomes idle -> verify goal replacement; wait for push-delivery status without resending.

## Clean pause (owner request via zagent-lead, 2026-10-25 12:18 PDT; current)

- No active t64-training job to checkpoint or resume. GPU pause drill not started; no checkpoint exists. zagent-lead clarified at 12:31 that the 12:18 owner clean-pause request is the latest owner instruction and remains in force. The earlier reported “Keep working while gated” direction is superseded; do not start new work until the owner reopens it after coordination review.
- Latest WRX snapshot (12:16, before pause): no trainer/scorer; GPU0 idle; GPU1 idle except display processes; GLM resident but idle on GPU2; corrected Event17 only, no fatal/uncorrected WHEA or driver reset. No t64-training tape/ZFS job. No new GPU job was launched after that snapshot.
- No drill checkpoint exists because the drill never started. Resume at U1 path `F:\z-tmp\s1\pause_resume_gpu0_20261025\U1\save` only after the owner reopens work, WRX verifies a checkout at commit `2dfcf999` with source SHA `bc9376a69b642ea9a399f6b453186aced84fb04abe2977c8e414d30346919744`, recovers the exact run2 Python executable, and admits GPU0. Do not use the missing `E:\Tensor64\...` path or mismatched scratch copy; U2/P/P-resume arguments remain in trial plan §5.1.
- Goal replacement PID 36488 remains pending. Local commits are `901df2fe`, `a1aa3834`, `35485011`, `66d3e6b1`, and `8aacf0f2` on main; no push. Unrelated canonical dirt remains intact.

## Earlier continuation instruction (superseded by the 12:18 owner pause)

- An earlier owner message reiterated the 80/20 five-domain composite, unclean-data disclosures, Gemma lineage hold, corrected Event17 baseline, and said “Keep working while gated; read the cursor at restart.” zagent-lead clarified at 12:31 that this earlier instruction does not override the later 12:18 clean-pause request.
- A bounded read-only search request for trainer commit `2dfcf999`/file SHA `bc9376a6…` and the run2 Python path is pending with WRX, but do not follow up or act on it until the owner reopens work. No trainer/GPU launch is active or authorized during the pause.

## Standing rules

- Use owner-selected five-domain raw-byte DW-BPB and AA v4.3.2 PUBLIC MEASUREMENT at 80 percent mix and 20 percent AA; do not substitute mappings or weights (AO-004).
- Keep General, SimpleWiki, and Facts unmapped; disclose missing item receipt and 178 locked-eval hits on affected results (AO-004).
- Keep both teacher candidates eligible and do not freeze a shortlist before scoring and reporting completion (AO-017).
- Route WRX80 jobs through wrx-lead, prevent overlap, and use baseline-plus-delta WHEA monitoring (AO-011).
- Do not change BIOS, clocks, voltage, or reboot; no cloud spend beyond recorded selectors (AO-020).
- Preserve unrelated files and commit only owned paths from the leased worktree (AO-014).

## Pointers

- Goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`
- Qwen panel report: `docs/research_notes/2026-10-25_teacher_score_qwen_owner_retry_v1.md`
- Trainer landscape report: `docs/research_notes/2026-10-25_trainer_model_landscape_and_base_checkpoints_v1.md`
- Decision ledger: `docs/research_notes/ULTRA_DECISION_LEDGER.md`
- Development log: `docs/research_notes/t64-training/LOG.md`
- Scoring evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/`
- Selector proposal and result receipt: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-091647-3046/`
- RunPod skill: `.agents/skills/runpod-community-pods`
