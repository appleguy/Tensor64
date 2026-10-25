# t64-training cursor
Updated: 2026-10-25 11:54 PDT (restart 1)

## Goal

Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`. Complete the owner-selected Qwen and Gemma comparison and the profile-informed Outcome D screen; preserve UNCLEAN disclosures and keep both teacher candidates eligible until scoring and reporting are complete.

## Now

- Qwen 35B A3B Base Q4_K_M completed on WRX80 GPU1, RTX 4090, at 11:39:02 PDT; exit 0, finite, retries=0, with no nonfinite, guard stop, fatal or uncorrected WHEA, or driver reset.
- Measured BPB: Stage A clean has 499 docs and 2,588,362 bytes; BPB 0.839243058963. Stage B full has 2,499 docs and 8,661,677 bytes; BPB 0.818059832311. Stage B unflagged has 2,420 docs and 8,290,724 bytes; BPB 0.818206050628.
- All Qwen panels are UNCLEAN because the item-level training-evaluation disjointness receipt is missing; disclose 178 locked-eval hits. GGUF metadata says Base but Q4_K_M conversion lineage is not fully pinned. Run manifest SHA-256: `52055134e36008433f7c644928c8deecd055b3a8bdec7d2b43bb90fb297ccf75`; detailed domain rows and artifact hashes are in the Qwen report.
- Gemma remains eligible but unscored until its GGUF lineage to HF base `24548b62` is verified. No paired composite, shortlist, or manifest freeze yet.
- Owner method: Composite = 80 percent p_mix + 20 percent p_AA; p_mix is paired source-cluster and document bootstrap win probability on five-domain raw-byte DW-BPB; p_AA is AA v4.3.2 PUBLIC MEASUREMENT. Keep General, SimpleWiki, and Facts unmapped; claim no crosswalk.
- Profile run1 failed before training (rc=1; nonempty save directory; zero steps, trace, or GPU residency). Corrected GPU0 run2 started 11:46:24 PDT: launcher 111768, trainer PIDs 115924 and 118536, 100 steps, profile step 20. The step-20 trace is captured; training remained live and finite through logged step 50. Await final receipt.
- WRX run2 profile is the only GPU work; do not overlap. After it exits, get the shard hash list, then queue the controlled local trainer comparison through wrx-lead; no cloud spend.
- Corrected PCIe Event 17 is machine baseline; use baseline-plus-delta, do not block on it alone. Fatal or uncorrected WHEA or driver reset stops. Keep host/GPU admission gates.
- Stage A/B manifests and sidecar checksums are verified. Stage B uses `matched >= 80` for 79 flagged IDs; the unflagged panel contains 2,420 docs.
- Public benchmark containment is INTERIM for the Q16 head-screen mix; rerun after final shard list. MMLU, WinoGrande and BoolQ are NOT SCANNED. Evidence is in `docs/research_notes/2026-10-25_public_set_containment_q16_mix_v1.md`.
- Goal replacement was scheduled for this Codex lane but `zd goal status` still returned the prior objective; verify delivery when the pane becomes idle. Fleet-operator says landscape push requests were already sent twice and Qwen report push was requested now; delivery is unconfirmed, and no further request should be sent.
- Preserve unrelated canonical dirt: cache-sentinel README, PI probe builds and ROMs, cursor rewrite prompt, and vocab-map script. Continue editing only in the leased worktree and integrate only owned paths.

## Open items

| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Verify Gemma GGUF lineage to HF base `24548b62`, then score it under the approved panels | wrx-lead | waiting | Resume only after a conversion receipt or manifest proves source lineage |
| T2 | Compute paired bootstrap and the owner-weighted composite without dropping UNCLEAN disclosure | t64-training | waiting | Requires valid Gemma results; no early shortlist |
| T3 | Freeze v3 manifest and ledger SHA after required panel reporting | t64-training | waiting | Complete scoring and reporting first; retain unmapped-strata and 178-hit notes |
| T4 | Finish the admitted GPU0 profile and quantify step time against GPU ceiling | wrx-lead | open | Verify run2 finite status, WHEA, trace, and throughput receipt after exit |
| T5 | Pre-register one profile-informed single-flag screen with float-resolution rule | t64-training | waiting | Set flag, arms, and decision rule after profile analysis, before run |
| T6 | Run controlled local trainer comparison on 4090 and 3090 without overlap | wrx-lead | waiting | After profile and shard hash list, with WRX host/GPU admission |
| T7 | Verify delivery of replacement active goal | t64-training | waiting | Recheck `zd goal status t64-training` after pane becomes idle |
| T8 | Track delivery of requested report-link push notifications | fleet-operator | watch | Landscape and Qwen report pushes were requested; delivery unconfirmed; do not resend |
| T9 | Re-run public benchmark containment against final training shard list | t64-codesign | waiting | Start after shard list is frozen; preserve current scan as interim |
| T10 | Open Mac CPU containment scan quiet window | mac-lead | blocked | Remain idle until mac-lead explicitly opens a quiet window |

## Triggers

- When WRX reports run2 exit -> verify finite values, WHEA and reset guards, trace, and throughput denominator; quantify the step-time gap.
- When profile and shard list are available -> pre-register the single-flag screen and decision rule before running it.
- When Gemma lineage is verified -> resume its scoring and produce paired results and composite; preserve UNCLEAN labels.
- When all required panels are reported -> freeze the v3 manifest and ledger its SHA.
- When this pane becomes idle -> verify goal replacement; wait for push-delivery status without resending.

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
