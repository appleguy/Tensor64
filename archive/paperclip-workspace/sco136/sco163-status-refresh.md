## Status refresh — 2026-10-29 17:29 UTC — HOST / UNCLEAN

This read-only refresh supersedes the 16:40 host state and the earlier RunPod connection note in Section 6.

### RunPod

The 09:58Z coordination handoff reported an authenticated Composio connection and successful identity/catalog reads, but no account balance, current charges, pod list, or storage list. In this refresh, the current connection search returned `connectionId: null` and `requires_provider_setup`; the access request was rejected with HTTP 403 because the saved provider choice was not attached to this run. The account's present charges, resources, and pods therefore remain unverified. No RunPod pod, upload, or spend was recorded in the latest task evidence; this status check did not provision anything. The experiment packet remains design-only.

### LFM2.5 and Lightning student runs

The LFM2.5-8B-A1B-Base train-role target cache is complete: all 153 shard hashes match its manifest (Section 4). At 17:28:12Z, a read-only WRX snapshot showed the seed-1996 LFM2.5 distillation run live on GPU1 under SCO-165 and the paired Lightning-16K cross-entropy baseline live on GPU0 under SCO-167. Both RTX 4090s were at 100% utilization, with 24,122–24,131 MiB used of 24,564 MiB. The latest checkpoint files were modified at 17:23Z for KD and 17:26Z for CE. The progress JSONL files had stopped updating earlier (KD step 100 at 16:40Z; CE step 1,000 at 16:42Z), so current steps and ETA are not established. Neither run has a final quality result in this refresh. The GPU0 run trains the student baseline; it is not training the Lightning teacher.

Current project records show no LFM2.5-24B-A2B-Base scoring, target-cache production, or student training. The 17:28Z GPU0/1 snapshot shows only the paired 8B KD and CE jobs. The available 24B evidence is a CPU-only tokenizer comparison and candidate card; it contains no teacher quality score or training result. This status uses “both sizes” to mean the 8B-A1B and 24B-A2B Base teachers.

For Nemotron-3.5-Lightning-30B-A3B-Base, the Stage A quant comparison is complete: BF16 0.838443 bits/byte, IQ4_XS 0.843745 (+0.005302), and Q4_1 0.839730 (+0.001287). These are host teacher-scoring results on the selection panel, not a student-quality result or data-clearance finding. The current GPU0 CE run is a Lightning-16K student baseline paired with the LFM2.5 KD arm.

### Evidence, residuals, and handling

- WRX GPU/lease snapshot captured at `2026-10-29T17:28:12.1323665Z`, SHA-256 `a9679bfaa3a2381e107e59fb83d45f9a80391a32d1645566229a4ac6921f48ae`: `/Volumes/NVM/Paperclip/workspaces/tensor64/sco136/wrx-status-UNCLEAN-20261029T1727Z.json`.
- Run/checkpoint and progress-record snapshot captured at `2026-10-29T17:29:11.6358742Z`, SHA-256 `31aba1f77b6359f955fcc4a92bc272feff42afad642d2407da0f3a514c3060e2`: `/Volumes/NVM/Paperclip/workspaces/tensor64/sco136/active-training-status-UNCLEAN-20261029T1729Z.json`.
- LFM2.5-24B candidate evidence: `/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-27_lfm25_24b_a2b_candidate_card_v1.md`.
- Lightning Stage A evidence: `/Volumes/NVM/AI_Coding_Projects/Tensor64/missions/lightning-teacher-match/slices/01-teacher-quant-cache/PROGRESS.md`.
- Skills manually loaded for this refresh: `tensor64-codesign`, `t64-ml-research`, `t64-training-knowledge`, `tensor64-branch-workflow`, `n64-reference-research`, `n64-reference`, `cloud-environment-runtime`, and `paperclip` with its issue-document workflow. I read the N64 manual-loading instructions and local corpus AGENTS.md, README, and research map. No selected manual skill path failed. I did not apply console, HIL, emulator, or physical-measurement skills because this refresh performed no such work.

Keep all artifacts **UNCLEAN**. Residuals remain: 178 legacy train and 4 validation hits lack a current crosswalk; 297 train and 2 selection lexical candidates were excluded without independent disposition; semantic/near-duplicate, source-family, and SFT all-turn scans are incomplete; the Stage B sidecar/current-train containment gap remains; validation arrays are byte-identical, so no distinct-domain claim is supported. The lockbox was not trained on or scored. No clean-data claim or independent acceptance is made. This check changed no WRX process, lease, host setting, or canonical Tensor64 source file.
