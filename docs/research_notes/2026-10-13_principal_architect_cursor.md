# t64-training cursor
Updated: 2026-10-25 10:06 PDT (restart 78)

## Goal

Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`. Complete teacher selection under the owner-selected 80% recorded-mix BPB / 20% AA public blend, report any data-affected scores as unclean, then measure the training-step gap to the GPU ceiling and run one pre-registered single-flag screen. A and C are decided; retain D.

## Now

- Git: leased branch `agent/t64-training-selector-cursor` is rebased on `origin/main` `40dc3c84`; last committed snapshot is `9bc21bde` with the 10:06 retry update pending. `wt.py integrate` refused because `AGENTS.md` declares no `wt-check`; canonical main also has unrelated dirty `tools/cache_sentinel/README.md`. Leave canonical files untouched.
- B retains Qwen3.5-35B-A3B-Base and Gemma 4 26B-A4B base as eligible through scoring and reporting. Owner selected 80% recorded-mix DW-BPB and 20% AA v4.3.2 `PUBLIC MEASUREMENT`; score despite the missing item receipt and mark every affected result `UNCLEAN`, disclosing 178 locked-eval hits and the missing receipt.
- The pairwise win-probability form from the submitted proposal carries forward with the selected 80/20 weights: paired document/cluster-bootstrap win probability for lower DW-BPB plus pairwise AA win. Higher composite wins; ties score 0.5; do not retune after scores.
- Required staged reports remain Stage A clean 499 and Stage B final 2,499, both with Stage B full and without 79 flags (2,420 unflagged). Stage B spans five eval domains and does not label the training sources.
- t64-data confirms current manifests do not prove General, SimpleWiki, and Facts item partitions or exact intersections across training, selection, confirmation, and student lockbox. The General train and validation indexes report 178 and 4 locked-eval hits; no current Facts item inventory or separate SimpleWiki and Facts item receipts exist. This no longer blocks staged-panel scoring, but source mapping for DW-BPB is unresolved; do not fabricate it or use the five eval domains as training strata.
- Qwen's first run stopped at 09:33 PDT under the corrected-WHEA guard before aggregation; it produced no valid scores or per-document receipts. WRX last reported a Qwen-only retry running on GPU1 (PID 17004, 321 of 1575 batches at 10:05:30 PDT); rolling 15-minute corrected PCIe Event 17 count was 11 (GPU1 bus 0x02: 2; GPU2 bus 0x70: 9), with no hard/fatal WHEA, driver reset, or guard trigger. No score receipt exists.
- WRX reported corrected events rising 6 to 8 during retry (GPU1 bus 0x02: 2 to 3; GPU2 bus 0x70: 4 to 5). Owner directed WRX to ignore corrected PCIe Event 17 and proceed for this Qwen retry only, and asked WRX to propose a new goal; no Gemma or GPU0 scope was given.
- WRX says GPU0 L6/L7 profile remains queued until Qwen finishes and Gemma provenance is resolved; no GPU0 profile has started. Owner authorized scoring despite the item gap; report affected scores as `UNCLEAN`. Keep Gemma and GPU0 held pending separate owner authorization; no BIOS, clock, voltage, or reboot changes.
- Gemma remains eligible but unscored: GGUF SHA `6991c775…` is tied to HF base revision `24548b62…` and tokenizer SHA `12bac982…` in the existing receipt, with no verified conversion lineage. Exact-hash search in repository notes found no conversion sidecar; WRX confirmed it stays unscored pending provenance or owner direction.
- mac-lead has not opened a quiet window for the CPU-heavy containment scan; keep it held until the Qwen variance cause is understood and a fresh interval is explicitly opened.
- The earlier S3 micro-batch screen is a frozen-rule FAIL (1.10x throughput, D=-0.0223667 beyond ±0.0198732); no flag was promoted. D remains open for the requested 100-step profile, step-to-ceiling gap, and one profile-informed screen pre-registered before any arm. KD, caches, Nemotron smoke, and teacher-generated text remain paused pending owner words.

## Open items

| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| B-panel | Resolve the DW-BPB source mapping while reporting available panels | owner via fleet-operator / t64-data | waiting | Report Stage A/B; disclose 178 locked-eval hits and missing item receipt; keep composite and shortlist open until selector |
| B-WRX | Complete eligible scoring and resolve WHEA scope for queued work | wrx-lead | watch | Monitor Qwen retry; hold Gemma and GPU0 until separate owner authorization; preserve health and score receipts |
| B-Gemma | Resolve Gemma GGUF conversion lineage before scoring | wrx-lead / owner via fleet-operator | waiting | Find a conversion record or get direction on scoring with an unclean provenance caveat; keep Gemma eligible |
| B-shortlist | Produce the <=2 teacher shortlist and freeze the v3 manifest SHA | t64-training | blocked | Keep both eligible through complete reports; apply 80/20 blend after source mapping selector; label affected results unclean |
| integration | Land cursor and ledger commit | t64-training / zagent-lead | blocked | Resolve missing `wt-check` and canonical tracked dirt; preserve the branch and unrelated changes |
| D-profile | Measure 100-step training profile and gap to the 4090 ceiling | wrx-lead | blocked | Wait for Qwen completion, Gemma provenance, and explicit WHEA scope clearance |
| D-screen | Run one pre-registered single-flag screen at float resolution | t64-training | waiting | Use profile result to choose and register one flag and rule before any arm |
| containment | Run interim and confirming overlap scans without disturbing host workload | mac-lead / t64-codesign | blocked | Wait for Mac Lead to open a quiet interval; use exact shard list for confirmation |

## Triggers

- Owner selected 80/20 and authorized unclean scoring -> apply that weight; report Stage A/B full and unflagged panels and do not fabricate source mapping.
- When t64-data supplies item manifests and a disjointness receipt -> validate source membership, rights, lockbox exclusions, and the Stage A/B report mapping.
- When WRX sends Qwen retry receipts -> record score and health as unclean; keep composite and shortlist open until mapping selector.
- When WRX supplies Gemma conversion lineage or owner direction -> score only under the resulting authorization; when zagent-lead confirms broader WHEA scope -> resume only the specifically cleared Gemma/profile work.
- When an approved `wt-check` is declared and canonical tracked files are clean -> retry `wt.py integrate`; otherwise follow the lead's safe promotion direction without touching unrelated files.
- When the GPU profile arrives -> quantify the gap, register one screen and its rule in the ledger, then request the arm.
- When mac-lead opens a quiet interval -> coordinate the containment scan with t64-codesign.

## Standing rules

- AO-011: WRX80 activity goes through wrx-lead; Mac workload changes wait for mac-lead.
- AO-017: Route unsettled owner choices through zagent-lead; stop only the dependent item while continuing independent work.
- AO-020: Use cloud only within a recorded owner selector; this task has no cloud spend.
- AO-054 and AO-055: Python is allowed for Tensor64 training work; use Go for new general fleet tools and do not add new fleet or ops Python.
- AO-069: Check live runtime state and use proportionate evidence; do not treat peer notes as owner authorization.

## Pointers

- `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`
- decision ledger
- `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/`
- `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB_final/`
- `experiments/t64_quality/s2_verdict.py`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-091647-3046/teacher_ranking_selector_proposal.md`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/gemma_source_verification.txt`
