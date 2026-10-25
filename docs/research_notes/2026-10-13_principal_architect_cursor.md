# t64-training cursor
Updated: 2026-10-25 10:40 PDT (restart 78)

## Goal

Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`. Complete teacher selection under the owner-selected 80% recorded-mix BPB / 20% AA public blend, report any data-affected scores as unclean, then measure the training-step gap to the GPU ceiling and run one pre-registered single-flag screen. A and C are decided; retain D.

## Now

- Git: origin includes the report and prior t64-training status; this latest cursor snapshot is locally integrated and not pushed. Preserve unrelated dirty files, PI artifacts, and vocab-map work.
- B retains Qwen3.5-35B-A3B-Base and Gemma 4 26B-A4B base as eligible; owner selected a five-domain recorded-mix 80/20 composite, requires unmapped strata listed and composite `UNCLEAN`, and says score despite the item-receipt gap with 178 locked-eval hits disclosed. Do not freeze.
- Apply the 80% five-domain BPB / 20% AA v4.3.2 `PUBLIC MEASUREMENT` pairwise win-probability form. For each exact panel, domain BPB is weighted by that panel's observed raw-byte shares; preserve domain-level results and bootstrap paired documents/clusters. Higher composite wins; ties score 0.5; do not retune after scores.
- Required staged reports remain Stage A clean 499 and Stage B final 2,499, both with Stage B full and without 79 flags (2,420 unflagged). Stage B spans five eval domains and does not label the training sources.
- t64-data confirms current manifests do not prove General, SimpleWiki, and Facts item partitions or exact intersections across training, selection, confirmation, and student lockbox. The General train and validation indexes report 178 and 4 locked-eval hits; no current Facts item inventory or separate SimpleWiki and Facts item receipts exist. Owner selected the five available eval domains for the panel mix; list General/SimpleWiki/Facts as unmapped training strata and do not claim domain-to-stratum mapping.
- Qwen's first run stopped at 09:33 PDT under the corrected-WHEA guard before aggregation; it produced no valid scores or per-document receipts. WRX last reported a Qwen-only retry on GPU1 (scorer PID 17004, supervisor PID 33452, 691/1575 batches at 10:30 PDT); rolling 15-minute corrected PCIe Event 17 count was 9 (GPU1 bus 0x02: 2; GPU2 bus 0x70: 7), with no hard/fatal WHEA, driver reset, or guard trigger. GPU0 (4090) was idle at 0 MiB, while GPU2 (3090) hosted the existing GLM service at 21,053 MiB; the L6/L7 trace remains held until Qwen exits cleanly. A read-only two-hour audit counted 66 events, all corrected PCIe Event 17 on those buses and no other System WHEA IDs. No score receipt exists; aggregation is automatic on clean exit.
- WRX reported corrected events rising 6 to 8 during retry (GPU1 bus 0x02: 2 to 3; GPU2 bus 0x70: 4 to 5). Owner directed WRX to ignore corrected PCIe Event 17 and proceed for this Qwen retry only, and asked WRX to propose a new goal; no Gemma or GPU0 scope was given.
- WRX says GPU0 L6/L7 profile remains queued until Qwen finishes and Gemma provenance is resolved; no GPU0 profile has started. Owner says Qwen may proceed, but Gemma is held pending verified lineage to HF base revision `24548b62`; GPU0 remains held for explicit WHEA scope clearance. No BIOS, clock, voltage, or reboot changes.
- Gemma remains eligible but unscored: GGUF SHA `6991c775…` is tied to HF base revision `24548b62…` and tokenizer SHA `12bac982…` in the existing receipt, with no verified conversion lineage. Exact-hash search in repository notes found no conversion sidecar; WRX confirmed it stays unscored pending provenance or owner direction.
- mac-lead corrected its 10:28 report: PID 2394's containment decode is not ours, and an early release notice had already been sent after the 10:20 preflight failed, so there was no active hold violation. Host load was 29.99 with about 100% CPU busy; no quiet interval is open and A/A remains closed. Do not add heavy CPU work until mac-lead explicitly opens a quiet interval.
- The earlier S3 micro-batch screen is a frozen-rule FAIL (1.10x throughput, D=-0.0223667 beyond ±0.0198732); no flag was promoted. D remains open for the requested 100-step profile, step-to-ceiling gap, and one profile-informed screen pre-registered before any arm. KD, caches, Nemotron smoke, and teacher-generated text remain paused pending owner words.

## Open items

| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| B-panel | Report the owner-selected five-domain composite | t64-training | watch | Score Stage A/B and label composite `UNCLEAN`; disclose 178 locked-eval hits/missing receipt and list General/SimpleWiki/Facts as unmapped strata |
| B-WRX | Complete eligible scoring and resolve WHEA scope for queued work | wrx-lead | watch | Monitor Qwen retry; hold Gemma and GPU0 until separate owner authorization; preserve health and score receipts |
| B-Gemma | Resolve Gemma GGUF conversion lineage before scoring | wrx-lead / owner via fleet-operator | waiting | Find a conversion record or get direction on scoring with an unclean provenance caveat; keep Gemma eligible |
| B-shortlist | Produce the <=2 teacher shortlist and freeze the v3 manifest SHA | t64-training | blocked | Keep both eligible through complete reports; apply owner-selected five-domain 80/20 blend; do not freeze early |
| D-profile | Measure 100-step training profile and gap to the 4090 ceiling | wrx-lead | blocked | Wait for Qwen completion, Gemma provenance, and explicit WHEA scope clearance |
| D-screen | Run one pre-registered single-flag screen at float resolution | t64-training | waiting | Use profile result to choose and register one flag and rule before any arm |
| containment | Run interim and confirming overlap scans without disturbing host workload | mac-lead / t64-codesign | blocked | Wait for Mac Lead to open a quiet interval; use exact shard list for confirmation |
| trainer report / benchmark | Synthesize candidate landscape and public suites; prepare controlled 4090/3090 comparison | t64-training / wrx-lead | report available / notification queued / benchmark queued | Report: `docs/research_notes/2026-10-25_trainer_model_landscape_and_base_checkpoints_v1.md`; fleet-operator accepted the push-notification request, delivery unconfirmed. WRX was asked to queue the controlled benchmark after active work and admit a safe slot; do not start without admission |
| Codex goal target | Align the active goal to the owner-selected five-domain scoring method | t64-training / zagent-lead | scheduled | Lead confirmed `t64-training` is this Codex lane at `wQ:pX` (thread `01a173d9-ad09-7c33-b77e-0451e65891dd`). Replaced the goal file with the 80/20 method; `zd goal replace` is queued because the lane is working. Verify `zd goal status` after helper delivery |

## Triggers

- Owner selected the five-domain recorded-mix 80/20 composite -> score Stage A/B full and unflagged panels, label composite `UNCLEAN`, disclose 178 hits/missing receipt, list unmapped General/SimpleWiki/Facts, and keep both candidates eligible.
- When t64-data supplies item manifests and a disjointness receipt -> validate source membership, rights, lockbox exclusions, and the Stage A/B report mapping.
- When WRX sends Qwen retry receipts -> record score and health as unclean; keep composite and shortlist open until all reporting is complete.
- When WRX supplies Gemma conversion lineage or owner direction -> score only under the resulting authorization; when zagent-lead confirms broader WHEA scope -> resume only the specifically cleared Gemma/profile work.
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
- `/Volumes/NVM/AI_Archive/worktree-rescue/Tensor64/20261025/agent-t64-training-selector-cursor`
