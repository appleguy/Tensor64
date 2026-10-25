# t64-training cursor
Updated: 2026-10-25 11:04 PDT | Agent: Codex Luna xhigh | Status: ongoing; goal replace/resume queued, WRX work active

## Objective and authority
Complete owner-approved teacher comparison and one profile-informed single-flag screen; keep A/C decisions ledgered. Repo AGENTS.md, current decision ledger and owner selectors govern. Read this cursor at restart.

## Current selector
Owner clarification via fleet-operator, relayed by zagent-lead at 10:55 PDT: “corrected PCIe Event 17 is the machine baseline; no work should block on it, including the trainer comparison and overclock ladder. Use baseline-plus-delta monitoring; fatal or uncorrected WHEA still stops. This clears the separate Event 17 scope hold, but keep host/GPU admission and t64-training window gates. Blend reaffirmed: 80% recorded-mix DW-BPB / 20% AA v4.3.2 PUBLIC MEASUREMENT; 0% was clipped text, not a selector change.”
Disposition: use 80/20; corrected Event 17 count alone is not a stop condition; fatal/uncorrected WHEA remains a stop. Preserve host/GPU admission and run-window gates.

## Now
- Git snapshot at refresh: canonical main/origin a75fbe83; this update is in leased worktree agent/t64-training-event17-selector, based on that SHA. Canonical has unrelated dirty README, PI probe outputs, cursor rewrite prompt, and vocab-map work; leave them untouched.
- WRX last reported Qwen Base Q4_K_M on GPU1 at 1011/1575, 10:54 PDT; corrected Event 17 was 12/15m vs baseline 6, with no fatal/uncorrected event, driver reset, nonfinite/retry signal, or scorer guard stop. At that sample GPU0 was idle and GPU2 hosted GLM. Treat as last reported, not live. No score receipt yet.
- Keep Qwen scoring under baseline-plus-delta monitoring. GPU0 L6/L7 100-step profile follows Qwen and the WRX queue/window admission; no separate Event 17 count clearance is needed. WRX order for the requested local trainer/llm.c comparison remains Qwen -> profile -> shard hashes -> comparison, without overlap.
- Gemma remains eligible but unscored until GGUF conversion lineage to HF base 24548b62 is verified. Both teachers remain eligible until scoring/reporting completes; no early shortlist freeze.
- Score panels despite the item-level receipt/disjointness gap; mark affected scores and composite UNCLEAN; disclose missing receipt and 178 locked-eval hits. Report Stage A clean (499), Stage B full (2,499), and Stage B unflagged (2,420). Stage B covers web-edu, books, QA, science, and recent encyclopedic domains. List General, SimpleWiki, and Facts as unmapped training strata; claim no crosswalk.
- Freeze v3 manifest and ledger its SHA only after the owner-required panel reporting. Baseline student is fresh CE-only.
- Preliminary raw-byte panel weights (manifest byte totals; not score results): Stage A total 2,588,362 bytes: web-edu 429,792; books 790,463; QA 287,759; science 513,949; recent encyclopedic 566,399. Stage B full total 8,661,677 bytes: web-edu 1,780,902; books 2,254,723; QA 1,545,257; science 1,486,297; recent encyclopedic 1,594,498. Stage B unflagged needs the exact 79-ID sidecar and recomputed byte totals.
- The existing proposal records AA v4.3.2 PUBLIC MEASUREMENT as Qwen reasoning 19* vs Gemma reasoning 17* (estimated assistant variants, not exact Base scores); under the selected pairwise rule this yields the public component 1 for Qwen and 0 for Gemma.
- Outcome D remains open: quantify step-to-4090-ceiling gap from profile, then pre-register one single-flag screen and float-resolution rule before any arm. Earlier S3 is terminal FAIL (1.10x throughput; D=-0.0223667 beyond ±0.0198732); no promotion.
- Trainer landscape/open-benchmark report is available at docs/research_notes/2026-10-25_trainer_model_landscape_and_base_checkpoints_v1.md; fleet-operator accepted push notification, delivery unconfirmed. Comparison is local/no-cloud, queued through wrx-lead after admission.
- Gemma provenance, LFM/OLMo local file absence, and the exact training-item receipt remain open. t64-data found no crosswalk or item-level disjointness proof. Mac heavy containment scan remains held until mac-lead opens a quiet interval; PID 2394 is not ours.
- No BIOS, clocks, voltage, or reboot changes initiated. Event 17 no longer blocks the overclock ladder, but this lane does not bypass existing hardware/operator requirements. KD, cache, and Nemotron smoke remain paused.

## Open items and triggers
| Item | State | Next action |
|---|---|---|
| Qwen score | WRX active, last 1011/1575 | Await clean completion and health/score receipts; label data gap UNCLEAN |
| Gemma | Waiting on lineage | Verify conversion receipt to base 24548b62; then score only under resulting provenance |
| Stage A/B blend | Waiting on Qwen and Gemma disposition | Apply 80/20 to the five documented domains, retain domain rows, publish all panels/unclean disclosures |
| Manifest freeze/shortlist | Not ready | Freeze SHA and choose at most two only after required reporting |
| GPU profile | Queued behind Qwen | Respect host/GPU admission and t64-training window; Event 17 count is baseline-only |
| Single-flag screen | Waiting on profile | Pre-register one flag, comparison and float-resolution rule before running |
| Local trainer benchmark | Queued; no cloud | After profile and shard hashes, admit one controlled WRX comparison with no overlap |
| Mac containment scan | Held | Resume only when mac-lead explicitly opens a quiet interval |
| Goal state | Replace and resume scheduled | Verify zd goal status t64-training after pending helper applies |

## Standing controls
- WRX80 operations through wrx-lead; preserve the queue and host admission.
- Monitor corrected PCIe Event 17 against machine baseline; fatal/uncorrected WHEA stops.
- Cloud only within recorded selectors; this comparison has no cloud spend. Do not touch owner account, funds, or keys.
- No BIOS/clocks/voltage/reboots; teacher GPU work is scoring only.
- Continue unblocked work without running competing GPU jobs.

## Pointers
Decision ledger; docs/research_notes/t64-training/LOG.md; Stage A/B manifests; teacher score evidence under /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/; task result /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-091647-3046/result.json.
