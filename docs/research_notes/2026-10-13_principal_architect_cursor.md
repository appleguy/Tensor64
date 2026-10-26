# t64-training cursor
Updated: 2026-10-26 08:42 PDT (restart 16)

## Goal
Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`. Decide whether Nemotron Super VL Base-BF16 is viable as a Tensor64 teacher through one WRX-admitted, route-labeled performance and scoring set; base only.

## Now
- Shared Qwen/Nemotron scoring and p_mix report are complete; p_mix is 100%, AA weight 0%. Both candidates remain eligible, with no shortlist freeze; report remains UNCLEAN.
- UNCLEAN disclosures: missing item-level receipt proving split disjointness, 178 locked-eval hits, and unmapped General, SimpleWiki and Facts strata. Stage A 499, Stage B full 2,499, unflagged 2,420 are reported.
- Sole Nemotron Lightning retry completed finite, exit 0; preserve evidence at `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/leafpatch_retry2_20261025`. Do not duplicate it.
- Super VL Base-BF16 source is verified: HF revision 5d80455a9bf1305b898a1088f8824b02ba451c93, size 248,937,457,506 bytes, tokenizer SHA-256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299. Static inspection found a custom Transformers auto-map and monolithic expert tensors within no-split blocks; NVIDIA documents Linux with Hopper and Blackwell support. Generic HF dispatch between CPU and GPU does not prove compatibility on WRX Windows with Ada or Ampere cards; a read-only WRX runtime inventory is pending. Do not load tuned NVFP4 or stage or load the base until route, memory, and admission are proven.
- Latest WRX read-only report confirms no scorer or trainer process, no live or queued GPU run, and successful Tensor64 queue checks. A Lightning retry3 wrapper failed before model load because its output directory was absent; no score attempt started. Keep it distinct from this Super VL goal and do not duplicate it. See the training log for report evidence and hash.
- Super VL Base-BF16 is not staged on WRX. Its weights are nearly equal to free host RAM before runtime, OS and KV; neither GPU can hold it, and WRX has no validated unquantized route. Keep route, staging and admission gated; see the training log for the evidence path and hash.
- Restart checkpoint: no foreground local command or t64-training GPU job is running. WRX reports no scorer or trainer run live or queued; preserve independent agent work and servers. zagent-lead owns the approved coordinated Codex app-server restart; none has occurred yet.
- Restore identity: Herdr session `claude`, pane `wQ:pX`, thread `01a173d9-ad09-7c33-b77e-0451e65891dd`; Codex Luna xhigh; shell/files-only lane, unrestricted filesystem, approvals disabled. Native cwd `/Volumes/NVM/AI_Coding_Projects/Tensor64`; prior checkpoint `70850ec1` is integrated into canonical main.
- The current checkpoint is held in the active leased worktree; it is not yet in canonical main. Preserve the lease and its clean commit for restore and lead review.
- Preserve unrelated canonical changes: `tools/cache_sentinel/README.md`, PI probe outputs under `benchmarks/n64/pi_dom1_soak_probe` and `benchmarks/n64/pi_timing_sweep_probe`, and `experiments/teacher_transfer_v1/student_teacher_vocab_map.py`.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| T1 | Gemma score requires GGUF lineage to HF base 24548b62 unless owner directs otherwise | wrx-lead | waiting | Verify conversion lineage, then obtain fresh WRX admission |
| T5 | Run the pre-registered single-flag training screen | t64-training, wrx-lead | blocked | Owner reopens training; then fresh WRX admission |
| T6 | Controlled local trainer-vs-llm.c comparison | wrx-lead, t64-training | blocked | Owner reopens training; after pause drill and fresh WRX admission; no cloud |
| T8 | Check delivery of report-link push | fleet-operator | watch | Delivery unconfirmed; do not resend |
| T11 | Elastic-depth pause/resume drill | t64-training, wrx-lead | blocked | Owner reopens training; verify trainer source hash, then fresh admission |
| T12 | Base-only Nemotron Super VL teacher/performance tests | t64-training, wrx-lead, t64-codesign | waiting | WRX must confirm an unquantized route with memory headroom; then stage the base and get fresh admission |

## Triggers
- When the Lightning follow-up and scheduled queue checks finish, and WRX confirms an existing unquantized route with memory headroom -> stage the base, obtain fresh admission, then run one shared 64-document teacher-forced test and raw top-32-write proxy.
- While WRX route and memory feasibility, base staging, or fresh admission is pending -> read-only preflight and coordination only; no GPU run, model copy/load, training, cloud/paid work, quantization, or hardware change.
- When the owner reopens training -> run the pause/resume drill, trainer-vs-llm.c comparison and pre-registered screen serially with fresh WRX admission.
- When Gemma GGUF lineage to HF base 24548b62 is verified or the owner directs otherwise -> seek fresh WRX admission before scoring.

## Standing rules
- WRX controls GPU admission; corrected PCIe Event 17 is informational against baseline; fatal/uncorrected WHEA or driver reset stops. (Owner)
- No duplicate score run, training, cloud or paid spend, or BIOS, clock, voltage, power or reboot change without authorization. (Owner)
- Preserve UNCLEAN labels and unmapped-strata disclosures; keep both candidates eligible and do not freeze a shortlist early. (Owner)
- Nemotron Super VL testing is base-only on WRX; never compare speed across runtime routes. (Owner)

## Pointers
- Active goal: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-training.txt`
- Combined score report: `docs/research_notes/2026-10-26_teacher_comparison_pmix_qwen_nemotron_v1.md`
- Decision ledger: `docs/research_notes/ULTRA_DECISION_LEDGER.md`
- Super VL owner asks and base verification: `docs/research_notes/2026-10-25_codesign_owner_asks_exact_v1.md`; `docs/research_notes/2026-10-25_owner_mentioned_teacher_candidates_v1.md`
- Score evidence: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence`
- Training log: `docs/research_notes/t64-training/LOG.md`
