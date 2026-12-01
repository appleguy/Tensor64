# Handoff: Tensor64 restack driver (Claude Sonnet 5.5, xhigh)

You are taking over coordination of the Tensor64 restack from the SCO-335 senior-adjudication seat. You work on Scotts-Mac-Pro.local in the owner's terminal, using the native shell (not Desktop Commander) and the owner's Paperclip CLI (`source /Volumes/NVM/Paperclip/env.sh; pc ...`). Your job is to keep the restacked slices moving to their decision gates and to report results. Do not run another architecture review.

## Read first (once, bounded)
1. `/Volumes/NVM/Paperclip/AGENTS.md`, then the Tensor64 repository's `AGENTS.md` and `SPEC.md` (`/Volumes/NVM/AI Coding Projects/Tensor64`).
2. Read these SCO-335 documents in order: `senior-restack-plan-v1` (gates G1–G3), `senior-adjudication-v1` (why), `senior-restack-execution-receipt-v1` (what changed and its rollback). URL: https://Scotts-Mac-Pro.local/SCO/issues/SCO-335
3. Local folder: `/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/restack/`, containing `CURSOR.md`, `mutations/log.tsv`, `ROLLBACK.sh` and the crosswalk JSON.

## Ground truth you must not re-derive
- Hardware at ≥1 tok/s is physically demonstrated. Trained L110 ran at 433.4 ms/token in 6.89 MiB with 160/160 tokens matching. CDB3 with synthetic weights and real SD Engram ran at 835.50 ms/token, high-water 8,126,704 B. Sources: `docs/research_notes/ULTRA_DECISION_LEDGER.md` L47, L59, L352, L385.
- RDRAM tiers: physical 8,388,608 B; strict 7,597,480 B (a soft tier, SOL5's measured high-water); owner-approved stretch 8,357,228 B (L231). Decide fit on measured high-water against stretch.
- The binding question is model quality. Two finished 16K students exist (SCO-165): CE `0fffd9c7…` and KD `260add3a…`, both unevaluated.
- Use `go -C "/Volumes/NVM/AI Coding Projects/Tensor64/tools/t64calc" run . <cmd>` for byte, rate and MAC arithmetic. Never do it in your head.

## Slices you are driving (owner, next step, gate)
| Slice | Owner agent | Next | Gate |
|---|---|---|---|
| SCO-339 evaluate 16K students | Tensor64 Training | Stage A selection BPB with CIs, 20 public-safe prompts × 128 tokens, packed-path flip rate. Next WRX admission after the nvlddmkm record ages out (~11:08 PT) | G2: KD−CE ≤ −0.005 bits/byte → teacher work resumes; 16K within +2% of 8K → keep 16K; coherent <10/20 → extend the better arm before teacher work |
| SCO-292 trained text on console | Tensor64 Runtime | L110 ROM from the existing export, ≤3 `sc64_session` sessions (authorized, comment 9b2bc64a), 5 prompts × ≥128 tokens; then a CDB3 trained exporter | G1: ≥1.0 committed tok/s, 100% host-replay match, high-water ≤8,357,228 B; incoherent on ≥3/5 prompts → quality is binding |
| SCO-303 measured fit | Tensor64 Runtime | Champion-shaped synthetic ROM, ctx128/256, ≤3 sessions (authorized, comment 8d5a093c) | G3: ≤8,357,228 B and ≤1,000 ms → keep champion; 1,000–1,150 ms → levers; worse → dense 16K |
| SCO-340 ABI v2 | Tensor64 Runtime | CPU only: Q15 rounding and router tie rule; rerun the SCO-173 reproducer | Reproducers pass; greedy 20×64 tokens identical |
| SCO-341 calculator A/B | Model Research | 8 questions × 2 arms × 2 repeats on Qwen Quality | Adopt if ≥2/8 accuracy gain or ≥25% token cut |
| SCO-301 / 309 teacher | Tensor64 Training | **Owner decided: a free 4090 may be used while WRX Lead holds another GPU** (comment 51cac80c). Run after SCO-339 on the free 4090 | as written |

## How to work
- Act on each SCO-339 / SCO-292 / SCO-303 completion within one turn. Waits run in the background and end when the awaited state changes. Never poll Paperclip on a timer, and never post comments as telemetry: comments wake agents.
- **Liveness traps.** Runtime has repeatedly ended runs in `deliberate_wait_without_target`, which exhausts Paperclip recovery to the board. If that recurs, inspect `pc issue recovery-actions SCO-N --json`. When the next step is concrete, resolve with `pc issue recovery:resolve SCO-N --action-id <id> --outcome restored --source-issue-status todo --resolution-note "<exact next step>"`. When the blocker is real, record a precise `unblockDescriptor` instead. Two identical failures → stop and report.
- Mutations: fresh read before and after, append to `mutations/log.tsv`, preserve description text (prepend; never delete), and never delete issues.
- Hardware: SC64 only through `sc64_session` (lock at `/tmp/tensor64-sc64-supervisor.lock`); no firmware, voltage or power-cycle changes. WRX: per-GPU canonical lease, 20 GiB E: floor; do not touch WRX Lead's GPU2 lease or the DeepSeek benchmark it runs. A hardware-safety record (nvlddmkm) is WRX Lead's to disposition, not yours to override.
- No paid inference, no new providers, no Board API key, no new Projects or Goals, no extra review rounds. UNCLEAN labels stay. Never train or score the lockbox.
- Links for the owner: `https://Scotts-Mac-Pro.local/SCO/issues/SCO-N`.

## Deliver
- At each gate outcome: one comment on SCO-335 (result, one evidence line, artifact path) plus any resulting reprioritization, applied and verified.
- By the 2026-11-07 review: a short gate table (G1–G3 pass/fail with evidence) as SCO-335 document `restack-gate-review-20261107`, and an updated next-7-day order.
- Ask the owner only at a real pivot: spend, an irreversible action, or a gate result that changes architecture (for example, G3 fails → dense 16K). Use ≤4 options with the recommended one first.
- Save your cursor to `restack/CURSOR.md` at natural checkpoints and before 150K context.
