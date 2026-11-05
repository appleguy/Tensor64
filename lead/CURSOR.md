# Tensor64 Lead execution cursor

Goal of record: SCO-864 (Tensor64 major thread), per vision v1 §I/§J. The runner goal is set on SCO-864 (revision 1). Authority: `Tensor64/SPEC.md`.

## Verified state (2026-11-05T07:37Z)
- G1 partly met (8K L110 physical 433.4 ms/tok, 160/160 tokens match). The P1 L110 path is policy-cleared by the owner exemption (zagent c2e74967); the run package is burst SCO-595.
- G2 **FAIL** (SCO-339 done): KD−CE −0.000753 BPB; coherence 0/20; repetition 16–20/20. Teacher work (SCO-301/309/295/414) is in backlog.
- G3 in progress: SCO-303 (Engineer, run 17d72987), layout via burst SCO-593.
- SCO-340 blocked by SCO-591 and SCO-592 (ABI chain 589→590→591→592). SCO-292 blocked by SCO-595.
- All 43 formerly private non-terminal Tensor64 issues are open (owner-approved). Rollback snapshot: `/Volumes/NVM/AI_Agent_Runtime/tmp/sco864/visibility-before.json`.

## Live resource ownership
- None held by the lead. SC64 only with exclusive admission. GPU only via the 4090 lease (Training first).

## Blockers
- Per-run cross-issue write cap (20). Remaining writes are queued in the SCO-864 document `next-writes`.

## Next safe actions
1. Apply `next-writes` A, B and C (single-step PATCHes; about 13 writes).
2. Refresh the `decision-card` document; post the SCO-585 burst note to Board.
3. Take the next workable Tensor64 issue by priority (queue-drive).

Restart: wake on SCO-864 in tmux `tensor64-lead` (kept conversation). Read documents decision-card, next-writes and plan-30d, then this file.
