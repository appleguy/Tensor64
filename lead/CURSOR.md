# Tensor64 Lead execution cursor

Goal of record: SCO-864 (Tensor64 major thread), per vision v1 §I/§J. The runner goal is set on SCO-864. Authority: `Tensor64/SPEC.md`.

## Verified state (2026-11-05T07:46Z, run c604bddf)
- G1 partly met (8K L110 physical 433.4 ms/tok, 160/160 tokens match). SCO-292 is blocked by SCO-595 (burst B09, now ares-cleared; SC64 needs exclusive admission).
- G2 FAIL (SCO-339). Follow-ups: SCO-868 G2-A decoding (Training, todo), SCO-872 sampler cost (DeepSeek, todo), SCO-869 G2-B design (Terra burst), SCO-873 P1 corpus admission (Training, todo). SCO-302 is blocked by SCO-869.
- G3 in progress: SCO-303 (Engineer); layout SCO-593 → SCO-870 checker.
- SCO-340 blocked by SCO-591/592 (chain 589→592); Board asked to release it early.
- r128/r192 prereg frozen (`c49364bd`), sequenced behind G2-B.
- `next-writes` queue is empty.

## Live resource ownership
- None held by the lead. SC64 only with exclusive admission. GPU only via the 4090 lease (Training first).

## Waiting on
- SCO-868 (G2-A results): SCO-864 is blocked on it, so its completion wakes the lead.
- The Codex burst opens 10:06Z for SCO-869/871 (Board paces it).

## Next safe actions
1. Review G2-A (SCO-868) and pick the on-device sampler default, together with SCO-872.
2. When SCO-869 lands: review the G2-B PREREG (exposure-matched control, EOS gates) and admit its run on a leased 4090 (Training).
3. Check on SCO-873 (P1), SCO-595, and the 589→592 chain; refresh the decision card.

Restart: wake on SCO-864 in tmux `tensor64-lead` (kept conversation). Read documents decision-card, next-writes and plan-30d, then this file.
