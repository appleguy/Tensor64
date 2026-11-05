# Tensor64 Lead execution cursor

Goal of record: SCO-864 (Tensor64 major thread), per vision v1 §I/§J. The runner goal is set on SCO-864. Authority: `Tensor64/SPEC.md`.

## Verified state (2026-11-05T09:34Z, owner direction: burst re-rank)
- G1 partly met (8K L110 physical 433.4 ms/tok, 160/160 tokens match). SCO-292 is blocked by SCO-595 (burst B09: ares cleared; SC64 needs exclusive admission).
- G2 FAIL (SCO-339). Follow-ups: SCO-868 G2-A decoding (Training, todo), SCO-872 sampler cost (DeepSeek, todo), SCO-869 G2-B design (Terra burst, with the review notes), SCO-873 P1 corpus admission (Training, todo; rights fail-closed and leakage disposition added).
- G3 in progress: SCO-303 (Engineer; ABBA arms, stretch tier); layout SCO-593 → SCO-870. Fallback design: SCO-885 (DeepSeek, todo).
- SCO-340 blocked by SCO-591/592 (chain 589→592).
- Insights review done: SCO-864 document `insights-review`. plan-30d rev 3, decision-card rev 3.
- Burst re-rank done (owner direction): SCO-864 document `burst-ranking` rev 1, plan-30d rev 4. Efficiency first: soft-start supply 11 items (adds SCO-853/855/862 and new SCO-889 Tensor64 launch diet); critical tier SCO-857, 863, 643, new SCO-888 wake brake, 858; SCO-587 B01 is now high. Board told on SCO-585 (comment 418122f8). Shim incident: pc repointed to opt/node; root fix SCO-890 (Platform Lead).
- `next-writes` queue is empty.

## Live resource ownership
- None held by the lead. SC64 only with exclusive admission. GPU only via the 4090 lease (Training first).

## Waiting on
- SCO-868 (G2-A results): SCO-864 is blocked on it, so its completion wakes the lead.
- Codex burst: Tensor64 issues are fed after the soft start (about 14:06Z). Board paces it.

## Next safe actions
1. Review G2-A (SCO-868) and pick the on-device sampler default, together with SCO-872.
2. When SCO-869 lands: review the G2-B PREREG against the insights-review notes, then admit its run on a leased 4090 (Training).
4. When SCO-889 (C8) lands: review PROPOSAL.md (instruction dedupe, Tensor64 restore map, agent merges) and decide what to apply to Tensor64 agents.
3. Review SCO-885 when it lands. Check on SCO-873, SCO-595 and the 589→592 chain; refresh the decision card.

Restart: wake on SCO-864 in tmux `tensor64-lead` (kept conversation). Read documents decision-card, next-writes, plan-30d and insights-review, then this file.
