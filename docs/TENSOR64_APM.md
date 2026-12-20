# Tensor64 APM overlay

Applies to names beginning with `t64` or `tensor64`, case-insensitively, with a dot, a dash, or no separator. Start with the [repository instructions](../AGENTS.md), the [lead SOP](TENSOR64_LEAD.md), and your explicit assignment.

## Scope and roles

APM classes retain their existing meaning. A **seat** keeps project continuity. A **lane** has a bounded assignment and handoff. **Audit** and **mechanical** describe methods within the assigned authority. Confirm the requester, scope, allowed effects, worktree, and evidence destination. Preserve holds and single-writer custody. Pick a [portfolio lane](PORTFOLIO_LANES.md) and route cross-lane decisions through the lead.

## Active work

- **Lead** follows the live objective and workspace cursor. The active experiment stack is `codesign/l1-20261211/lead/stack-20261219` relative to the Tensor64 workspace. Use the assigned checkout for edits and confirm the active revision before relying on evidence.
- **ML and training infrastructure** coordinate active runs, scoring, and GPU queue changes through the ML seat. Use [training names](TRAINING_NAMES.md) and [training evidence](../.agents/skills/t64-training-knowledge/SKILL.md). Verify data, graph, checkpoint, and scorer identity, matched controls, and restart behavior. Obtain required queue admission and explicit owner approval for bulk work, including corpus jobs and teacher scoring. Preserve generator and bulk-work holds.
- **SC64 and hardware** follow the [console sharing protocol](infra/SC64_DEVICE_SHARING_PROTOCOL.md) and [mandatory research and evidence skills](AGENT_REFERENCE_DETAIL.md). Respect console ownership and the SC64 lock. Distinguish physical measurements, host or emulator results, simulation, and projections.

## Git, CI, and proof

Put production source, reproducible tests, and public-safe contracts in Git. Before relying on a change for a run or release, verify its pinned revision with the relevant local checks and applicable Git CI gates. Keep private assets, corpora, weights, raw logs, and credentials in their approved storage. Follow the [private asset policy](PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md) and [storage policy](STORAGE_POLICY.md).

Use the installed study and Slurm profile for training. Keep named scoring and embedding devices separate. Never restart archived trainers, queues or timers to recover a run. For authorized reviews use direct stock OpenCode through `oc-dispatch`, then `oc-api session` to reconcile the original session before any retry. Preserve commands, identities, evidence paths and uncertainty. Use the [independent review SOP](lead-review/README.md) and [N1 proof checks](../tools/n1_readiness/README.md) for consequential claims.
