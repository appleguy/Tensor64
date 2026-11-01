# SCO-309: astronomy overlap disposition

HOST / ANALYTIC / UNCLEAN. Training owner decision, 2026-11-01; applies to
the contract at commit `997dfc5d` and overlap edge OV-001.

Choose option C: retain the original assigned roles and quarantine the
cross-role astronomy overlap. The owner-directed source-review handoff at
SCO-309, comment `e533a537-61ac-4dcb-88da-f3c5a96c53af`, explicitly says
“NO role rewriting” and identifies the Moon/astronomy overlap. The proposed
option B would change the four NASA development groups to training and thus
conflicts with that direction. No original file or role is changed here.

- Keep the Moon and seasons TRAIN starter families held and uncredited. Do not
  add new TRAIN astronomy authoring while OV-001 remains open.
- Keep the four NASA INNER_DEV groups and their existing native pilot artifact
  as exploratory evidence only. Do not use them to select a model, gate a
  finalist, or claim an independent held-out comparison.
- The edge remains **open** in the frozen machine-readable registry. This
  decision does not assert source-family or semantic disjointness. Future
  work can proceed in other ready, eligible families. Reconsider astronomy
  when a compatible family-level split can be established without rewriting
  the preserved roles, or the owner expressly changes that direction.
- Retain the untracked top-level alternative contract files in place: their
  author and live status are unknown. Consumers should use the committed
  `contract_v1/` artifacts at `997dfc5d`; do not delete or rename concurrent
  work without its owner.

`contract_check.py verify --private` on 2026-11-01 reports no errors, 467
credited UNCLEAN native positions and a 4,999,533-position deficit, with OV-001
still open. These positions are not teacher logits or a completed shard.
The 178 legacy train and 4 validation locked-evaluation hits, 297 train and
2 selection lexical exclusions without independent disposition, incomplete
all-turn scan, and unresolved source-family/semantic and source-rights
coverage remain residuals. No lockbox content was accessed. No GPU, model,
training, scoring, or scorer-owned adapter was touched.
