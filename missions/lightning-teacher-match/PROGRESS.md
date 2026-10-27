# Progress — Lightning teacher match

> Durable acceptance state for this mission. In-process steps belong in the
> working agent's todo tool. See the `mission-slice-sop` skill and the
> conventions SSOT (`docs/reference/sdlc-conventions.md` in the repo,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Acceptance

- [ ] Scope complete (all slices shaped)
- [ ] Implementation in progress
- [ ] QA / review pass
- [ ] Merge / ship

## Routing
- Slice 04-eval-integrity: t64-training delivered the disjointness receipt (commit 950ec856, `docs/research_notes/t64-training/lightning16k_disjointness_receipt_v1.md`): leakage hold OPEN, teacher comparison UNCLEAN (HOST lexical: train M1 11 docs/10 items/15 pairs, 13-word subspan 0, train M3 287/64/419, selection M3 2/2/2). t64-reviewer holds the independent rerun (row qitem-20261027173338-8f9b6b284025988a); the proof stays unchecked until the reviewer reproduces it or lists mismatches.
- Slice 01-teacher-quant-cache: waits on wrx-lead (row qitem-20261027170835-10caee218e033c69, start time or blocker); the cache half goes to t64-training afterwards.
- Slices 02 and 03 follow slice 04's receipt and slice 01's first measurements.
