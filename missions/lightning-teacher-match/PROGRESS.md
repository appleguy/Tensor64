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
- Slice 04-eval-integrity: proof 1 of 2 covered. t64-training's disjointness receipt (commit 950ec856) was reproduced exactly by t64-reviewer (220,228 decodes matched; counts and HMAC sidecar match; qa proof `slices/04-eval-integrity/proof/qa-disjointness-rerun-reproduces.md`). Leakage hold stays OPEN and the teacher comparison UNCLEAN: train M1 11 docs/10 items/15 pairs and M3 287/64/419, selection M3 2/2/2 are candidates with no disposition yet. Next: t64-training writes the disposition and exclusion list (row qitem-20261027175000-3897652b12ff6b24). Proof 2 (freeze GO/NO-GO from t64-reviewer plus a second vantage) waits on the owner selecting the exact screen and data.
- Slice 01-teacher-quant-cache: waits on wrx-lead (row qitem-20261027170835-10caee218e033c69, start time or blocker); the cache half goes to t64-training afterwards.
- Slices 02 and 03 follow slice 04's receipt and slice 01's first measurements.
