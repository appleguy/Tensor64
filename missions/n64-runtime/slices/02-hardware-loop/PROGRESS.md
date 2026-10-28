# Progress — Hardware loop

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

Lane H: the owner has directed the RDRAM timing ladder (qitem-20261028094427-ce28e6e9c6234e01). The stock and RAS physical results are summarized in `NOTES.md`; the next work unit is a committed Tick prediction and a read-only, VI-off four-slice baseline, followed by a strict runtime safe-island inventory. Timing writes wait for that proof and the serialized console slot.

## Outcomes

- Existing physical results establish the stock 8 MiB device map and no resolved RAS latency speedup. Source records: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` and `docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md`. The new ladder has not yet run.
