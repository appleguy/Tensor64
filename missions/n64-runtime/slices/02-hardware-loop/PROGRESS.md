# Progress — Hardware loop

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

Lane H: the owner has directed the RDRAM timing ladder (qitem-20261028094427-ce28e6e9c6234e01). The stock-probe host runner now rejects incomplete, analytic, uncommitted, or case-mismatched Tick freezes before the SC64 session; the current analytic v2 prediction remains rejected. Host checks pass, and `t64-reviewer` is the next move. Tick still lacks standalone support for the stock probe families, so no prediction is registered and no console slot or SC64 lock has been used. Physical baseline and later timing writes remain on hold until the model gap is addressed and a matching prediction is committed.

## Outcomes

- Existing physical results establish the stock 8 MiB device map and no resolved RAS latency speedup. Source records: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` and `docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md`. The new ladder has not yet run.
- The v2 probe passes its 12 focused host-verifier tests and ROM/ELF build, but slice 02's Tick preregistration requirement remains unsatisfied; the host proof explicitly records the supported-model gap and implementation boundary.
- {{dt}} — Added a fail-closed Tick preregistration check to `scripts/run_rdram_probe_physical.py`, per-case scoring to the strict verifier, and host-only tests. The 19-test stock-probe suite passed; its runner test rejects the current analytic prediction before `live.guard()` or `sc64_session`. No ROM was rebuilt, no console was touched, and the 33-case event model remains unsupported. The family-by-family gap and calibration plan are in `benchmarks/n64/rdram_stock_timing_probe/README.md`.
