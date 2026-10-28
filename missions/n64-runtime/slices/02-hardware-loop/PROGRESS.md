# Progress — Hardware loop

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

Lane H: the owner has directed the RDRAM timing ladder (qitem-20261028094427-ce28e6e9c6234e01). The physical runner now requires an exact registered build receipt for every ROM before any repository guard or SC64 session; stock receipts retain the frozen Tick preregistration checks, while generic receipts pin the ROM path/hash/size, completion prefix, runner digest, and source commit. Stock verification reopens its saved prediction and case list, reruns the Tick receipt/evidence-chain validation, and compares the resulting summary with run metadata. Held-out forecasts are bound to final frozen medians. The analytic v2 prediction still fails before `live.guard()` and `sc64_session`. Tick still lacks standalone support for the stock-probe families; no physical prediction is registered, and this work has not used a console slot or SC64 lock. Physical baseline and later timing writes remain on hold until model/bootstrap work is complete.

## Outcomes

- Existing physical results establish the stock 8 MiB device map and no resolved RAS latency speedup. Source records: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` and `docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md`. The new ladder has not yet run.
- The v2 probe passes its 12 focused host-verifier tests and ROM/ELF build, but slice 02's Tick preregistration requirement remains unsatisfied; the host proof explicitly records the supported-model gap and implementation boundary.
- {{dt}} — Added a fail-closed Tick preregistration check to `scripts/run_rdram_probe_physical.py`, per-case scoring to the strict verifier, and host-only tests. The 19-test stock-probe suite passed; its runner test rejects the current analytic prediction before `live.guard()` or `sc64_session`. No ROM was rebuilt, no console was touched, and the 33-case event model remains unsupported. The family-by-family gap and calibration plan are in `benchmarks/n64/rdram_stock_timing_probe/README.md`.
- {{dt}} — Closed the stock-ROM prefix bypass by identifying stock images from the verified ROM/build metadata before the repository guard, then requiring the canonical done prefix. Replaced label-only acceptance with a committed Tick execution/source receipt, predeclared fit/held-out plan, private source-hashed calibration/held-out records, recomputed 10% maximum relative-error validation, explicit domain declaration, and at most 40% prediction interval width. Added the separate subset-ROM directional bootstrap as an unresolved prerequisite; slice 02 still requires all 33 cases. All 25 focused host tests pass. No console, ROM build, or SC64 lock was used; the analytic forecast remains rejected.
- {{dt}} — Closed the residual registration and verifier gaps: markerless or generic runner paths cannot reach `live.guard()` without a matching registered build receipt; frozen held-out medians must equal the predeclared forecast; strict physical classification reopens and hashes the scored prediction/case list, revalidates the Tick execution and evidence chain, and requires the run metadata summary to match that result. The 31-test probe suite, Python compilation, and scoped whitespace check pass. No physical run, ROM build, or SC64 lock was used; the analytic forecast remains rejected and the stock run stays on hold.
