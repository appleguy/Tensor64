# Progress — Hardware loop

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

Lane H: the owner has directed the RDRAM timing ladder (qitem-20261028094427-ce28e6e9c6234e01). The repaired stock-probe host candidate is committed as `c9a8c226`; the build and verifier evidence is in `proof/rdram-stock-probe-build-v2.md`, and one re-audit by `t64-reviewer` is pending. Tick has no supported standalone row/cache/DMA prediction path, so the frozen analytic bands do not preregister a physical run; no console slot or SC64 lock has been used. Physical baseline and later timing writes remain on hold until this capability gap is addressed and the required prediction is committed.

## Outcomes

- Existing physical results establish the stock 8 MiB device map and no resolved RAS latency speedup. Source records: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` and `docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md`. The new ladder has not yet run.
- The v2 probe passes its 12 focused host-verifier tests and ROM/ELF build, but slice 02's Tick preregistration requirement remains unsatisfied; the host proof explicitly records the supported-model gap and implementation boundary.
