# T-38 evidence

`accepted-test.log` and `accepted-test.err` record passing default make,
both counter widths and three million-cycle seeds. Original failure files
and `counter-unit.log` remain historical evidence, not current failures.

`observer-sdram-cells.json` is the original standalone estimate.
`observer-sdram-depth.json` and `observer-full-depth.json` contain all mapped
sink depths and standalone cell counts, using the analyzer in `../go/`.
Neither mapping is a whole-design delta or routed timing result.

`frontend-*.log` / `.err` preserve permissive width corruption and the two
strict frontend failures. `frontend-bound.err` is reproduced by opt-in
`make frontend-check`; this known failure is outside default `make`.

Raw initial evidence remains under
`/Volumes/NVM/Tensor64-Private/working/sc64_observability_v1/T-38/`.
Continuation netlists, logs and compiler output are under its `resume/` child,
hashed in `resume-private.sha256`. `private-netlist.sha256` is the prior digest.
Local binaries/source copies remain ignored under `build/` and `work/`.
Text evidence has no cleanup/deletion timer. See `../REPORT.md` for limits.
