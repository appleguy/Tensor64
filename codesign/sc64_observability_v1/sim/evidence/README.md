# T-38 evidence

`counter-unit.log` records the passing reduced-width event-accounting run.
The two failure files preserve the initial and post-reset differential failures.
Neither is a completed randomized seed. The test command's old pipeline masked
failures; use the corrected Makefile, which runs each binary directly.

`observer-sdram-cells.json` is a small summary of the completed **standalone
observer** XO2 mapping. It is not a baseline delta or fit report.
`private-netlist.sha256` records the digest and path of the larger mapped netlist.
The raw netlist, synthesis log, compiler stdout/stderr and failed-suite logs are
preserved together at:

`/Volumes/NVM/Tensor64-Private/working/sc64_observability_v1/T-38/`

The generated binaries and local copied RTL remain ignored under `build/` and
`work/`. There is no cleanup timer for text evidence. See `../REPORT.md` for
source revisions, exact limits and the next software action.
