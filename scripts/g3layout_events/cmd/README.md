# Linked G3 projection (incomplete)

Run from the repository root with `GO111MODULE=off GOARM64=v8.5 go run
./scripts/g3layout_events/cmd -build BUILD -context 128 -log LOG > layout.json`.
The command exits 1 even when it emits a projection: it does not certify that
the caller supplied complete evidence. Run `go -C tools/t64calc run . layout
layout.json --json` separately and retain its output and exit status.

The existing linked-evidence inspector reads the actual ELF, map, ROM, asset
files and log; a failed inspector or mismatched log digest stops emission. The
event validator checks successful allocations against linked sections. The
generated map records each static section once, including BSS containing KV,
and each uniquely matched asset at its exact ROM byte offset. It does not
establish ROM padding, allocator reservations, stack, runtime gaps, other
tiers, output locations or full coverage. Its diagnostics have no allocation
events. Empty logs do not establish absence of allocation.

Optional `-contract FILE` accepts a JSON object with `layout` containing
source-supported v2 fields and `bindings` containing one entry per observed
allocation instance: `start_line`, `reserved_bytes`, `alignment_bytes`,
`phases` and a nonempty `evidence` locator. Phases must be declared in
`layout.phases`. Bindings are checked for missing or duplicate instances,
physical bounds, alignment, static conflicts and both event-time and declared
phase overlaps. A source locator is a caller assertion, not independently
verified evidence. The contract may include other `regions` and `sources`;
the checker must validate their references and overlaps. It must not separately
charge objects already inside an ELF section. Source IDs `elf_map`, `rom` and
`guest_log` are reserved. Contract facts are not derived from fixture defaults.

This is **not yet the requested complete adapter**: the current inspector
assumes the dense diagnostic resident-asset format; rank128 applicability has
not been established. The current v2 checker always rejects `source_bound`
coverage even when schema-complete; it also requires output and model fields
that these diagnostics do not prove. Both current projections fail `E_SCHEMA`,
before mechanical memory checks. The v1 emitter sequentially repacks linked
placements and separately allocates KV, so it cannot faithfully describe this
map. Do not use a synthetic NOBITS placeholder or report a fit verdict.
