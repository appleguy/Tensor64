# t64calc

Deterministic arithmetic for Tensor64 byte, bandwidth, MAC and deployment layout checks. Use it instead of doing these sums in model reasoning. It checks declared accounting; it does not prove runtime fit or speed, and its constants carry evidence class and source.

```
go -C tools/t64calc run . pi 14795024 19.46        # 0.760279 s
go -C tools/t64calc run . rate 14795024 0.5        # 29.590048 MB/s
go -C tools/t64calc run . macs 512 128 16384 128 20 704 640   # 56557568 MAC/token
go -C tools/t64calc run . rsp 56557568 120.66      # 0.468735 s
go -C tools/t64calc run . ledger rows.json         # [{"name","bytes","class"}] -> margins to physical/strict/stretch
go -C tools/t64calc run . layout deployment.json   # validate deployment-layout-v1 RDRAM/ROM/KV/DMA
go -C tools/t64calc run . layout deployment.json --measured 8126704 --json
go -C tools/t64calc run . layout codesign/layout_v2_fixtures/good_l110.json --measured 7226072 --json
go -C tools/t64calc run . emit-b07 --context 128 --output /path/to/layout.json
go -C tools/t64calc run . consts                   # pinned constants with sources
go -C tools/t64calc test .                         # includes regressions for SCO-335 reviewer arithmetic errors
```

`layout` checks v1 shape and cross-field arithmetic. It reports margins against
the existing physical, strict, and stretch RDRAM tiers; the stretch tier is the
maximum accepted extent. `--measured BYTES` accepts a measured or simulated
high-water and reports predicted minus supplied bytes in text and JSON. Output
regions are explicit: `logits_f32`, `q6_i32`, `rsp_raw_i32`, `rsp_guards`, and
`factor_intermediates`, sized from `model.vocab_size` and `model.head_rank` per
study-v2 `MEMORY_AUDIT.md` section 4. JSON mode emits named validation errors
and keeps a nonzero exit status on invalid layouts.

`layout` also dispatches `deployment-layout-v2` through the unchanged Draft
2020-12 schema, then checks references, all five tiers, phased reservations,
same-tier live overlaps, output sizes and consumers, reused KV geometry,
PI/SP/SD staging slots and ownership, microcode uploads, stream windows, and
I-cache audit summaries. Physical capacity and the selected RDRAM policy apply
independently to both concurrent bytes and address extent. KSEG0/KSEG1 RDRAM
addresses normalize to physical offsets. SD file offsets/chunks are sector
aligned; RDRAM destinations use their declared alignment and DMA granularity.

`deployment-layout-v3` dispatches through the v3 schema and adds the sdtier
residency model. `--pi-rate BPS` overrides the streamed-tier PI rate (default
50,920,000 B/s, PWD0) for the ms/token cost ladder; the schema `pi_rate.report_points`
report at 23.0 (recorded PWD3) / 30.0 (PWD2 estimate) / 51.8 MB/s (PWD0 ceiling) and the
effective rate are printed in text and JSON. The freed-vs-free tier report
checks declared `tiering.report` scalars against the layout arithmetic.

Fixture envelopes are accepted as convenience input; only `layout` is checked.
The envelope's `expected` metadata never influences the verdict. V1 passes are
labelled `PASS_LEGACY_ONLY`. V2 reports `PASS` for accounting consistency and
always keeps `deployment_verified:false`. V3 (`deployment-layout-v3`) adds the
sdtier residency model: per-region residency descriptors, declared `load_rates`
with evidence classes, per-phase load budgets, a freed-vs-free tier report, and
a PI-rate streamed-tier cost model. It reports `PASS` for accounting consistency
and keeps `deployment_verified` absent (no deployment evidence exists for the
residency declarations). Accounting fixtures retain their opaque historical
remainder. Source-bound claims fail `E_COVERAGE` when their
runtime/build/asset evidence cannot be verified; the current byte-map contract
alone cannot establish that evidence. Manifest capacities/alignments and layout
binding references are checked when supplied, without rewriting pack identities.

V2 `--measured BYTES` reports signed and absolute deltas and rejects a delta
above `--tolerance BYTES`. The design specifies exact fixture totals but no
general numeric tolerance, so the default is **0 B**. L110 is exactly
7,226,072 B (6.89 MiB rounded), and CDB3 is 8,126,704 B. The historical strict
case rejects the same CDB3 peak; its older estimate missed by 671,824 B.
The legacy v1 measured-delta behavior remains informational; `--tolerance`
applies only to v2. Cache output separates unwrapped hot bytes, wrapped index
occupancy, and declared call-edge conflicts. A PI chunk/rate comparison is an
ANALYTIC no-contention comparison, with chunk-domain status; it is not an SD
rate or a token-latency prediction.

`emit-b07` is a Go emitter for the fixed historical B07 example profile at
contexts 128 and 256. It preserves the legacy ROM, DMA, KV and placeholder
inventory and appends all five output allocations (197,760 B). Extents are
5,351,168 B and 5,699,328 B respectively. The profile digest covers the emitted
inventory before the digest is filled. It stays `HOST_SYNTHETIC`, `UNCLEAN`,
and `deployment_fit:false`, with the original residual list. It creates no ROM
or hardware run. Regenerate the checked-in fixtures from the module directory:

```
go run . emit-b07 --context 128 --fixture --output ../../codesign/layout_v2_fixtures/good_b07_ctx128_v1.json
go run . emit-b07 --context 256 --fixture --output ../../codesign/layout_v2_fixtures/good_b07_ctx256_v1.json
```

`testdata/b07_ctx256_without_outputs.json` preserves the previous B07 fixture
as negative evidence. Tests compare its original inventory with the new emitter,
reject the omission, and run every fixture in `codesign/layout_v2_fixtures/`.
The embedded schemas are byte-identical snapshots of the four canonical
`codesign/schemas` files; a test detects drift. The pinned JSON Schema dependency
resolves every schema offline; the executable does not fetch schema URLs.

Built for SCO-335 (2026-10-31). Retire or fold into `codesign/event_sim` if the follow-up A/B shows no decision-speed or correctness gain.
