# Host verification and next-seat cursor

The schema/design/fixtures are the deliverable. No checker implementation is
landed. `proof/` contains **results**, not a checker. All source changes are
within the three T-14 Burst-Writes prefixes.

| Check | Result | Evidence |
| --- | --- | --- |
| Draft 2020-12 validation of each envelope's `layout` | 13/13 match; twelve pass and the missing-rank instance fails | [`proof/schema-validation.jsonl`](proof/schema-validation.jsonl) |
| Finite fixture arithmetic assertions | All expected error sets and RDRAM peaks match | [`proof/arithmetic.json`](proof/arithmetic.json) |
| Existing B07 contract tests | 10 tests passed, 0 failures; 0.025 s reported by unittest | Command below; no v1 source/schema changes |
| B07 identity | Included ctx-256 payload equals regenerated emitter JSON exactly as an object | `jq -e --slurpfile regenerated <scratch>/b07_ctx256.json '.layout == $regenerated[0]' good_b07_ctx256_v1.json` returned true |
| Existing contract reuse | v1/resource-manifest/layout-overlay schema files unchanged; v2 references them | Scoped Git diff and `$ref` inspection |

The already-installed environment
`/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3` provides jsonschema
4.26.0. The host default Python lacks it; no dependency was installed and no
network lookup was used. The jsonschema CLI emits its normal deprecation
warning. jq version was `jq-1.7.1-apple`.

Schema validation used the installed `Draft202012Validator` with offline copies
of all four schemas. The **only** change to each validation copy was replacing
its `$id` with its local file URI, allowing relative `$ref`s to resolve without
accessing `tensor64.local`. Equality after removing `$id` was asserted for each
copy. Each fixture's expected schema result was compared with the CLI's actual
exit status; unexpected tool failures were not classified as schema failures.

Existing B07 tests were run from canonical Tensor64:

```sh
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m unittest discover -s scripts -p test_emit_deployment_layout_v1.py -v
```

The one-off jq arithmetic checks covered live-byte peaks and address extents,
same-tier interval/lifetime intersections, tier capacities, declared alignments,
usable output sizes, DMA slot/source limits and lifetime coverage, and KV ring,
code/scale, context and journal arithmetic. For I-cache they checked the fixture's
single aligned function, including the 513-line fault. They are **not** a complete
implementation of the design's reference, completeness, cache-conflict or runtime
ownership rules. `fault_schema_missing_rank` is skipped by arithmetic and its
failure is established by schema validation instead.

One-off generation and validation inputs remain at
`/Volumes/NVM/AI_Agent_Runtime/tmp/t14-layout-v2/` for local audit. Durable receipts
are in `proof/`; the committed fixtures are authoritative. No build binaries,
console captures, private manual text or large source assets were added.

## Next slice

Implement the mechanical checks in [`../LAYOUT_V2_DESIGN.md`](../LAYOUT_V2_DESIGN.md)
against these oracles. Validate `layout`, not the fixture envelope. Dispatch v1
to the existing validator and preserve `PASS_LEGACY_ONLY`. Reuse the audit JSON
as input and compute unwrapped I-cache line spans; wrapped occupancy alone is
insufficient. Keep PHYS totals separate from normalized ANALYTIC placements,
and report accounting consistency separately from deployment completeness.

The L110/CDB3 maps retain a named unitemized remainder. Their cross-tier geometry
is illustrative and cannot establish actual microcode residency, bandwidth,
safe runtime scheduling or production memory fit. The CDB3 strict failure and
stretch pass intentionally describe the same dense-control peak. B07 remains
synthetic with `deployment_fit:false`.
