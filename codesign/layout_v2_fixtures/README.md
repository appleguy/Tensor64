# Layout v2 fixtures

Each JSON file is a fixture envelope: `id`, `description`, `expected`, and
`layout`. Validate **`layout`** against
`../schemas/deployment_layout_v2.schema.json`; the envelope is test metadata,
not an alternative deployment schema. `expected.schema` and
`expected.mechanical` deliberately distinguish structure from executable-fit
arithmetic. Errors are compared as sets. `NOT_RUN` means structure failed.

| Fixture | Schema | Mechanical verdict | Expected error / RDRAM peak B |
| --- | --- | --- | --- |
| `good_l110` | PASS | PASS | none; 7,226,072 |
| `good_cdb3` | PASS | PASS | none; 8,126,704 (stretch) |
| `good_b07_ctx256_v1` | PASS | PASS_LEGACY_ONLY | none; 5,501,568 extent |
| `historical_estimator_miss` | PASS | FAIL | `E_RDRAM_POLICY`; 8,126,704 (strict) |
| `fault_dmem_overflow` | PASS | FAIL | `E_TIER_BOUNDS`; 4,104 B DMEM end |
| `fault_imem_overflow` | PASS | FAIL | `E_TIER_BOUNDS`; 4,104 B IMEM end |
| `fault_icache_hotset` | PASS | FAIL | `E_ICACHE_HOTSET`; 16,416 B hot, 16,384 B wrapped footprint |
| `fault_cart_alignment` | PASS | FAIL | `E_ALIGNMENT`; cart offset mod 64 = 8 |
| `fault_sd_capacity` | PASS | FAIL | `E_TIER_BOUNDS`; segment starts at logical SD capacity |
| `fault_liveness_overlap` | PASS | FAIL | `E_LIVE_OVERLAP`; demanded RDRAM peak 7,230,168 |
| `fault_output_undersized` | PASS | FAIL | `E_OUTPUT_SIZE`; logits usable size = 4V - 4 |
| `fault_pi_chunk` | PASS | FAIL | `E_DMA_SLOT`; 65,544 B chunk in 65,536 B slot |
| `fault_schema_missing_rank` | FAIL | NOT_RUN | `E_SCHEMA`; missing `model.head_rank` |

The first two fixtures use exact historical **PHYS totals**, with **ANALYTIC
normalized allocations, addresses, per-phase hot sets and other-tier maps**.
They are known-good accounting examples, not reconstructed memory maps of those
runs. Both retain a named opaque historical remainder and
`coverage: accounting_fixture`. The fixed output/substage reservation is
204,416 B plus a 4,096 B arena shared by disjoint layer/head phases; the remainder
is `historical_total - 208,512 - committed_KV`. Explicit ANALYTIC KV examples
reuse v1 geometry: three stored layers (104,448 B) for L110 and ten (348,160 B)
for CDB3, including INT8 codes and float32 group scales at context 128, with no
staged/undo reservation in these normalized examples. This preserves each total without inventing
physical allocation telemetry. Sizes and offsets chosen for these synthetic
tiers are test inputs, all sourced as `synthetic` in each map.

The B07 fixture is the exact ctx-256 output of the landed emitter's example
configuration, including copied undo, KV scales, excluded ROM windows, split
segments and DMA tails. It stays `deployment_fit:false`; accepting v1 must not
upgrade its coverage. Regeneration uses the existing emitter only:

```sh
python3 scripts/emit_deployment_layout_v1.py --example-config <scratch>/config.json
python3 scripts/emit_deployment_layout_v1.py --config <scratch>/config.json --context 256 --output <scratch>/layout.json
```

The historical miss compares the **same** dense control's estimate 7,454,880 B
with actual 8,126,704 B, a 671,824 B deficit in the estimate. The Oct. 25 source
is in `layout.sources.historical`. It rejects strict while the otherwise
identical `good_cdb3` passes stretch. Do not replace this number with the distinct
Oct. 21 CDB3 total (8,117,872 B), or describe the strict policy as physical capacity.

Faults derive from `good_l110`; all reservations stay unchanged except the named
mutation. The overlap fixture adds a lifetime intersection and charges both
demands rather than taking an interval union. The output fault shrinks only
usable bytes so it tests vocab sizing without changing the reservation peak.

All fixtures remain UNCLEAN. No new physical run, timing calibration, training
claim, deployed checker, or production completeness certification is included.
See [`VERIFICATION.md`](VERIFICATION.md) for recorded host checks and the
[`design`](../LAYOUT_V2_DESIGN.md) for the full mechanical contract.
