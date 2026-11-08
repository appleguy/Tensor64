# Deployment layout v2: one map, multiple address spaces, explicit lifetimes

T-14 defines the data contract for the T2 layout checker. The deliverables are
[`deployment_layout_v2.schema.json`](schemas/deployment_layout_v2.schema.json)
and [`layout_v2_fixtures/`](layout_v2_fixtures/README.md). **No checker or runtime
implementation is included.** Schema acceptance establishes structure; the
mechanical verdict described below establishes consistency of the declared map.
Neither establishes a measured deployable model.

## Engram backing tier: leading design versus control variants

For the owner-reconfirmed `T64-Engram-SD` leading design, persistent Engram
tables are **SD segments** with SD transfer plans, not cartridge-ROM segments.
Cartridge SDRAM holds the parametric core and explicitly budgeted temporary
staging; it does not need to hold the full Engram bank. Cartridge-resident
Engrams remain Variant B (`T64-Engram-ROM`) and historical compact L110 control
layouts. The generic schema can describe those variants without selecting them.
See [the leading architecture and trained-export plan](../docs/LEADING_THEORY_ENGRAM_SDCARD_ARCHITECTURE.md#current-storage-contract-and-trained-export-plan).

A cartridge-capacity rejection of a ROM-backed Engram fixture does not reject
the SD-backed design. Conversely, declaring an SD extent proves neither actual
SD retrieval/fusion nor its overlap, latency or final-student physical fit.
Transient transfer buffers still consume their respective cartridge/RDRAM
allocations and lifetimes.

## Compatibility and existing contracts

The root is a disjoint `oneOf` between an unchanged `$ref` to
`deployment_layout_v1.schema.json` and the new `deployment-layout-v2` object.
The two `schema_version` constants differ. Consequently **every schema-valid
v1 instance is schema-valid under v2**, including instances that fail v1's
additional arithmetic checks. This is a strict superset, not a migration that
silently changes v1 policy. B07's `HOST_SYNTHETIC`, `UNCLEAN`,
`deployment_fit:false`, fixed phase list and 7,597,480 B limit remain intact.

A checker dispatches v1 payloads to the existing v1 rules and reports
`PASS_LEGACY_ONLY`, never full multi-tier coverage. It cannot infer DMEM,
IMEM, cache residency or safe overlays from a v1 pass. The included ctx-256
fixture is unchanged output from `scripts/emit_deployment_layout_v1.py`,
introduced by commit `96bd6e72`; it is not a claim that SCO-303 fits a real ROM.

Optional `resource_manifest` and `layout_overlay` fields reference their existing
whole schemas. V2 does not clone their resource, contention, calibration,
tensor packing, quantization or pack-identity definitions. A source-bound map
joins tier IDs to `resource_manifest.resources[].id`, verifies capacities and
alignment against that manifest, and resolves `layout_binding_ids` to
`layout_overlay.bindings[].layout_id`. Bindings retain their original pack and
byte-range identity. An accounting fixture may omit these optional documents.
V2's optional `kv_cache` reuses the **existing v1 property schema** by `$ref`,
including code/scales, ring geometry, staged steps and copied-undo policy.
`kv_regions` binds each nonzero committed/staged/undo amount to RDRAM storage;
either both fields are present or neither. Check context against `model`, rings
and per-position arithmetic, allocation minima, and persistence of committed KV.
Zero staged/undo bytes require no zero-size region. These fields are required
for a source-bound autoregressive map; unitemized accounting fixtures may omit
them. Parameter-sharing policy must justify the selected KV layer count; it
does not automatically equal the unrolled layer-visit count.
`source_bound` coverage requires both documents, no opaque allocation remainder,
and build/asset evidence for each applicable tier; syntax alone does not enforce
that completeness claim. The checker must report it separately.

## Evidence and units

All sizes and offsets are integer **bytes**. MiB means 1,048,576 B; MB/s means
1,000,000 B/s. `sources` entries classify their claims as `PHYS`, `SIM`, or
`ANALYTIC`, provide a locator and state the limits. `source_ref` values join that
table. Documented hardware limits and arithmetic are ANALYTIC, rather than
invented physical measurements. SIM is available for future projected maps;
none of these fixtures constitutes a new simulation or hardware run.

| Number or rule | Class and source | Meaning and limits |
| --- | --- | --- |
| 8,388,608 B RDRAM | ANALYTIC documented capacity; `deployment_layout_v1.schema.json`, `docs/research_notes/2026-10-16_rdram_floorplan_and_lifecycle_v1.json` | Expansion Pak physical address-space ceiling. |
| 7,597,480 B strict; 8,357,228 B stretch | ANALYTIC policy; `missions/headrank-english-tokenizer-20261103/study-v2/MEMORY_AUDIT.md` §1 and v1 schema | Historical strict screen versus current audit's owner budget; 31,380 B between stretch and physical. The limit is explicit per map. |
| 4,096 B DMEM and separately 4,096 B IMEM | ANALYTIC documented hardware; SGI RSP Programmer's Guide, internal rev. 1.0, printed pp. 29–30 | Two separate address spaces. Their capacities cannot be pooled. Source notes: `/Volumes/NVM/n64-research/n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`. |
| 16,384 B I-cache, 32 B lines; 8,192 B D-cache, 16 B lines | ANALYTIC documented hardware; NEC U10504EJ7V0UMJ1, 7th ed., ch. 11, printed pp. 275–277 | Direct mapped. D-cache is **not** a 32 B-line cache. Source notes: `/Volumes/NVM/n64-research/n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md`. |
| 67,108,864 B installed cart SDRAM | PHYS historical board finding in `docs/research_notes/2026-10-15_engram_e2e_integration_v1.md`, hardware crash diagnosis | Not a 512 MB installed cartridge or SD capacity. Fixtures adopt this capacity as an ANALYTIC profile. |
| 66,977,792 B image/save boundary; excluded USB [58,720,256, 59,768,832) | ANALYTIC B07 software policy; `scripts/emit_deployment_layout_v1.py`, `ROM_LIMIT`, `USB_START`, `USB_END` | Fixture excludes the remaining 131,072 B cart tail. These reservations are not the physical capacity. |
| 64 B segment and conservative RDRAM buffer alignment; 8 B SP DMA | ANALYTIC software policy from B07; SGI guide pp. 96–97 for SP source/destination/length rules | A 16 B vector workspace alignment is a fixture choice; it is not a universal SP DMA requirement. |
| 512 B SD sector; fixture logical extent 1,048,576 B | ANALYTIC profile; `docs/research_notes/2026-10-17_sd_measured_v1.md` and synthetic fixture choice | Logical asset extent for tests, not the owner's actual card size or filesystem free space. |
| 19,459,000 B/s, 65,536 B chunks | PHYS; `docs/research_notes/2026-10-24_fast_pi_soak_v1.md`, Part 2, 64 KiB +0 row | Lower observed 19.459–19.462 MB/s value; DOM1 (5,4,15,0), no simultaneous load, one console/cart. Other sizes, loaded runs and SD need their own domain. |
| `4V + 4V + max(65536,4V) + 128 + 8r` | ANALYTIC source-derived; study-v2 `MEMORY_AUDIT.md` §4 | Float32 logits, int32 Q6, full RSP raw buffer, guards, two rank-sized float32 intermediates. Dense paths retain the existing r=128 workspace unless removed by a proven implementation. |
| 7,226,072 B (6.89 MiB rounded) | PHYS historical accounted peak; `docs/research_notes/2026-10-15_engram_e2e_integration_v1.md`, final physical measurements | L110 `hw_run_engram_v2`. The exact byte count controls the fixture. |
| 8,126,704 B | PHYS historical accounted peak; `docs/research_notes/2026-10-25_tick_aprime_console_result_v1.md`, ctrl_r1/ctrl_r2 | Dense FFN-1344 control, not the different 8,117,872 B CDB3 run in the Oct. 21 map. |
| 7,454,880 B estimate; 671,824 B miss | ANALYTIC estimate versus PHYS actual in that Oct. 25 note | Estimate fits strict by 142,600 B; actual exceeds strict by 529,224 B. It passes stretch by 230,524 B. Preserve both outcomes. |
| 5,501,568 B extent, 696,320 B committed KV at ctx 256 | ANALYTIC, regenerated B07 synthetic output | Original config, KV scales, staging, copied undo, ROM segmentation and DMA plans are preserved in the v1 fixture. |

The manuals and private captures remain outside Git. These are locators and
short factual summaries, not imported source text or capture payloads.

## Tiers and ownership

`regions` is the unified allocation ledger. Each entry has one `tier`, an offset,
usable `size_bytes`, actual charged `reserved_bytes`, alignment, role, source and
lifetime. Padding, guards, queues, allocator slack and static storage must be
charged exactly once. `size_bytes <= reserved_bytes`. All regions, including
temporarily inactive ones, must have representable addresses inside their tier.

Offsets are zero based **within a tier**; equal offsets in different tiers do
not collide. RDRAM cached KSEG0 and uncached KSEG1 aliases denote the same
physical allocation and must normalize to one RDRAM offset before checking.
V2 does not allocate I-cache or D-cache as independent copies of free RDRAM.

| Tier or view | Required representation and checks |
| --- | --- |
| RDRAM | Physical capacity, explicit policy limit, all static/runtime/KV/staging/output allocations. Check both live-byte peak and address extent. |
| RSP DMEM | Include queue/kernel state, tile/temporary storage and every input/output DMA slot. Charge each concurrent slot, including ping-pong slots. A command names all its DMEM regions. |
| RSP IMEM | One region per microcode overlay, with backing RDRAM bytes and an SP upload plan. Overlaid kernels may share IMEM addresses only across disjoint reservation lifetimes, including load and drain. |
| I-cache view | Original hot-set audit JSON per decode phase; function addresses identify cache-line occupancy. Physical text still consumes RDRAM and backing storage. |
| D-cache view | Capacity, line size and pressure/coherence notes. Notes do not certify a hit rate or convert pressure into a capacity rejection. |
| Cart ROM | Padded stored segment spans, alignment, capacity and excluded ranges. Weight stream windows (or Variant B/control Engrams only) bind a backing segment, RDRAM stage and transfer. Cart contents persist, so generic phase death does not free ROM. |
| SD | Logical segment extents and sector alignment, including the leading design's persistent Engram bank, with separate staging and SD transfer plans. File offsets are not cart PI addresses. SD is not assigned the fast-PI rate. |

The SC64 rate creates an ANALYTIC comparison `chunk_bytes / bytes_per_second`:
65,536 / 19,459,000 is about 3.368 ms of PI-only service in the measured domain.
It does not bound full token latency or prove compute/DMA overlap. An aggregate
transfer may be much larger than its stage; **each individual padded chunk**
must fit its slot. SD and PI service sharing needs a resource-manifest contention
model; the byte map cannot establish concurrency from their separate tier names.

## Phase liveness and high-water rule

`phases` explicitly enumerates boot, load, prefill, decode_embed,
decode_layer_k for every executed layer visit, decode_head, decode_sample,
display and idle. `model.executed_layers` is the unrolled number of visits, not
merely the number of physical parameter sets. All phase references must resolve.
Prefill is deliberately coarse: overlapping operations inside it are concurrent.
Splitting it into smaller phase names requires a later schema extension.

A region's lifetime is either `static` or a nonempty set of phases. Static
means reserved throughout the map, including boot and idle. A phased region
is reserved for the entire named phase. Static C arrays, retained heap objects,
unconsumed outputs and in-flight DMA do not become reusable when arithmetic
finishes. Only a real allocator/arena reuse or linked overlay can justify a
shorter reservation lifetime. The reservation includes preparation, DMA start,
execution, completion and last consumer. At phase boundaries a transfer must
drain before the next owner reuses the bytes; otherwise both owners' phase sets
must cover the overlap. Asynchronous display work also extends lifetime.

Two regions in the **same tier** may share a half-open address interval only
when both have phased, disjoint lifetime sets. A static region conflicts with
any overlapping region. IDs referring to an existing buffer do not create a
second allocation: outputs, commands, transfers and windows reference regions.
Storage regions in this version must be static; dynamic cart loading would
need an explicit replacement/epoch contract, not just a convenient dead phase.

For each tier t, with reserved bytes b(r):

```text
S(t)    = sum b(r) for static regions in tier t
D(t,p)  = sum b(r) for phased regions in tier t whose phases contain p
HW(t)   = S(t) + max over declared phases p of D(t,p)
END(t)  = max over all regions r in t of (offset(r) + b(r))
```

Static regions are added once. For a valid map, concurrently reserved intervals
are disjoint, so this sum equals the live occupied bytes; it is not an excuse
to merge illegal overlapping allocations and conceal the collision. A rejected
overlap fixture's diagnostic peak reports the sum of demanded reservations.
`HW(t) <= capacity(t)` is necessary; `END(t) <= capacity(t)` is independently
necessary because alignment gaps and fixed placement consume address space.
For RDRAM both quantities must also meet `rdram_policy.limit_bytes`. Report
the peak phase(s), charged bytes, physical margin and policy margin separately.
A per-phase total alone cannot rescue a fixed map with an out-of-bounds address.

Loops, prefetch and pipelining require conservative phase sets. If layer k+1 is
being prefetched while layer k consumes its input, the next slot is live during
layer k too. A phase set does not itself prove order, dependency completion,
bandwidth, or safe cache handling. The next checker validates declared ownership;
source-bound evidence must show that the runtime honors it.

## Output storage and transfers

Exactly one output binding is required for each kind: `logits_f32`, `q6_i32`,
`rsp_raw_i32`, `rsp_guards`, and `factor_intermediates`, all pointing to RDRAM.
Their minimum usable sizes are respectively `4V`, `4V`, `max(65536,4V)`, `128`
and `8r` B. Size checks use **usable bytes**, while high-water charges reservations.
The full-output contract here does not permit a smaller raw buffer justified by
an unstated chunked-output implementation. Padded-rank execution must charge
its actual allocated intermediate workspace through `head_rank`.

Output allocations in the historical fixtures are static, following the audit's
current implementation. A future shorter lifetime must include unpack, convert,
sample and any CRC/display consumer. The 128 B guards are an aggregate accounting
entry in normalized fixtures; an actual build must locate both 64 B canaries
around the raw allocation. No address-placement claim is made by that aggregate.

`transfers` describe reusable stages, not independent storage allocations.
Every source/destination resolves; PI is cart-to-RDRAM, SP connects RDRAM to
DMEM/IMEM (or DMEM to RDRAM), and SD is SD-to-RDRAM. A destination allocation
contains `slot_count` slots at `slot_stride_bytes`; require:

```text
chunk_bytes <= slot_stride_bytes
(slot_count - 1) * slot_stride_bytes + chunk_bytes <= destination.reserved_bytes
```

Require usable destination bytes too, and for an SP output chunk require that
the source slot contains the entire padded chunk. Transfer payload must fit
the backing source segment (SP outputs use the declared produced source slot).
The final partial transfer is rounded up to engine alignment; backing allocation
must contain the padding and consumers ignore it. For SD use 512 B; SP uses
8 B source/destination/length alignment; the fixture's PI policy conservatively
uses 8 B chunks and 64 B allocated stages/segments as inherited from B07.
This policy does not claim that physical PI reads cannot start at a halfword
offset: the PHYS soak includes successful shifted-source tests.

Every transfer's phase set must be covered by both region lifetimes, and its
command references must cover upload, inputs and outputs for the command's
phases. Completion before consume/reuse and explicit cache-maintenance notes
are required. In the accounting fixtures multiple plans sharing `pi_stage`
are **serial recipes** within a phase: each recipe drains, its consumer finishes,
then the next recipe runs. They do not describe concurrent outstanding DMA.
To model overlapping requests use distinct live slots and charge all of them.

## I-cache audit reuse

`icache[].report` accepts the original
`scripts/audit_icache_hotset.py` format, including its schema marker, function
dictionary, missing roots and conflict reports. No renamed copy of that format
is introduced. A report is required for each embed/layer/head/sample decode phase.
The fixture reports are hand-authored ANALYTIC examples in that exact format;
they were not generated from the historical ELF.

For every function, round its start down and end up to 32 B lines. Deduplicate
the **unwrapped line addresses** across functions and multiply by 32. Reject
more than 16,384 B as `E_ICACHE_HOTSET` under this conservative whole-function
hot-set screen. The audit's `distinct_lines` and `footprint_bytes` use wrapped
direct-map indexes, `(address >> 5) & 511`, so they can never exceed the cache.
Checking only `footprint_bytes <= cache_bytes` misses the injected 513-line
case. Recompute report summaries and cross-function index conflicts; flag
missing roots, unresolved indirect calls and call-edge conflicts separately.
Shared indexes between different tags are pressure even below the size limit.
Whole-function estimates can overstate dynamic hot spans; a rejection requests
a finer justified hot-span contract, not an unsupported measured timing claim.

## Mechanical checks for the next slice

| Error | Check beyond schema validation |
| --- | --- |
| `E_SCHEMA` | JSON shape, required keys, types, enums, fixed hardware dimensions and schema version. |
| `E_REFERENCE` | Unique IDs; exactly the five distinct tiers and five distinct output kinds; all source, phase, region, command, transfer, manifest and binding references resolve; all unrolled layer phases exist. |
| `E_RESERVATION` | Positive usable/reserved sizes, usable <= reserved; all padding, slots and static allocations charged once. |
| `E_ALIGNMENT` | Power-of-two declared alignment; region offset obeys region and tier alignment; engine source/destination/chunk rounding. |
| `E_TIER_BOUNDS` | Each region's reserved end, excluded windows and tier live peak obey physical capacity; storage remains static. |
| `E_RDRAM_POLICY` | RDRAM live peak **and** address extent meet the explicitly selected strict/stretch/custom policy. |
| `E_LIVE_OVERLAP` | Same-tier interval intersection with static or intersecting phase lifetimes; do not hide collisions by union accounting. |
| `E_OUTPUT_SIZE` | All five usable output allocations meet vocab/rank formula, are RDRAM, and cover all declared consumers. |
| `E_KV_CACHE` | Reused v1 code/scale/ring/context/staging/undo arithmetic agrees with nonzero KV region bindings; committed storage persists across decode steps. |
| `E_DMA_SLOT` | Padded chunk fits usable/reserved source/destination and every rotating slot, including the final slot; aggregate source coverage and tails are complete. |
| `E_DMA_LIFETIME` | Transfer/command phases covered by buffers and overlays; completion before reuse; cache and ownership contract present. |
| `E_ICACHE_HOTSET` | Unwrapped line-address hot set >16 KiB, regardless of wrapped footprint. |
| `E_ICACHE_REPORT` | Inconsistent audit summaries, missing roots, phase coverage, or conflict data; report call-edge pressure without treating it as a measured slowdown. |
| `E_COVERAGE` | A claimed source-bound result lacks actual manifest, pack/ELF allocation, kernel overlay, SD layout or runtime-lifetime evidence. Accounting-only fixtures remain explicitly incomplete for deployment. |

Schema numeric comparisons do not express cross-field arithmetic, ID joins,
address intersections or byte-to-time calculations. Passing the schema must
never suppress these mechanical checks. Conversely an intentionally invalid
map may pass the schema and then fail exactly its declared mechanical error.
The current fixture verdicts are the next checker's test oracles, with bounded
host arithmetic/schema checks recorded in the fixture evidence note.
