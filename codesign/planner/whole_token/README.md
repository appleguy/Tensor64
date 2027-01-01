# Plan and price one whole token of any model

`plan.py DESCRIPTION.json MACHINE.json [OUT]` gives the floor of each resource, searches layouts, and writes the best plan: byte map, card read order, landing ring. Every plan it scores has passed `../homes.py` `check`. It holds no model names or sizes.

**Description:** stages in order, each with its blocks: `bytes`, `rsp` and `cpu` in us, and optionally `home` (`ram`, `cart`, `card`; left out, the planner chooses) and `known_after` (the stage that decides which block is needed). Repeated names share one home.

**Check on two recorded console tokens** (`compare.py`, nothing fitted to the token time):

| Token | Planned | Measured | |
|---|---:|---:|---:|
| V6 top-d, 12-30 (`describe_v6.py LOG OUT`) | 1,227.0 ms | 1,192.6 | +2.9% |
| N1, position 55 (`describe_n1.py OUT`; its own measured bus price, 49.3 MB/s + 23.2 us) | 448.4 ms | 456.3 | -1.7% |

This tests the order, card, bus and landing model. It does not test block times: those come from the same recordings. Both descriptions carry the true sizes of the blocks the builds keep in RDRAM. The V6 plan uses 6 card pages of 4 blocks; the build also has separate pages for its down blocks (about 28 blocks held at most in the log). Contention for RDRAM is only what the recorded block times already contain.

**Letting it place a whole model.** Give the description a `pool`: every block of the model with `name`, `bytes` and `uses` (mean reads a token). A stage block names its entry in `pool`; `joins: false` marks a block that cannot share a card read with the one before. Homes then come from sizes and use rates only, never from the token being scored.

**Runs and fixed windows (`runs.py`).** For a build that takes only certain shapes: a run is a list of blocks read in order (one expert). A prefix of it may stay in the cartridge (`least`, `step`, `prefix`), some later blocks may stay by themselves (`alone`), all inside given address windows. The solver picks sizes and addresses together. Its result goes back to `plan.py` as `HOMES`, which replays the token with it. `SCALE` slows one stage's card reads to ask what they are worth; those answers are the weights of the next pass.
- `known_at`: a block guessed that many us after the token starts. With `HOMES`, a read at the next address of the same run pays `fixed_us` only, any other also `jump_us`.
- With `HOMES`, always-resident blocks get stand-in RDRAM addresses in the check; the build owns the real ones.
- On V6 the older rule (most used first, whole experts) is 5.3% slower than the V6-only planner when reads are not joined, 2.6% when they are. `runs.py` is level with it.
- **CPU is the second goal.** Plans within 0.1 ms of the best count as equal, and the one with least CPU work wins. `cpu_us_per_start` in the machine file charges each cartridge and card read. A recorded description's own CPU times may already hold some of that, so use the sum to compare plans, not as the token's CPU time.

t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3

### Linked address input for fixed homes

A fixed homes layout must supply geometry from the build. The ram and cart
entries are arrays of half-open allowed address windows, in cached KSEG0
and PI address space respectively. Exclude allocator headers and guard bytes
with windows or reserved leases. The geometry contains:

- landing: blocks (one base per guest ring block in ring order), stride
  (logical bytes between blocks), fit (writable bytes per block), alignment
  (packet advancement granularity), queue_depth (guest fence).
- pages: [physical_base, writable_bytes] for each SD page, in guest order.
- resident: block name to {address, bytes, start?} for all fixed RDRAM
  homes, including those this token never references.
- leases: {space, address, bytes, name, start?, end?} for other allocations
  and guards. Omitted bounds mean the reservation is live indefinitely in
  that direction. Lease milestones are 0 (prefill), 1 (first decode), and
  2 (second decode onward). Reuse at an exact boundary is allowed.

The legacy homes.landing value is the logical ring length and must agree
with count times stride. The homes.cart map covers the pool's fixed cart
addresses. A steady replay defaults to replay_epoch: 2. A descriptor for an
earlier epoch must declare it. Loading a cold resident requires input events.
Packed candidates are checked against the address windows and identified
as layout_basis: packed on emit. A linked ROM can have different addresses.
Emit and score use the same geometry and schedule checks. Existing fixed-home
adapters must pass the actual build map before they can obtain a checked score.

### One-token replay cuts

For a recorded cut with packets already in the landing ring, set
`score_once: true` and `landing_at_entry: {first_slot, packets}`. The slot
is a zero-based index in linked ring order. The packet names are a nonempty
prefix of the described block stream, in completed PI order and backed by
cartridge homes. Their byte ranges use ordinary ring packing, remain leased
through their last consumer, and incur no PI work in the cut. The snapshot
covers completed landings. Pass the linked ring's choices to `plan.run`.
Joint search and its clean-ring certificate do not cover replay cuts.

### Build-bound prices and phase results

A description can name its ROM/layout/timing configuration as a build key.
Machine build_prices maps that key to a source description, pi classes and
sd classes. A PI class has rate_MBps, fixed_us, handover_us and irq_us, with
an explicit null when IRQ service is unpriced. SD classes have rate_MBps,
fixed_us, and jump_us. Blocks name their pi_class and stages name their
sd_class, or use the build profile's default class. An unknown build or
class is an error. A description without a build uses the previous machine
and descriptor prices. The CLI and comparison label that path legacy-machine.

A stage can supply phase: dense, expert, head, or other. Untyped stage wall
time is reported under other. V6 reports the operator comparison directly
when the description has recorded phase times or compare.py is called with
the optional matching V6 event log as its fourth argument. The old N1 plain
receipt only has a comparable elapsed total.

Phase results, PI busy, handover occupancy, PI starts and IRQ CPU are all
clipped to the scored token. IRQ CPU is separate because recorded compute
can contain IRQ work. The cpu, rsp, card and wait_bus fields still average
the three-token replay.

### V6 measured work adapter

Run trace_work.py DESCRIPTION EVENTS PERFETTO OUT to replace a V6 decode
description's dense and expert work with measured per-block costs from an
independent queue recording and its CPU/RSP interval overlay. Keep the
existing description's layout choices, block bytes, routing and head costs.
OUT may be a dash for standard output. Evaluate on other receipts.

The adapter matches attention and expert takes by ordinal within each layer.
It keeps router and norm work between attention and route confirmation. It
records CPU-only, RSP and CPU/RSP overlap separately. The serial fast replay
charges their union to elapsed. It includes the overlapping CPU duration in
active CPU statistics and does not put the remaining measured CPU beside RSP
again. CPU waiting on a fetch is repriced by the scheduler. Cache timing,
unclassified intervals, individual RSP wait semantics and exact head timing
are outside this adapter. Its inferred intervals are trace-derived workload
inputs, not machine-wide prices.

### Memory service for a linked program

Add `layout_memory` to the description and `layout_prices` to the machine.
The comparison takes `layout` and optionally `reference`, both
`ground.layout.v1` documents, plus a `source` for the ordered access trace.
Use `reference` when program work already includes the reference link's
service. For memory-free base work, set `base_excludes_memory: true`.
The same trace must describe both links. A changed guest path or residency
schedule needs its own traced workload.

`decode_program` uses the same term as the regular ordered stages and can
carry its own `memory_trace`. Its `work_us` includes reference memory service
by default. Set `work_excludes_memory: true` on a recorded program only if its
producer stripped that work and enable `base_excludes_memory` in the description.
Comparison against the recorded reference adds only the difference in service.
SP transfer references in a decode program use the independent `SP` lane.

References go in a stage's `memory_trace` or in `layout_memory.traces`
keyed by expanded stage name. Each entry names its `job`, `object`, `kind`,
`bytes`, optional byte `offset`, and condition (`solo`, `pi`, `sp`,
`both` or `unknown`). Name a RAM home, fixed allocation or lease, a
`landing.N` ring slot, or a bounded subrange from the layout's optional
`symbols` list of `{name,address,bytes}` entries. References must use a
captured order and linked addresses. The model starts with empty caches
unless `warmup` supplies ordered entry-state references. Cache state
persists within a workload pass. The planner uses that pass's priced work
for repeated replays. RDRAM row state starts unknown at each stage.

In joint reply search, the selected layout supplies the candidate map.
`case.layout_memory[layout_name]` can supply the comparison and trace, or
override fields in the common `layout_memory`. Use `prompt` and expanded
`token.N.stage` names, with the first later token at `N = 0`. A prefix only
uses its own trace. `reply.evaluate` can use `prompt.layout_memory.cold` and
`prompt.layout_memory.preloaded` for the two resident states.

Access kinds are `fetch`, `read`, `write`, `uncached_read`,
`uncached_write`, `pi_write`, `sp_read`, `sp_write`, and the modeled
hit/index invalidation and D-cache writeback operations in `layout_service.py`.
The price key is `event.condition`, for example `i_refill.solo` or
`uncached_read_4b.row_switch.solo`. Each has `ns`, `lo_ns`, `hi_ns`,
`source` and `evidence` (`console`, `emulator` or `assumed`). An unknown
case stays in the report. `include_non_console_prices: true` enables
explicit emulator and assumption prices for sensitivity. Row switches
qualify only under the same requester kind and condition. Row surcharges
must be incremental over any request price already in use. PI adjustments
on counted transfers are spread evenly across their commands.

The term observes the original launch dependencies and updates job
durations before scheduling. Overlap and fences absorb service off the
critical path. Mark proved pure wait references `mode: retry`. They update
cache state and contribute no job duration. Mark a terminal pass
`mode: notice` on its own CPU job after the named `completion`.
Productive poll iterations use ordinary service. Separate captured graphs
are required when speed changes which polls start work or when it
changes card posting order. A legacy workload without `layout_memory`
keeps the previous replay. An emitted plan includes ordered job service,
conflict counts, bounds and unpriced cases under `layout_memory`.
