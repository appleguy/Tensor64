# RDRAM placer v1, work in progress

The current tool is an experimental static-residency MILP, not a deployment
or latency certification. See `codesign/rdram_placer/optimize.py` and tests.
It takes tier-relative capacities, phase sets, size, alignment, fixed placements,
architectural pinning, PI bytes/token, PI requests/token and evidence labels.
Access counts must be provided; none are inferred from heap totals. Cartridge
allocations persist across all phases, while RDRAM can alias only if phase sets
are disjoint. A phase set must include in-flight transfers and all consumers.

For each object i and tier t, binary x_it selects exactly one tier; an integer
q_it yields aligned tier offset alignment_i*q_it. Bounds enforce tier extent;
pairwise order binaries prohibit live overlap and all cartridge overlap. Pinned
objects require x_i,RDRAM=1; fixed tier/address constraints are hard constraints.
The RDRAM capacity input cannot exceed strict policy. Caller must supply every
stack, guard, stage, lookahead, library and architectural reservation; unknown
arena placement cannot be represented as a factual fixed assignment. Objects
must not duplicate their enclosing heap. Model does not yet enforce ring modes,
SD/DMEM/IMEM, excluded ranges, code coloring or runtime relocation legality.

HiGHS first minimizes serial PI Count ticks: sum over cart objects of
`57.967 * requests_per_token + 2.407765 * bytes_per_token`. It then minimizes
streamed bytes and summed offsets while retaining that optimum. This adopts
static profile-weighted placement and lifetime-based aliasing from the draft
`/Volumes/NVM/Tensor64-Private/working/rdram_placement/LITERATURE_rdram_placement_v1.md`.
It is a PI service objective, not an event-scheduled critical-path prediction;
no overlap or end-to-end ms/token is claimed. PI-v2 fit is PHYS for its measured
conditions; workload predictions are EXTRAPOLATED and ESTIMATED inputs are not
measurements. See `codesign/event_sim/g3_sim.py` for Tick's separate model.

For one 65,536-byte request, the PI-v2 law predicts 3.367536086 ms; current
Tick defaults predict 3.587728674 ms. Tick uses the older 0.22 ms setup and a
19,460,000 B/s rate. This is a model disagreement, not tuned away; comparisons
must use explicitly identical parameters before interpreting schedule effects.
Neither is a measurement of the visitor ROM. No visitor static-symbol baseline,
dynamic arena addresses, matched physical latency, or sensitivity sweep has yet
been reproduced. No generated addresses are safe to link or run yet.

## Follow-up sensitivity (supersedes the missing-sweep statement above)

`visitor_sensitivity.py` binds the input ledger to the visitor ELF SHA, extracts
`state` and `model` with `nm -S`, and fixes their actual addresses, with a pinned
linked prefix. This verifies those two symbols only, not the complete baseline.
On visitor ELF `d4bcf079`, a deliberately artificial budget of 2,748,224 B
admits either the 1,089,792 B head or the 208,896 B router after the fixed
prefix. Omitted stack, guards, ring, other heap objects, cartridge backing and
relocation mechanics make this **not a feasible visitor layout**.

Estimated full-head/full-router reads of 1/1, 1/8 and 8/1 per token select,
respectively, head, router and head as resident. Predicted **serial PI service
for the displaced object only** is 10.735026, 55.998901 and 10.735026 ms/token;
these are neither total token times nor physical measurements. Transfer counts
assume independent 65,536 B chunks per full read. No coalescing, concurrency,
or actual access-frequency evidence is implied. Script output is reproducible
from the matching ELF and ledger, rather than embedding private artifacts.

Both the visitor ledger `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-visitor-ledger.json`
and the captured g5l2 ledger generated from the build/run in
`2026-11-10_rdram_ledger_v1.md` pass `check_ledger.py` as partitions only.
A partition pass does not establish high-water, relocatability or runtime fit.

## Ordered event-DAG extension (supersedes serial-only solver statement above)

Optional input `events` supplies topologically ordered dependencies, a single
exclusive resource per event, fixed Count ticks, and per-object PI requests.
All bytes and requests in the object totals must appear in the DAG. PI duration
is conditional on cartridge residency; each resource follows input order. The
MILP minimizes the supplied DAG's makespan, then streamed bytes and address
sum. The exported earliest schedule is recomputed deterministically. This does
not infer dependencies, stage ownership, lifetime extension, safe relocation,
or verified runtime overlap; incomplete event graphs yield optimistic results.

A small CPU/PI overlap case compared with `codesign.event_sim.g3_sim.Tick`, using
identical PI-v2 event durations: both critical paths are 5,000 Count ticks; PI
completion is 2,465.732 versus Tick's integer-rounded 2,466. The older default
Tick PI parameters still disagree as documented above. This is a host-only
synthetic consistency check, not a visitor or physical prediction.
Optional `stages` and `stage_holds` add pinned aligned ring slots and enforce
transfer-to-release and same-slot release-before-reuse event edges. Slot sizes,
counts and stated lifetimes are checked, not inferred from the runtime.
