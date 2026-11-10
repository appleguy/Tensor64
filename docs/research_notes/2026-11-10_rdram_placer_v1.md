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
