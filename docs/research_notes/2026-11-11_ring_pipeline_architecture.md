# RDRAM ring and physical pipeline architecture

Date: 2026-11-11 (Mac Pro date output). Owner: tensor64-lead; implementation:
t64-ring-architecture (GPT-6 Astra Pro, with parallel source and implementation review).
Mechanical continuation: nl-tick-cpsat. No console access, flashing, model-server launch or push.

## Decision

Keep the owner's tier assignment: resident recurrent core in RDRAM, experts in
SC64 SDRAM, Engram on SD. Optimize **net usable RDRAM released per incremental
token latency**, then spend that net space on core parameters and price the
larger core's actual kernels. A smaller ring is not itself a completed model
architecture improvement.

The first physical experiment should isolate the split ring's shared/expert
readiness and queue coupling with stable text and arena addresses. The source
contains a real head-of-line block, but **neither the byte slope nor today's
corrected Tick model establishes that it causes the measured loss**. The new
replay explains only a small part of the split regression. Do not tune an
attention constant or a per-freed-byte penalty until those three totals agree.

Evidence convention throughout: **MEASURED-PHYS** means console receipts;
**SIM-UNVALIDATED** means replay/solver output; **DIAGNOSTIC-ASSUMPTION** covers
source-derived geometry, proposed configurations, manual ceilings, fitted
arithmetic and deliberately synthetic test prices. Dates, file names, source
line locators and test counts are identifiers/verification metadata. All
unmarked proposed dimensions below are DIAGNOSTIC-ASSUMPTION. No result in this
note claims physical utilization or held-out validation.

## Evidence and baseline reconciliation

Primary local sources opened:

- `docs/research_notes/2026-11-10_rdram_ledger_v1.md`, especially its final ring
  sweep section, and the associated physical `result.json` files under
  `/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/`:
  `t64_ring_baseline_run_v1/v2`, `t64_ring_scratch_run_v1/v2`,
  `t64_ring_split_run_v1`, `t64_ring_two_slot_run_v1`.
- `docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md`;
  `codesign/event_sim/g3_runtime.py:GROUP_BYTES` and
  `codesign/tick_e2e/inventory.py` for geometry only.
- Runtime `benchmarks/n64/heldout_x5_v6/x5v6_chain.h`,
  `x5v6_ring_sched.h`, `x5v6_main.c`; captured split source under
  `runtime_binding/t64_ring_split_standard_v2/g5l2/source/benchmarks/n64/e2e_decoder_v1/`.
- The five requested skills under `/Volumes/NVM/n64-research/skills/`, including
  their PI, RI, SP DMA and SC64 source references.
- `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-tick-replay-overlap-turn2-20261111/`:
  `PRICING_EVIDENCE.json`, `REPLAY_RESULTS.json`, and its opt-in pricing patch.
  This is a separate pricing scenario from the byte-linear diagnostic replay
  run here. The lane retains ownership of `service_catalog.py` and
  `ring_dma_bracket.py`; neither was changed.

**MEASURED-PHYS**, source receipt token means, not estimates:

| Build | ms/token | Sampled RDRAM B | model_stage ms | other ms |
|---|---:|---:|---:|---:|
| Default v1 | 777.543602 | 7,581,464 | 152.791994 | 612.223890 |
| Default v2 | 777.548148 | 7,581,464 | 152.791922 | 612.221538 |
| Scratch v1 | 777.544893 | 7,577,880 | 153.204141 | 611.972181 |
| Scratch v2 | 777.541140 | 7,577,880 | 153.215423 | 611.957383 |
| Split | 894.049876 | 7,086,184 | 152.757944 | 728.901488 |
| Two-slot | 1109.287723 | 6,203,240 | 153.275186 | 943.639721 |

All these receipts pass the recorded 128/128 ID/CRC checks and 255/255 guards,
and report 5,100 transfers across their decode/prefill work. The extra time
lands mainly in `other`; that bucket is not exclusive PI wait or RSP idle time.

**DIAGNOSTIC-ASSUMPTION**, arithmetic/provenance correction:

- Preserve the brief's rounded observations: current 777.544 ms, split
  894.050 ms and two-slot 1109.288 ms.
- Split's sampled saving is 495,280 B against default. Its allocation saving
  is 495,360 B. These are different quantities.
- The quoted two-slot saving of 1,374,640 B is against the scratch build.
  Against the same default as split it is 1,378,224 B; the ring allocation
  itself falls by 1,378,688 B.
- The headline slope is 246.659 ms/MiB for split; consistently default-based
  two-slot is 252.396 ms/MiB. The brief's mixed-baseline slope is 253.054
  ms/MiB and is retained in the JSON with that qualification.
- Split's instruction-cache/layout change was not isolated. Two-slot disabled
  region retirement. Thus this is not a controlled experiment varying only
  slot count or bytes.

### What the corrected source-policy replay says

**SIM-UNVALIDATED**: upper byte-linear SP-DMA bracket, no back-solved attention
price. Each token has 81,227 priced events and 10,610 explicit zero-price
placeholders (**DIAGNOSTIC-ASSUMPTION**). These are two-token diagnostic cadences,
not established steady-state bounds.

| Topology / release policy | Tick cadence ms | Physical comparison ms | Error |
|---|---:|---:|---:|
| 3 shared / 3 expert, early shared release | 776.690624 | 777.544 | -0.109753% |
| 3 shared / 2 expert | 779.758293 | 894.050 | -12.783592% |
| 2 shared / 2 expert, early shared release | 944.897899 | different physical policy | — |
| 2 shared / 2 expert, full retirement | 960.236245 | 1109.288 | -13.436705% |
| 4 shared / 4 expert, early shared release | 776.690624 | no physical run; memory infeasible unchanged | — |

The source-policy correction adds 15.338347 ms for full instead of early
two-slot retirement. Split topology adds only 3.067669 ms over the modeled
default, accounting for 2.633057% of the physical 116.506 ms loss. Full-retire
two-slot adds 183.545621 ms, accounting for 55.327488% of the physical
331.744 ms loss. All these replay-derived differences are SIM-UNVALIDATED.
A default match within a fraction of a percent is not validation when the
changed configurations miss by this much.

**SIM-UNVALIDATED utilization**, denominator = entire two-token replay makespan:

| Policy | CPU | PI | RSP | SP DMA |
|---|---:|---:|---:|---:|
| Split | 13.783729% | 89.788329% | 44.794322% | 9.679678% |
| Two-slot full retirement | 11.217065% | 73.068868% | 36.453183% | 7.877228% |

The complete captured/derived distinction, counts, commands and arithmetic
are in [the replay receipt](2026-11-11_ring_pipeline_replay.json). Its fixture
frontier verifies the implementation with diagnostic costs; it is not an N64
performance recommendation.

Turn-2 pricing is useful independent evidence: **SIM-UNVALIDATED** cadence
774.088896 ms before added prices, 774.566080 / 776.991083 ms with measured
busy-lower / observed-upper additions, and 775.366059 ms with the opt-in
contention assumption. It adds 14,954 prices and leaves 10,664 events unpriced.
Those occupancy intervals and the byte-linear bracket are different scenarios;
do not splice the best endpoints into one alleged calibration.

## Where the physical loss could come from

### Source-backed mechanism: coupled queue and readiness

**DIAGNOSTIC-ASSUMPTION**, source semantics:

The captured split scheduler maps expert regions modulo two while shared
regions remain modulo three. In `x5v6_chain.h:84-110`, after shared completion,
an unavailable expert rear leaves `pending=1` and enters phase three. That
pending logical request prevents later shared loads from using otherwise free
shared regions. `finalized` advances only after both halves finish, and
`stream_prepare_layer` waits on it. Shared/attention computation therefore
cannot begin solely because shared bytes are ready. In
`x5v6_main.c:631-663`, route readiness also gates shared issue, although those
shared bytes do not depend on the selected expert.

Three independent dimensions must be kept separate: slot ownership, PI issue
eligibility, and which consumer needs which completed data. Preserve each
numerical dependency. The recurrent order is L0,L1,L0,L1 within a group:
changing it to L0,L0,L1,L1 is a model change, not a legal overlap optimization.

**DIAGNOSTIC-ASSUMPTION**, falsifiable exposure arithmetic: five group-boundary
refills of a missing expert-sized region cost 127.222450 ms using the fitted
byte slope; five full-region refills cost 354.086049 ms. They resemble the
observed losses, but are not evidence that those refills are actually exposed.
The source-policy replay above explains much less of split, so the missing
consumer/fence/layout behavior still needs direct attribution.

### Competing explanations and discriminating measurements

| Candidate | Evidence now | Measurement that distinguishes it |
|---|---|---|
| Raw PI service slowdown | Same transfer count; size sweep is near a plateau | Same source/destination/length PI start-to-completion durations across configurations, independent of ready-to-issue delay |
| RDRAM/RI contention | PI CPU/SP stress exists, not the runtime duty trace | PI service plus actual SP busy intervals and CPU cache traffic; controlled quiescent/runtime-SP/CPU trials |
| Queue or fence exposure | Explicit phase-three and whole-load readiness coupling | Eligible-but-PI-idle intervals with reason codes; shared/expert ready, last-consumer and phase-three timestamps |
| Issue/IRQ granularity | Current whole-layer transfers are large | Descriptor count, CPU issue/ISR busy time, completion-to-next-issue gaps, separate cache costs |
| Cache maintenance | Captured source invalidates CPU-read tail, not whole ring each load | Cache operation address/length and elapsed ticks; dirty-line ownership before every DMA |
| I-cache/layout or other CPU stall | Split receipt explicitly flags unresolved layout change | Same linked text and physical arena addresses; runtime-selected scheduling, plain/instrumented twin |

Captured split `x5v6_main.c:1556-1559` performs ring writeback/invalidation once
during allocation, outside token timing. `chain_cache_finalize` invalidates
only the CPU-read tail. Charging a full-ring writeback on every refill would
invent a large cost absent from that source. Chunking must still preserve
cache-line ownership and protect dirty CPU data from DMA overwrite.

## Bandwidth, residency and chunk bounds

**MEASURED-PHYS** PI-fast DOM1 = (5,4,15,0), from the physical timing note:

| Transfer size | MB/s |
|---|---:|
| 512 B | 18.663 |
| 4 KiB | 19.331 |
| 16 KiB | 19.438 |
| 32 KiB | 19.452 |
| 64 KiB | 19.461 |
| 1 MiB | 19.468 |

The CPU uncached-RMW stress slows PI by 1.48%; back-to-back SP DMA by 3.69%
(**MEASURED-PHYS**). They are not proven upper bounds on runtime contention.

**DIAGNOSTIC-ASSUMPTION** from the measured size fit:
`T_PI(B) = 57.967 + 2.407765 B` CP0 Count ticks; 46,875 ticks/ms.
For the source's 13,786,880 weight bytes and 20 descriptors, fitted byte time
is 708.172099 ms and byte-plus-intercept time is 708.196831 ms. Arithmetic
uses the published slope rather than rounding the bandwidth first.
The intercept includes that probe's issue/poll behavior, not the full runtime
IRQ/cache/scheduler path. Merging today's few large DMAs cannot recover
hundreds of milliseconds by removing this intercept.

**DIAGNOSTIC-ASSUMPTION**, unchanged bytes with exact per-layer tails:

| Descriptor size | Descriptors/token | Total fitted intercept ms | One full chunk byte time ms |
|---|---:|---:|---:|
| 4 KiB | 3,370 | 4.167441 | 0.210394 |
| 8 KiB | 1,690 | 2.089904 | 0.420787 |
| 16 KiB | 850 | 1.051135 | 0.841575 |
| 32 KiB | 430 | 0.531751 | 1.683150 |
| 64 KiB | 220 | 0.272058 | 3.366299 |

Start the source-mapped sweep at 16/32/64 KiB. Small chunks improve scheduling
granularity only if saved exposure exceeds their added CPU issue, ISR,
cache/metadata and SP staging cost. The table excludes those costs.

[The Nintendo manual, printed p. 48](https://ultra64.ca/files/documentation/nintendo/Nintendo_64_Programming_Manual_NU6-06-0030-001G_HQ.pdf)
describes a historical RDRAM bus ceiling of 500 million nine-bit transfers/s.
[The SGI RSP guide, printed pp. 26 and 96-97](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf)
gives a 62.5 MHz RSP, eight bytes/cycle peak SP DMA, setup latency, single-ported
IMEM/DMEM, alignment restrictions and one active plus one pending SP DMA.
The resulting 500 MB/s ceiling is **DIAGNOSTIC-ASSUMPTION**, not measured usable
RI bandwidth. At that ideal ceiling a read-plus-write copy of a MiB still
requires 4.194304 ms of bus service, before contention or CPU limitations.
The ninth bit is not extra weight storage. PI transfers into RDRAM; SP DMA
then stages the kernel's data into DMEM.

**DIAGNOSTIC-ASSUMPTION**, geometry/budget:

- Shared/expert/full slot: 883,328 / 495,360 / 1,378,688 B.
- Three full slots: 4,136,064 B; split: 3,640,704 B; two full: 2,757,376 B.
- Four full slots: 5,514,752 B. Adding one full slot to the measured default
  gives 8,960,152 B, exceeding the recorded workload threshold of 7,597,480 B
  by 1,362,672 B. The four-full-slot timing row is a diagnostic, not a feasible
  configuration.
- Three 32 KiB chunk slots occupy 98,304 B; four occupy 131,072 B.
  The three-slot gross arithmetic saving against the current ring is
  4,037,760 B. It is not net free core space until recurrent retention/reloads,
  codec scratch, metadata, alignment and kernel addressing are accounted for.
- Splitting a PI descriptor while retaining its whole tensor through the
  second visit saves no live storage. Evicting between visits must insert
  actual extra refills. A naive full second refill would double weight bytes;
  a valid tensor manifest can omit weights not reused, including second-visit
  K/V work, only when supported by the source.

Prefer direct PI destinations consumed by existing SP DMA kernels. A separate
copy path must charge both additional allocation and read/write traffic.
For compression, every MiB of wire bytes actually avoided provides at most
53.860791 ms of byte-time saving at this fit (**DIAGNOSTIC-ASSUMPTION**).
Exposed decode, copy and extra synchronization must cost less. Existing weights
are packed INT4; exact lossless codecs need measured ratios including scales,
headers and tails. Lower-bit quantization changes model quality and needs a
separate numerical experiment. RSP decoding needs a real SP/DMEM kernel graph;
the new builder rejects a bare RSP-decode price.

Residency choice is per exact tensor or layer. Rank candidate retained tensors
by avoided repeated PI service per *net persistent byte*, then let the timed
graph decide; a heuristic ranking is not the objective. Protect high-reuse
shared weights and source-important retained fragments before spending RDRAM
on route-specific experts. Keep expert backing within the actual SC64 SDRAM
map, including USB/save reservations. The local pinned
`n64-reference/flashcarts/sc64/source/fw/rtl/memory/memory_arbiter.sv:40-42`
and SC64 skill references distinguish SD-to-BRAM overlap from SD-to-SDRAM
gating by `pi_sdram_active`; do not assume all cart/SD work overlaps.

## Formulation and implemented core

### Variables, constraints and objective

Choose finite modes for slot count by pool, descriptor chunk, materialization
manifest (retain versus evict/reload), resident tensor set, legal issue
permutation, lookahead and copy/codec. For each candidate the existing
`cpsat.solve` chooses integer event start/end times and placement.

For event e with an explicitly supplied service duration:
`end[e] = start[e] + duration[e]`. Preserve every original compute dependency
and every route/address publication dependency. Unary CPU/RSP/SP-DMA/PI
claims use the existing no-overlap constraints. For each ring generation,
the next acquisition follows all declared final consumers; recurrent visits
remain in that consumer set. Shared readiness, expert readiness and joint
retirement are separate constraints.

Physical PI issue admission is explicit: each selected next hardware issue
follows the previous PI completion. Alternative issue permutations are
enumerated as fixed candidates. Merely permitting many CPU issue events
before a unary PI resource becomes free would invent a hardware request queue;
the builder does not do that. A future dynamic eligible-queue controller needs
its own measured launch/IRQ admission semantics.

Permanent ring arrays span every supplied compute root through the end event.
Slots are disjoint aligned slices of those arrays. Full resident tensors and
encoded staging are separate allocations; existing core, stack, kernel
scratch, DMEM and IMEM reservations come from `base_buffers` and the explicit
memory-space map. Source extents are required; no allocation size is inferred
from transfer count. A codec's additional working memory must be included.

For a budget B, minimize replayed time T subject to the entire footprint.
Sweep B or retain nondominated (reserved bytes,T) pairs. Report:

`freed = baseline_reserved - candidate_reserved`

`marginal_ms_per_MiB = (candidate_ms - baseline_ms) * 1048576 / freed`

The ratio is undefined for nonpositive savings. Compare against the same
model/scenario baseline; do not subtract a measured total from an optimistic
partial replay. Core-parameter allocation is the remaining budget after all
fixed, ring, resident and scratch allocations; increasing core work requires
new kernel events/prices.

The present resource model is unary, not a cumulative RI bandwidth simulator.
Do not attach a unary RDRAM claim to a whole slow PI interval: that falsely
excludes SP DMA throughout cart service. Future RI calibration must separate
bus occupancy from transfer elapsed time and encode actual arbitration or
conditional slowdown. Until then, carry measured occupancy brackets and
explicit contention assumptions. Fit no free coefficient to these held-outs.

### Landed interfaces and scope

- `ring_pipeline.py`: `RingBlock`, `RingConfig`, `descriptor_sizes`,
  `build_candidate`. It adds transfers/leases to a supplied compute DAG.
  Blocks identify exact tensor extents and consumers. Repeated materializations
  of one tensor pay repeated PI bytes. Descriptor splitting retains whole-block
  capacity; genuinely smaller blocks require a new exact consumer manifest.
  Configured lookahead counts streamed blocks, not resident weights.
- `cpsat.py`: `Candidate`, `compare_candidates`, `replay_solution`.
  Candidate comparison calls the existing solver, then Tick. Chosen positive
  resource orders and closed-lifetime alias gaps survive replay, which is
  independently schedule/placement checked. Native Tick is reported separately.
  Solver bound, status and optimal flag remain visible. A timed-out candidate
  does not imply the family was exhaustively optimized.
- `ring_physical_rows.py`: retains the brief's original rows and exposes a
  consistently default-relative denominator; CLI labels the scratch-relative
  reported saving separately instead of silently mixing the two baselines.
- `placement.py:reserved_bytes`: counts explicit physical storage once across
  generations, including alignment. Static reservations and actual packed
  address extent are separate report fields.
- `cpsat_interrupt.py`: event-price support added; its exact single-ISR domain
  is unchanged. Full-token repeated interrupts are not silently relaxed into
  that model.
- `analyze_ring_prefetch.py`: source-valid independent expert geometry and
  full-slot-release transformations, reproducible CLI, residual-price counts
  and correctly denominated utilization. The earlier hardcoded-three fix was
  already landed by the lane as `f39c74cc`; this work builds on it.

The manifest is a contract, not an automatic G3 extractor. `work_id` asserts
equivalent work; it does not prove tensor subrange coverage, numerics, ROM
addresses or hardware alignment. The next adapter must verify those from
source. Partial compute graphs remain partial. Missing required prices fail
closed in candidate search. Only the pre-existing, explicitly labelled
G3 diagnostic replay uses zero placeholders.

The finite-window optimizer reports makespan. The G3 analyzer reports a
two-token cadence. Neither proves asymptotic steady state. Extend the source
window and check startup amortization and cross-token generations before
reporting a stable per-token objective. Run global-`RING_SLOTS` configurations
in separate processes, not concurrent mutations within one interpreter.

### Verification

From `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python -m unittest codesign.tick_e2e.test_ring_pipeline codesign.tick_e2e.test_ring_cpsat codesign.tick_e2e.test_ring_recipe codesign.tick_e2e.test_cpsat codesign.tick_e2e.test_cpsat_interrupt codesign.tick_e2e.test_placement codesign.tick_e2e.test_token_sequence -q
git diff --check
```

Verified: 59 tests run, 53 passed and 6 pre-existing fixture-dependent skips;
19.933 seconds, with a clean diff check. The new tests all passed.

The tests include recurrent overwrite rejection, explicit second-visit refill
cost, descriptor tails without false memory savings, resident routing, permanent
array lifetime, actual PI admission, disjoint retirement groups, codec staging,
capacity infeasibility, missing-price rejection, source-policy cross-token
leases, Pareto dominance, alias-gap replay and the unsupported interrupt domain.
Several pre-existing visitor/linker tests need external fixture environment
variables and may be skipped; the new ring tests are self-contained.

Reproduce the source-policy comparisons:

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python -m codesign.tick_e2e.analyze_ring_prefetch --ring-slots 3 --dma-edge upper
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python -m codesign.tick_e2e.analyze_ring_prefetch --ring-slots 3 --expert-slots 2 --dma-edge upper
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python -m codesign.tick_e2e.analyze_ring_prefetch --ring-slots 2 --whole-slot-release --dma-edge upper
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python -m codesign.tick_e2e.analyze_ring_prefetch --ring-slots 4 --dma-edge upper
```

## Requested physical probes, routed through tensor64-lead

**P1 — attribution trace with a plain twin.** Record actual PI issue/completion,
shared/expert eligible and ready times, final-consumer releases, phase-three
entry/exit, layer wait begin/end, route publication and reason for no issue.
Separate PI-active time from eligible-but-idle time and from waits with no
eligible request. Count bytes and descriptors by recurrent group/visit.
Retain exactness, guards, input sequence, bank hash, ROM/ELF identity and DOM1
readback. Compare plain versus instrumented duration to quantify probe cost.

**P2 — matched-layout/control matrix.** Reserve identical full arenas and link
identical text addresses while selecting active slots and region-retirement
policy at runtime. Compare split versus full and two-slot retirement on/off;
then separately measure the released-allocation build. This separates scheduler,
address/layout, and actual footprint effects. Equal text padding alone is not
evidence that hot code maps to equal cache sets.

**P3 — service and contention attribution.** Reuse identical source/destination
addresses and transfer lengths with SP quiescent, the real runtime SP trace,
and controlled CPU traffic. Capture SP busy intervals and cache address/byte/
duration counters. Chunk trials additionally count refills by visit and all
issue/IRQ time. No added cost should be assigned to an unobserved service just
to match a total.

## Ordered mechanical continuation for nl-tick-cpsat

1. Run the focused tests and the default/split/two-slot commands above. Confirm
   the receipt's cadence, residual missing-price count and policy, not merely
   default agreement. Keep this file's evidence labels.
2. Integrate the hardware turn-2 opt-in prices in your owned catalog/bracket
   files. Reconcile every newly priced event by operation/shape; retain the
   attention term unpriced until its independent probe arrives. Freeze each
   price manifest before any held-out comparison.
3. Build the G3 adapter into `RingBlock` manifests from exact expanded kernel
   consumers and byte offsets. Include scales, alignment, second visits,
   SP/DMEM/IMEM scratch and linked RDRAM ledger. Test that default traffic and
   allocation reconcile with the source and that every required subrange/
   consumer is covered. A missing repeat must fail a test.
4. Enumerate shared/expert counts 2/3/4, descriptors 16/32/64 KiB, bounded
   lookahead and legal issue permutations; prune capacity and dependency-cycle
   failures with explicit reasons. Add retained tensor subsets and real codec
   measurements as separate candidates. Start with short windows and bounded
   solve time; report FEASIBLE/UNKNOWN and objective gaps instead of claiming
   global optimum. Extend the window to check cadence stability.
5. Produce a Pareto table with net reserved bytes, Tick time, same-model
   ms/MiB, PI bytes/descriptors, resource utilization, solver bound/status,
   missing-service counts and assumptions. Reprice the enlarged resident core
   before recommending a final architecture.
6. Join P1-P3 receipts to exact configurations; evaluate frozen predictions on
   genuinely held-out runs. The intended acceptance is less than 3% error on
   each held-out configuration, not an average dominated by default. Record
   failed predictions and update mechanisms, not held-out correction factors.

## Ranked configurations for the console seat

These are **DIAGNOSTIC-ASSUMPTION** candidates ranked by information gained and
plausible net memory value, not promised measured speed. The lead routes them;
this thread did not operate the console.

1. **Split 3-shared/2-expert, independent shared readiness and eligible issue
   ordering**, with the P2 same-layout control and P1 trace. Keep the same
   last-consumer fences. Target the existing 495,280 B sampled saving
   (**MEASURED-PHYS** historical footprint); determine whether PI-idle gating,
   consumer readiness or layout actually explains the regression.
2. **Two full slots with region retirement enabled**, compared to the same
   binary/arena with full-slot retirement. This directly isolates the known
   physical-policy confound. The simulated release-policy benefit is only
   15.338347 ms (**SIM-UNVALIDATED**), so a large physical recovery would expose
   another missing mechanism.
3. **Three versus four 32 KiB direct-consume chunk slots**, after the exact
   manifest exists, with explicitly retained recurrent tensors and the same
   total RDRAM/core budget. Their staging is 98,304 versus 131,072 B
   (**DIAGNOSTIC-ASSUMPTION**), not total footprint. Reject any candidate whose
   apparent saving omits repeated PI bytes, SP/DMEM staging or codec scratch.
