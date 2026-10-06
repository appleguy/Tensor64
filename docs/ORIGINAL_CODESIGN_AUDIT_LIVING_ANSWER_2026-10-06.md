# Original Tensor64 co-design audit — living answer

**Status date:** 2026-10-06
**Purpose:** systematically answer the source-driven co-design questions that opened the 2026-10-06 audit thread, while preserving the current Tensor64 priority: physical N64/SummerCart64 characterization, reusable simulator fidelity, N64-native architecture search, and training/evaluation.

This document is a **living answer**. Update it when source inspection, physical runs, simulator validation, or training results materially change a conclusion. Do not silently replace older conclusions: note what changed and why.

The opening audit was framed around Falcon-H1-90M and asked, in effect:

> Given everything Tensor64 knows about the physical Nintendo 64, what is still missing from the co-design system that prevents it from discovering and executing the fastest schedule the hardware can support?

Falcon-specific latency optimization is now paused. The questions remain valuable because they expose whether the simulator faithfully represents the machine. Findings below should therefore be generalized whenever possible rather than turned into Falcon-only optimization work.

## Status key

- **Confirmed:** source and/or physical evidence is strong enough to act on.
- **Partial:** material evidence exists, but important uncertainty remains.
- **Open:** not yet answered well enough to drive architecture decisions.

## Executive answer so far

The co-design system is already useful as a structured projection model, but it is **not yet a fully validated architecture-selection simulator**. The first audit pass found four high-confidence implementation/measurement problems; the software-side portions are now substantially closed, while replacement physical evidence remains incomplete:

1. **Primitive-boundary enforcement is fixed (`3c36e81`):** the DAG separates compute-only RSP work from explicit SP DMA and calibration now rejects composite evidence for a compute-only node. A compute-only physical RSP probe is still missing.
2. **Wait/invalidate semantics are fixed and physically rerun (`cff0ebd`):** the primitive now means only a drained RSP barrier plus cache invalidation, with 18 accepted rev4 observations over six sizes.
3. **Boolean contention locking is replaced (`3f80fb0`, `6dfa7ce`, `ac0e3ea`, `1d722d6`):** the scheduler now consumes pairwise physical policies. CPU↔SP remains serialized from measured evidence; PI↔SP may overlap with measured slowdown intervals; CPU↔PI remains conservatively serialized because it has not been measured.
4. **CPU probe implementation fidelity is fixed and physically rerun (`8b64890`, `2192158`):** quantization and affine epilogue probes now mirror default runtime arithmetic/layout/cache ownership. Rev4 measurements are retained separately from rev3 rather than silently replacing its legacy semantics.
5. **Held-out validation now fails closed (`805d94b`):** a validation artifact must reproduce its claimed calibration from the exact fit records, reproduce its prediction from that calibration, and prove physical validation run IDs are disjoint from calibration input before reporting node/wall residuals. Real composed held-out physical schedules still need to be collected.
6. **Candidate resource rooflines now have a timing-free artifact (`bebbb7c`):** every canonical Chakra plan can emit exact PI bytes, SP-DMA bytes by direction, RSP MACs/commands, explicit CPU byte-work classes, capacity/slack, and dependency/synchronization depth. Because today's plans are semantic-op plans rather than whole-model token schedules, token-normalized totals require an explicit model-level invocation multiplier rather than being guessed.

Separately, the physical PI frontier is now strong evidence for a model-level cartridge-traffic roofline. The clean constrained frontier selected PI timing `LAT=5, PWD=7, PGS=15, RLS=1`, with sustained burn-ins around **11.982 MB/s decimal**. Any candidate architecture whose required cartridge traffic is known can therefore be rejected or bounded before full implementation.

## 1. Does the simulator model real physical operations, or abstractions that accidentally double-count / omit work?

**Status: Confirmed semantic hazard; current source now fails closed. Compute-only RSP physical calibration remains open.**

### Current answer

The source audit found a **measurement/composition mismatch**, not an unavoidable double-count in the current intended DAG.

`codesign/tensor64_codesign/chakra_plan.py` emits separate nodes for:

- `SP_DMA_ACTIVATION_TO_DMEM`;
- `SP_DMA_WEIGHT_TO_DMEM`;
- `RSP_GEMV_CHUNK`;
- `SP_DMA_GROUP_DOT_TO_RDRAM`.

However, the physical cost benchmark for `RSP_GEMV_CHUNK` calls `gemv_i4v_submit(...)`, waits for completion, and explicitly labels its work boundary:

`gemv_command_including_internal_sp_dma`.

The corresponding RSP microcode in `benchmarks/n64/rsp/rsp_gemv_i4v.S` performs activation DMA-in, weight DMA-in/prefetch, output DMA-out, and internal DMA waits itself.

The current plan, however, labels each `RSP_GEMV_CHUNK` node as `rsp_vector_dot_compute_only`. Its explicit SP-DMA nodes are therefore semantically correct **if and only if** the RSP cost model is also compute-only. The rev3 physical observation does not satisfy that contract because it measures the composite command.

Before commit `3c36e81`, `build_cost_calibration()` grouped direct primitive records by event kind without filtering them against the plan's work boundary. A composite RSP fit could therefore produce an artifact whose top-level status said `calibrated`; the later `validate_cost_calibration()` boundary check would reject it when used with the current annotated plan. Older generated plans/calibrations in `codesign/results/` also demonstrate the historical hazard: some persisted artifacts contain no work-boundary metadata at all.

Commit `3c36e81` closes that contract gap for new artifacts. Every primitive present in a plan must now declare exactly one supported work boundary, and only observations with that exact boundary are eligible to fit its model. Composite RSP measurements remain retained evidence but are reported under `excluded_evidence.incompatible_work_boundary_counts`, leaving `RSP_GEMV_CHUNK` incomplete rather than silently pricing the compute-only node.

### Implication

The composition contract is now mutually exclusive in software, but the physical evidence required by that contract is incomplete. Two valid measurement/modeling directions remain possible:

- calibrate an **end-to-end RSP command** primitive and remove the internal SP-DMA nodes from the cost sum while retaining them only as dependency/resource annotations; or
- calibrate **compute-only RSP work** separately from explicit SP-DMA primitives.

The second form is more reusable for architecture search, but requires a benchmark that isolates vector compute from DMA.

### Evidence

- `codesign/tensor64_codesign/chakra_plan.py`: explicit SP-DMA and RSP compute nodes.
- `benchmarks/n64/bench.c`: `RSP_GEMV_CHUNK` physical timing boundary is `gemv_command_including_internal_sp_dma`.
- `benchmarks/n64/rsp/rsp_gemv_i4v.S`: activation, weight, and output DMA are implemented inside the command.

### Next work

The immediate boundary-enforcement work is complete. The remaining RSP task is physical: add a compute-only RSP probe (or deliberately redesign the plan around an end-to-end composite command) and then validate held-out composition. Continue auditing every primitive against its benchmark/runtime implementation so nested work remains explicit and machine-checkable.

## 2. Are the direct-cost primitives valid measurements of the runtime operations they claim to represent?

**Status: Partial; PI/SP and corrected CPU primitives now have rev4 silicon data, while compute-only RSP calibration remains open.**

### PI slab fetch

**Assessment: high confidence within the measured transfer regime.**

The rev3 physical cost run includes checksums, guard bytes, raw counters, source-boundary-safe chunking, and sizes through 262,144 bytes. The 221,184-byte point is directly measured and repeatable.

The independent PI frontier further establishes a clean constrained profile at `5/7/15/1`, with multiple long/random burn-ins around 11.982 MB/s decimal.

Count-to-seconds conversion now has an accepted external calibration: `t64:count_calibration:v1:3ff7f99a72e857d4ea29200f` estimates 46,875,216.65783471 ticks/s with conservative bounds, and current-profile rev4 artifacts bind it through `t64:count_clock_binding:v1:668f638c3f3679cb18735deb`. Raw Count ticks remain the primary physical evidence; seconds are a derived view explicitly tied to that binding.

### CPU activation quantization

**Assessment: rev3 physical evidence is implementation-mismatched; rev4 now measures the default runtime form on physical silicon.**

The historical rev3 benchmark used uncached source/group-sum storage and `source / scale` through a benchmark-local nearest-even helper. The default runtime instead reads a cached FP32 source, writes cached group sums and an activation scale, writes the RSP-facing INT16 activation through an uncached buffer, and quantizes with `inverse = 1/scale` followed by `lrintf(x * inverse)`.

Commit `8b64890` changes the cost primitive to that runtime form: the same two-pass max/quantize structure, reciprocal multiply, `lrintf`, clamp, per-group local sum, default cached/uncached ownership, and activation-scale write are now inside the timed interval. The accepted rev4 physical run measures three samples at each of 388, 1,552, and 3,104 logical byte-work units. Its first-pass affine slope is about 6.79 ticks/unit versus about 21.03 in the retained rev3 fit, a large implementation-sensitive delta that is exactly why rev3 must not be silently relabeled.

One modeling caveat remains deliberately explicit: the calibration feature named `bytes_rw` is a logical footprint proxy, not literal memory traffic. The FP32 source is scanned twice, and the scalar activation-scale write is not represented in the current feature value. That feature-definition issue should not be confused with the now-correct benchmark implementation.

### RSP GEMV chunk

**Assessment: physically real command timing, but not a compute-only primitive.**

The measured command includes internal SP DMA. The first 2,048-MAC sample in the rev3 run is also a large outlier (~2,893 ticks versus ~1,462 and ~1,466 ticks for the next two samples), so a two-size affine fit is fragile without an explicit warm/cold-state model.

### CPU RSP wait + invalidate

**Assessment: rev3 evidence is invalid as one homogeneous family; rev4 now physically measures the corrected drained-wait-plus-invalidate boundary.**

The historical rev3 small 64/128-byte samples were measured immediately after submitting a real RSP GEMV and therefore included remaining RSP command execution plus invalidation. The 24,576-byte Falcon-scale sample instead called `rspq_wait()` before the timed region, then timed another drained `rspq_wait()` plus cache invalidation. Those rows were different physical operations and should never have shared one fitted event kind.

Deeper plan inspection showed that the execution DAG does not actually need a second “pending wait” CPU primitive. Its `CPU_RSP_WAIT_AND_INVALIDATE` node depends on completion of the modeled RSP/output work and declares `drained_rsp_wait_plus_invalidate`. Pending RSP execution belongs in the upstream RSP/composite operation and dependency chain.

Commit `cff0ebd` makes that meaning exclusive end-to-end: the benchmark no longer submits a second GEMV before the small wait measurements, all sizes time only a drained `rspq_wait()` plus invalidation, and both extractor and calibration contracts reject `pending_rsp_wait_plus_invalidate` for this event kind. The accepted rev4 physical run now provides 18 observations over six sizes from 128 through 24,576 bytes. Its first-pass affine uncertainty is 112 ticks versus 373 in the retained mixed-semantic rev3 fit; rev3 remains historical evidence only.

### CPU affine epilogue

**Assessment: rev3 physical evidence is implementation-mismatched; rev4 now physically measures the default packed/tiled runtime path.**

The historical rev3 probe used separate int32-dot, BF16-scale, and BF16-bias arrays and a simple row/group loop. The default runtime instead reconstructs int32 dots from planar lo/hi 16-bit halves, reads scale+bias from packed 32-bit metadata, traverses group-major storage in 32-row tiles, and begins CPU consumption after RSP/PI-produced buffers have been invalidated from cache.

Commit `2192158` rewrites the cost primitive around that exact representation and traversal. The fixture now packs the same dot planes and metadata words, enters the timed loop with metadata/dots in a DMA-like cold-cache ownership state, leaves group sums and activation scale as cached CPU state, and executes the same 32-row/group-major arithmetic structure. An untiled logical reference outside the timed interval verifies every output bitwise; a mismatch marks the benchmark incomplete rather than emitting a trusted cost. Rev4 small-shape logical footprints are correspondingly corrected from 392/776 to 388/772 bytes; the 768x8 shape remains 52,256 bytes.

The accepted rev4 physical run now measures three samples each at 388, 772, and 52,256 logical byte-work units using that corrected representation. The first-pass affine slope is about 3.82 ticks/unit versus about 3.92 in the retained rev3 fit, while the small-shape intercept behavior changes substantially. The old rev3 rows remain evidence for their synthetic implementation and are not silently relabeled.

### Evidence

Primary physical run:

`benchmarks/n64/results/physical-sc64/20261005-2232--0700-cost-primitives-schema17-rev3-post-reset/telemetry.txt`

PI frontier:

`benchmarks/n64/results/physical-sc64/20261005-232652--0700-pi-frontier-canonical-b0f3b3f-self-contained/`

## 3. Which costs are nonlinear, alignment-sensitive, state-dependent, or otherwise poorly represented by a single affine fit?

**Status: Partial.**

### What the current physical evidence actually establishes

- **PI size scaling is close to linear in the rev3 path.** Median lower-bound ticks/byte fall only from about 3.968 at 1 KiB to 3.922 at 256 KiB. The benchmark does expose discrete chunking — the 65,536-byte observation required two chunks because of its source position / 64 KiB boundary — but this data set by itself does **not** prove a large boundary penalty. Alignment, 2 KiB SC64 source-row effects, and boundary penalties still require targeted matched A/B measurements rather than being assumed nonlinear.
- **RSP GEMV is demonstrably state-dependent.** Rev4 preserves the same effect at broader sizes: at 2,048 MACs, sample 0 is about 3,449 ticks while the mean of samples 1–2 is about 1,597 ticks, roughly a +116% cold-first penalty. The rev4 command rows remain composite `gemv_command_including_internal_sp_dma` evidence and therefore do not fit the compute-only plan node.
- **SP DMA has both startup/state effects and measured alignment classes.** Rev4 measures activation, weight, and output transfers at seven sizes from 32 B through 2,048 B, with three samples in each of two exact `rdram_mod_16` classes and `rsp_dmem_mod_16=0`. The calibration now preserves these classes as monotone piecewise surfaces rather than collapsing them into one affine line. The current five Falcon candidates require only directly measured `(size, alignment)` points.
- **CPU cache/coherency is categorically state-dependent by construction.** Cached versus uncached aliases, writeback/invalidate direction, working-set size, and whether the producer has already drained change the physical operation being measured. The mixed `CPU_RSP_WAIT_AND_INVALIDATE` family is a concrete example, not merely a theoretical concern.
- **Epilogues/quantization require implementation features, not only bytes R/W.** Rev4 now fixes the benchmark/runtime implementation mismatch, but a single scalar `bytes_rw` feature still cannot by itself encode two-pass quantization traffic, cached/uncached ownership, packed-layout traversal, or cold/warm cache state. Rev3 measurements remain tied to their older implementations.

### Simulator consequence

`calibration.py` now uses `piecewise_monotone_transfer_surface_v1` for PI and SP-DMA events: exact alignment buckets, empirical monotone envelopes, piecewise-linear interpolation only inside measured size support, and no extrapolation. CPU work classes remain affine over their measured feature ranges, so their scalar feature definitions can still miss cache/state or arithmetic structure inside the domain.

The remaining model-shape work is therefore selective rather than universal: preserve transfer surfaces, add explicit state/categorical structure where held-out residuals demand it, and establish a true compute-only RSP model before fitting the current plan.

### Next work

Construct held-out sweeps specifically designed to detect breakpoints: transfer size, alignment, 2 KiB/64 KiB crossings, DMEM tile count, cache working set, and cold/warm command state.

## 4. Does the scheduler model overlap and shared-resource interference realistically?

**Status: Partial; pairwise physical contention is now modeled, with conservative fallback where evidence is missing.**

### Current answer

The original audit finding was correct for the pre-fix scheduler: every CPU, PI DMA, and SP DMA node carrying the shared RDRAM-service group acquired one exclusive contention lock, forcing universal serialization. That implementation has now been replaced.

The current path is evidence-driven:

- `calibration.py` summarizes complete physical overlap captures into explicit resource-pair models and retains overlap fractions plus median/worst slowdown intervals;
- CPU↔SP is classified `physical_serialize` when measured overlap credit is negligible;
- PI↔SP is classified `physical_concurrent_slowdown` when the physical capture demonstrates strong overlap, with separate estimate and upper slowdown multipliers;
- CPU↔PI is `conservative_serialize_unmeasured` because no direct physical probe exists;
- any partially characterized or unmeasured pair fails closed to serialization rather than inheriting behavior from another pair.

`scheduler.py` now enforces exclusive nonpreemptive use of each individual resource, then consults the pair model only for nodes in the same contention group. A measured concurrent pair can overlap; all other same-group pairs serialize. Slowdown is applied by a fixed-point pass only to nodes whose scheduled intervals actually overlap a physically concurrent pair. Dependency-forced PI→SP sequences therefore pay no artificial contention penalty. Shared contention busy time is reported as the union of active intervals rather than double-counting overlapped resource durations.

### Physical evidence driving the model

The complete schema-16 overlap capture at

`benchmarks/n64/results/physical-sc64/20261005-211645--0700-resource-overlap-schema16-rev2-final-autorun-pi5-7-15-1/`

shows qualitatively different regimes. Using medians from the five samples at each level:

| Pair | Shape | Isolated-sum ticks | Combined wall ticks | Combined / isolated sum | Interpretation |
|---|---:|---:|---:|---:|---|
| CPU RDRAM + SP DMA | 8 KiB CPU + 4 KiB SP | 34,023 | 33,974 | 0.999 | almost serialized |
| CPU RDRAM + SP DMA | 64 KiB CPU + 16 KiB SP | 253,728 | 254,083 | 1.001 | almost serialized |
| CPU RDRAM + SP DMA | 256 KiB CPU + 32 KiB SP | 982,178 | 984,842 | 1.003 | almost serialized |
| PI + SP DMA | 4 KiB + 4 KiB | 18,937 | 16,305 | 0.861 | substantial overlap; wall ~= PI alone |
| PI + SP DMA | 16 KiB + 16 KiB | 70,402 | 64,708 | 0.919 | substantial overlap; wall ~= PI alone |
| CPU work + RSP | benchmark pair | 390,000 | 330,891 | 0.848 | partial overlap |

A useful normalized discriminator is overlap credit as a fraction of the shorter isolated task: `(A + B - mixed_wall) / min(A, B)`. On the physical capture, CPU↔SP reaches only `49/2573` (~1.9%) at its most overlapping measured level and is effectively zero at the other two, while PI↔SP retains at least `658/659` (~99.85%) of the shorter task as overlap. The PI/SP slowdown itself is small but nonzero: the observed worst-case multiplier is about 1.00025× for PI and 1.0188× for SP in the measured domains.

Commits `3f80fb0` and `6dfa7ce` turn those observations into pairwise physical policy/slowdown artifacts. Commit `ac0e3ea` replaces the scheduler's universal contention mutex with those pair policies, and `1d722d6` limits slowdown charges to actual scheduled overlap participants using a convergent fixed-point reschedule. The focused Phase-4 suite passes 13 tests, and the broader portable gates pass 7 + 9 + 17 tests on the committed snapshot.

### Safety and remaining limitations

The scheduler still refuses to turn partial contention evidence into a formal candidate winner. `contention_calibration_status` is derived from the pair entries themselves, not trusted from a summary string; `compare_predictions()` names a winner only when every required pair is physically modeled and the status is therefore `physical_validated`. With CPU↔PI currently unmeasured, present comparisons remain unresolved even though measured PI↔SP overlap is now used in schedule construction.

The next physical work is therefore narrower and more useful than “replace the mutex”:

- measure CPU↔PI directly across model-relevant transfer/working-set shapes;
- extend CPU↔SP and PI↔SP beyond the current two/three levels, including alignment and cache-state dimensions;
- characterize CPU↔RSP under low/high RDRAM intensity rather than treating the existing compute-overlap pair as universal;
- measure representative three-resource combinations to test whether pairwise composition is sufficient;
- hold out composed schedules and compare predicted versus observed wall time before promoting the simulator to architecture-selection authority.

## 5. Are there materially better schedules than the current Falcon/projection schedule?

**Status: Open as a Falcon-specific optimization question; active only in generalized form.**

The current program should not spend time discovering a faster Falcon-only schedule. The generalized question is instead:

> Which execution forms repeatedly win across candidate N64-native model geometries?

The simulator must first correct primitive boundaries and overlap semantics; otherwise schedule search risks optimizing modeling artifacts.

### One physically demonstrated schedule-class win: multi-position weight reuse

The physical Falcon reference provides a useful architecture-independent example even though Falcon optimization is paused. Its 14-position prefill consumed about one full model stream (51,240,960 PI bytes total) while computing all 14 positions, rather than streaming that payload once per position. The measured prefill wall interval was 1,240,450,885 Count ticks, or about 88.60M ticks / 1.890 nominal seconds per position when amortized across 14 positions. PI traffic amortizes to only about **3.66 MB per position**, versus ~51.24 MB for the historical single-position decode step.

This does **not** mean ordinary autoregressive decode can batch unknown future tokens. It does establish that weight reuse can move the machine into a very different resource regime when the model/execution algorithm exposes multiple known positions or candidates at once. For N64-native model design, this makes multi-token verification, speculative/draft structures, block/recurrent updates, or other forms that create reusable-weight work worth evaluating as architecture variables rather than mere runtime tricks.

Useful generalized schedule dimensions include:

- cartridge prefetch distance and slab size;
- CPU/RSP ownership boundaries;
- double-buffer depth;
- SP-DMA ordering;
- batching / multi-position weight reuse and the algorithmic mechanism that makes positions available;
- recurrent-state residency;
- vocabulary-head placement and access strategy;
- conditional/random versus sequential weight fetch.

## 6. What are the real PI / SummerCart64 limits, and how should they constrain model architecture?

**Status: Partial, with a strong sustained-throughput result.**

### Current answer

For the tested console/cart and constrained frontier, `LAT=5, PWD=7, PGS=15, RLS=1` survived the canonical clean run and neighborhood/random burn-ins. Sustained measured service is approximately **11.982 MB/s decimal** at the stored nominal Count rate.

This is already architecture-changing evidence: cartridge bytes per generated token must be a first-class model metric.

For the historical dense Falcon stream, the deployed payload was about 51.24 MB/token, implying a PI-service floor of roughly 4.28 s/token at this sustained ceiling. This historical bound is useful only as a calibration example; new N64-native architectures should be designed to reduce required bytes/token through smaller active parameter sets, reuse, sharing, recurrence, conditional access, or other structural choices.

### Still open

- exact small-transfer and alignment curves;
- SC64 2 KiB source-row behavior;
- 64 KiB decode/boundary cases;
- random-access penalties at model-relevant request sizes;
- simultaneous PI/RDRAM/CPU/SP-DMA interference;
- long-term reliability margin and environmental sensitivity;
- external Count-rate calibration.

## 7. Are tensor packing and memory layout modeled as genuine optimization variables?

**Status: Confirmed limitation; useful legality/accounting infrastructure exists.**

The current projection tooling carries explicit layout identifiers and computes bytes, grouping, RSP DMEM allocation, RSP IMEM fit, and RDRAM working-set constraints. That is useful infrastructure, but source inspection shows that the present mapping search is substantially narrower than a true layout search.

`onnx_projection.py` fixes the audited workload to the Falcon projection shape and deployed representation: 768x512, group size 64, `uint4_group_affine_bf16_scale_bias`, group-major 8-row blocks, 16 lanes of four nibbles, and 16-byte alignment.

`timeloop_adapter.py` then requires exactly eight 64-value groups, the audited SIMD8 / 32-row RSP kernel, and the same deployed pack representation. Its generated candidate space principally varies `command_rows`; it validates factorization, traffic, DMEM/IMEM legality, and RDRAM capacity, but does not search alternative group sizes, metadata packing, row/column order, slab organization, or kernel/layout co-design. Timeloop also explicitly excludes PI service, physical contention/timing, CPU quantization/group sums, and the CPU affine epilogue from its current contraction model.

So the current system should be described as **layout-aware and layout-validating, but not yet layout-optimizing**. A `layout_id` records identity/provenance; it does not by itself make layout a searched variable.

The simulator still needs first-class support for architecture-dependent choices such as:

- metadata packing;
- group size;
- row/column ordering;
- cartridge slab boundaries;
- source alignment and 2 KiB/64 KiB crossing avoidance;
- DMEM tile geometry;
- interleaving scale/bias/state with weights;
- cached versus uncached CPU views;
- buffer lifetime/reuse.

The physical ladder should provide cost surfaces that make these choices measurable rather than heuristic.

## 8. Are CPU quantization and epilogue costs modeled faithfully, and can they move to a better execution form?

**Status: Partial; production-form baseline probes now have rev4 physical measurements, but alternative CPU/RSP/fused execution forms remain untested.**

The rev4 benchmark now has faithful default-runtime forms for activation quantization (`8b64890`) and CPU affine epilogue (`2192158`), and both have accepted physical measurements in the `cpu_rsp` scope. That closes the implementation/layout/cache-state prerequisite for a meaningful CPU baseline. It does **not** yet answer whether the CPU is the best owner, because alternative execution forms have not been compared under a common numerical contract.

Generalized experiments should include:

- exact packed-metadata CPU epilogue;
- cached and uncached source variants;
- fixed-point / BF16 / integer accumulation forms where a candidate model permits them;
- fused RSP epilogue shapes;
- quantization fused with preceding normalization/mixer work where possible;
- cost per output element and per group, not only bytes R/W.

For new architectures, “bit exact to Falcon” is not a requirement; each candidate should define its own numerical contract and quality tolerance.

## 9. Is the RSP kernel close to the machine's useful limit, and what kernel shapes should the architecture target?

**Status: Partial; efficient structure is source-confirmed, proximity to a compute roofline is not established.**

The current `gemv_i4v` kernel is a serious, hardware-shaped implementation rather than a placeholder. Source inspection confirms a 64-value activation group loaded into eight vector registers, 32-row weight chunks, four 8-row blocks per chunk, 1,024-byte ping-pong weight buffers, asynchronous next-chunk prefetch, and 128-byte output DMA per chunk. The kernel keeps vector multiply/accumulate work between explicit DMA synchronization points, and the codebase also contains batch-2/multi-position variants intended to reuse unpacked weights. These are exactly the kinds of shapes an N64-native architecture can exploit.

What the evidence does **not** establish is how close this is to the RSP vector unit's arithmetic ceiling. The physical `RSP_GEMV_CHUNK` primitive times `gemv_i4v_submit()` through observed drain and explicitly includes activation/weight/output SP DMA, RSPQ command overhead, DMA waits, packed-nibble unpacking, vector arithmetic, and tail/control work. Repository docs likewise warn that `rsp_ticks` is CPU-observed RSP/GEMV latency, not pure arithmetic cycles. Older peak-throughput statements in planning/handoff docs are therefore theoretical context, not a measured efficiency ratio for this kernel.

This distinction matters for model co-design: we can already favor dimensions that are multiples of the observed 8-lane / 32-row / group-64 efficient path, but we should not freeze those dimensions as globally optimal until compute-only, DMA-only, and alternative-tile measurements separate the causes.

Needed evidence:

- compute-only vector inner-loop throughput;
- DMA-only matched transfers;
- chunk/tile sweep across DMEM occupancy;
- tail costs;
- instruction-mix variants;
- batch-1/2/4 weight-reuse curves;
- output/metadata fusion tradeoffs;
- IMEM and DMEM pressure.

The architecture search should prefer dimensions that map onto empirically efficient RSP tiles rather than assuming arbitrary matrix geometry has the same cost per MAC.

## 10. What independent lower bounds can we place on end-to-end latency?

**Status: Partial.**

A trustworthy lower bound should be the maximum of independently justified resource floors, not the simulator's own prediction.

Current useful floors include:

1. **PI traffic floor:** required cartridge bytes / sustained physical PI service rate.
2. **RSP compute floor:** not yet isolated well enough; needs compute-only calibration.
3. **SP-DMA floor:** total mandatory DMA bytes under a calibrated transfer model, accounting for unavoidable serialization.
4. **CPU floor:** irreducible CPU-only work under exact data representation/cache state.
5. **memory-capacity/lifetime constraints:** schedules that require impossible simultaneous residency are invalid regardless of nominal compute rate.
6. **dependency floor:** recurrence, causal attention, synchronization, and ownership transitions can impose serial chains even when resources are otherwise free.

For the historical Falcon dense stream, the physical reference step reports 51,240,960 PI bytes consumed and 216,228,265 total Count ticks. Combining that byte count with the independently qualified ~11.982 MB/s sustained PI frontier gives a nominal PI-only floor of **4.2765 s/token**, or about **200.46M Count ticks** at the stored nominal 46.875 MHz Count rate. The observed step is nominally **4.6129 s/token**, so the independent PI floor accounts for about **92.7%** of the observed wall interval and leaves only about **15.77M ticks / 0.336 s** above that floor.

This comparison can now use the accepted external Count calibration rather than only the nominal rate; the calibrated estimate is extremely close to 46.875 MHz, so the historical conclusion is unchanged. The stronger statement is structural and does not depend on the co-design simulator: the measured bytes/token and independently measured PI service envelope already place the historical dense representation very near a PI resource bound. That falsified the former ~1 s/token target for that representation. The important generalized use of this technique is to compute the same resource-floor vector for every prospective model manifest before implementation.

## Ranked next work from this audit

1. **DONE 2026-10-06:** enforce mutually exclusive physical primitive work boundaries in calibration; mismatched composite evidence is excluded and leaves the model incomplete (`3c36e81`).
2. **DONE 2026-10-06:** remove pending RSP execution from `CPU_RSP_WAIT_AND_INVALIDATE`; it now exclusively means drained barrier + cache invalidation (`cff0ebd`), and the accepted rev4 run supplies 18 corrected physical observations.
3. **DONE 2026-10-06:** implement production-form CPU quantization and packed/tiled affine-epilogue probes (`8b64890`, `2192158`) and collect their accepted rev4 physical baselines. Rev3 remains separately retained historical evidence.
4. **DONE 2026-10-06:** replace the universal RDRAM contention mutex with measured pairwise policies and overlap-specific slowdown intervals (`3f80fb0`, `6dfa7ce`, `ac0e3ea`, `1d722d6`). CPU↔PI and higher-order interference measurements remain open, so candidate ranking still fails closed.
5. **DONE 2026-10-06 for the current five candidates:** PI/SP-DMA use alignment-aware monotone piecewise surfaces over the accepted rev4 grid; every currently required transfer point is directly measured and extrapolation remains forbidden.
6. Isolate RSP compute-only throughput and tile/tail behavior.
7. **FOUNDATION DONE 2026-10-06 (`805d94b`):** strict held-out validation/reproducibility/leakage checks are implemented. Still collect composed physical schedules excluded from fitting and use them to measure prediction error.
8. **FOUNDATION DONE 2026-10-06 (`bebbb7c`):** timing-free per-plan candidate rooflines now report exact resource work, memory capacity/slack, and synchronization depth. Whole-model candidate manifests still need to aggregate semantic-op invocations and persistent state before bytes/token and state/token claims are complete.
9. Use candidate manifests to generate shape-faithful synthetic physical probes before checkpoints exist.
10. Feed physical resource floors and training-quality results into the model Pareto frontier.

## Change log

### 2026-10-06 — initial living answer

- Reconstructed the ten opening audit questions.
- Initially suspected RSP/SP-DMA double counting; deeper source audit corrected this to a measurement/composition mismatch: the current DAG declares compute-only RSP work, while rev3 physically measures a composite command including SP DMA.
- Closed the calibration contract gap in `3c36e81`: present plan primitives require explicit work boundaries and only exact-boundary observations can fit them; composite evidence is retained but excluded from incompatible node fits.
- Source-confirmed mixed historical semantics in `CPU_RSP_WAIT_AND_INVALIDATE`; deeper DAG inspection showed pending execution belongs upstream rather than in a second CPU cost primitive.
- Closed the semantic split in `cff0ebd`: all benchmark sizes now measure only drained barrier + invalidate, and pending wait boundaries are rejected by extractor/calibration contracts. 43 relevant tests passed and the cost-primitives ROM built successfully; new physical rev4 timing is still pending.
- Closed the CPU-probe implementation mismatch: `8b64890` makes activation quantization match the default runtime arithmetic/ownership, and `2192158` makes the affine epilogue use runtime planar-dot packing, packed BF16 metadata, 32-row traversal, DMA-like cache state, and an independent correctness oracle. The staged epilogue checkpoint passed 33 extractor + 10 Phase-4 tests and built the N64 ROM; physical rev4 data remains pending.
- Recorded that quantization `bytes_rw` is still a logical feature proxy rather than literal traffic, because the source is scanned twice and the scalar scale write is outside the current feature accounting.
- Source-confirmed the historical exclusive contention-group lock, then replaced it with pairwise physical policies. `3f80fb0` derives policies from physical overlap credit, `6dfa7ce` retains median/worst slowdown intervals, `ac0e3ea` schedules measured-concurrent pairs while serializing unmeasured pairs, and `1d722d6` charges slowdown only to actual overlap participants.
- Quantified the existing schema-16 physical overlap capture: PI+SP overlaps strongly (>=658/659 of the shorter isolated task hidden), CPU-RDRAM+SP is effectively additive (<=49/2573 overlap credit), and CPU+RSP partially overlaps. CPU↔PI remains unmeasured.
- Source-confirmed that the current Timeloop/mapping path is layout-aware but fixes Falcon group-64/T64F packing and primarily searches command-row tiling rather than general layout space.
- Added strict held-out physical validation in `805d94b`: calibration and prediction artifacts must reproduce from their declared inputs, validation run IDs must be disjoint from fit records, complete plan-node coverage is required, and node/wall residuals retain uncertainty/domain status.
- Added timing-free candidate resource rooflines in `bebbb7c`: exact PI/SP-DMA/RSP/CPU work, capacity/slack, and synchronization depth are now machine-readable. The artifact deliberately refuses implicit per-token normalization until a model-level manifest supplies an explicit invocation count.
- Hardened the scheduler safeguard: validation status is derived from individual pair evidence, and candidate comparison remains unresolved until every required contention pair is physically modeled.
- Source-audited the RSP GEMV structure and narrowed the claim: efficient DMA-overlapped tiling is established, but proximity to a pure RSP compute roofline is not.
- Quantified the independent historical PI lower bound: 51,240,960 PI bytes at the ~11.982 MB/s physical frontier implies ~200.46M nominal Count ticks versus 216.23M observed, about 92.7% of wall time.
- Refined the nonlinearity assessment from physical samples: rev3 PI size scaling is nearly linear on its tested path; RSP has a clear first-sample state effect; small SP DMA is fixed/startup dominated but alignment effects remain unmeasured.
- Added physical evidence for the generalized schedule question: 14-position prefill amortized one ~51.24 MB weight stream to ~3.66 MB PI traffic per position, demonstrating the value of architectures that expose safe weight reuse.
- Recorded direct physical rev3 primitive evidence and canonical PI-frontier evidence.
- Reframed Falcon-only scheduling questions into reusable N64 co-design questions, consistent with the current program status.
