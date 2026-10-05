# Tensor64 physical N64 benchmark ladder

This document defines the staged research process for deciding which model
architectures, data layouts, kernels, and runtime schedules are actually good
fits for a Nintendo 64 with Expansion Pak and SummerCart64.

The key rule is that each stage answers a different class of question. A later
stage may combine earlier measurements, but it must not substitute for them.

## Stage 0 — Measurement integrity

**Question:** Can a physical result be trusted?

Establish timing units, telemetry durability, crash/hard-lock recovery,
deterministic fixtures, checksums, provenance, and host-side extraction. Verify
that measurement itself does not materially perturb the workload.

**Required evidence**
- CP0 Count frequency and timing boundaries are explicit.
- Every run has build/ROM provenance and a complete/partial marker.
- Data paths have checksums or independent oracles.
- Hard-locks leave enough persistent state to identify the operation/profile.
- Host scraping is excluded from timed windows.

**Exit criterion:** repeated conservative runs are bit-stable and timing spread
is characterized.

## Stage 1 — Hardware envelope

**Question:** What can the machine and cartridge sustain independent of a model?

Characterize PI, RDRAM/RI, CPU, RSP, cache, DMA, contention, alignment, transfer
size, address locality, timing-register margins, thermals, and failure modes.

This includes the PI frontier work and isolated RI/RDRAM probe.

**Exit criterion:** safe operating envelopes are known for the major buses and
processors, with a conservative production setting and an experimentally
characterized frontier.

## Stage 2 — Primitive kernel characterization

**Question:** What does each irreducible operation cost on the target?

Measure vector dot/GEMV, quantize/dequantize, norms, activation functions,
softmax, recurrence updates, short convolution, reductions, table lookup, and
packing/unpacking. Report cycles, bytes, scratch, numerical error, and overlap
eligibility.

**Exit criterion:** the important primitive operations have physical target
measurements and numerical contracts.

## Stage 3 — Data-layout and execution-form characterization

**Question:** Which representation and scheduling choices make the primitives
cheap enough?

Compare low-bit formats, metadata layouts, tilings, slab sizes, resident versus
streamed state, sequential versus random cartridge access, batching, double
buffering, CPU/RSP placement, and PI/RSP overlap.

**Exit criterion:** each important primitive has one or more viable physical
implementations with known bandwidth/compute/footprint tradeoffs.

## Stage 4 — Architecture motif probing

**Question:** Which *structural model choices* map well to the measured machine?

Benchmark shape-faithful synthetic motifs without requiring a trained model.
These probes compare architecture families and expose costs that parameter
count alone hides.

Required motif families:
- dense FFN: two-matrix MLP versus three-matrix gated/SwiGLU;
- vocabulary head: full sequential scan, smaller vocabulary, shortlist/random
  rows, hierarchical/clustered variants;
- recurrent/SSM/linear-state mixers: state bytes, update traffic, scan cost;
- attention/GQA: KV footprint and context scaling;
- short/depthwise convolution and local mixers;
- MoE: router cost, top-k expert bytes, access locality, resident shared expert;
- weight sharing / looped depth: one-time load plus repeated resident execution
  versus re-streaming each layer;
- multi-token prediction / speculative verification: extra compute/state versus
  amortized weight streaming;
- sparsity / conditional FFN access: useful bytes versus skipped/random bytes.

Each motif must report physical ticks, PI bytes, RDRAM footprint, scratch,
checksums, and a model-independent cost metric (for example ticks per hidden
element, per active parameter, or per token-equivalent).

**Exit criterion:** candidate architecture families can be ranked from measured
target costs before investing in complete model implementations.

## Stage 5 — Composed layer archetypes

**Question:** Do the individually-good motifs remain good when composed into a
realistic layer with shared memory, DMA, and scheduling pressure?

Construct one-layer synthetic archetypes such as Transformer+SwiGLU,
Mamba/attention hybrid, local-conv+attention, MoE block, or looped recurrent
block. Use model-like dimensions and execute the real runtime schedule.

**Exit criterion:** layer-level wall time, overlap, peak RDRAM, and numerical
contracts are measured for shortlisted architecture families.

## Stage 6 — Trace-faithful model simulation

**Question:** What will a full candidate cost before its decoder is complete?

Replay exported tensor geometry and access traces from candidate checkpoints or
candidate configs. Weight contents may be synthetic, but sizes, ordering,
routing, KV/state growth, head shape, and scheduling must match the candidate.

**Exit criterion:** per-token bytes, expected physical critical path, and memory
lifetime are measured for each shortlist candidate with bounded uncertainty.

## Stage 7 — Partial-model and block validation

**Question:** Does the real numerical model behave as the synthetic probes
predicted?

Run real embeddings, one or several real layers, representative tokens, and
real quantized weights. Compare to a host reference at every boundary.

**Exit criterion:** target numerical drift is understood and measured physical
cost agrees sufficiently with Stage 5/6 predictions.

## Stage 8 — End-to-end decoder benchmark

**Question:** What is actual user-visible model performance?

Measure prefill, token generation, full output correctness/quality fixtures,
component overlap, bytes/token, memory high-water mark, and long-context
behavior on physical hardware.

**Exit criterion:** reproducible end-to-end physical results for the selected
checkpoint and runtime.

## Stage 9 — Robustness and production margin

**Question:** Will the chosen configuration remain correct outside a short lab
run?

Repeat across cold/warm boots, long streaming totals, temperature range,
different prompts/context lengths, randomized addresses, and hours of runtime.
Keep the production operating point measurably inside the failure frontier.

**Exit criterion:** the selected hardware timings and software schedule have a
documented reliability margin.

## Stage 10 — Architecture decision and feedback loop

**Question:** What should change in the model itself?

Combine physical measurements with model quality/eval evidence. Attribute cost
to vocabulary, FFN, sequence mixer, active parameters, state/KV, routing, and
quantization. Feed the result back into checkpoint selection, distillation,
training architecture, tokenizer/vocabulary size, quantization-aware training,
and runtime design.

A decision is only justified when both sides are present:
1. **quality evidence** from host/model evaluation; and
2. **physical efficiency evidence** from this ladder.

## Progress and observability UX

Long physical-console runs should make forward progress obvious without putting
display or host-I/O work inside timed windows. The benchmark UI should evolve
toward multiple complementary indicators:

- case-level progress (Case N of M) for the bounded interactive suite;
- sub-step progress for expensive multi-phase cases, including the current
  engine, phase, segment, or transfer within a case;
- bounded-work counters such as blocks 3/8, updates 64/128, or bytes
  transferred versus the known total;
- throughput-so-far where meaningful, while keeping the timing definition and
  clock domain explicit;
- elapsed-time updates at least once per minute for burn-in/endurance suites;
- an ETA or remaining-work estimate only for deterministic bounded loops, never
  for a suspected hang or an unbounded reliability run;
- a compact liveness/heartbeat indicator that changes only after real benchmark
  forward progress;
- explicit STANDARD, DEFERRED, and BURN-IN labels so a long-tail
  characterization case cannot look like an ordinary architecture sweep.

Screen refresh, debug output, telemetry persistence, and host scraping must
remain outside measured intervals. Any richer progress UI should be validated
for timing perturbation before becoming the default.

## Benchmark progress and observability UX — next steps

Long-running physical-console probes should make forward progress obvious without
polluting timed sections. Treat the on-screen benchmark UI as an observability
surface, not just a case label.

Candidate improvements:

- show a compact progress bar for bounded loops and sub-steps;
- show completed / total work units plus the current phase or engine;
- show elapsed wall time for any phase that lasts more than a few seconds;
- for intentionally long burn-in work, refresh an elapsed-time / heartbeat-age
  indicator at least once per minute;
- show instantaneous or rolling throughput when the unit is meaningful
  (MiB/s for PI/SP DMA, updates/s for recurrence, rows/s or vectors/s for
  compute);
- estimate ETA only after enough samples exist for it to be stable, and label it
  explicitly as an estimate;
- show the last durable checkpoint / heartbeat sequence so a frozen display can
  be distinguished from a still-working workload;
- show compact resource context when useful (CPU, RSP, PI, RDRAM, or mixed);
- provide a visible distinction between STANDARD, DEFERRED, and BURN-IN suites
  so slow characterization work is never mistaken for an interactive benchmark
  hang;
- keep all screen rendering, string formatting, host logging, and progress
  bookkeeping outside timed measurement windows.

The host capture tooling should mirror the same hierarchy (suite -> case ->
sub-step -> work unit) so physical screenshots, debug logs, SRAM checkpoints,
and normalized co-design evidence can be correlated directly.

## Current Tensor64 coverage

- Stage 0: strong; SRAM telemetry, partial checkpoints, crash capsules, capture
  tooling, passive debug observation, and native golden checks exist. Physical
  recovery/watchdog behavior is treated separately from timed measurements.
- Stage 1: strong and still expanding; PI frontier/timing work, CPU cache
  working-set curves, SP-DMA size curves, RSP synchronization floor,
  shared-RDRAM contention curves, and PI/SP overlap measurements exist.
  Dedicated schema-16 resource-overlap calibration now provides a payload-safe
  home for cross-engine overlap experiments such as CPU/RSP concurrency.
- Stage 2: substantial; CPU, RSP, GEMV, recurrent, attention, packed-format,
  and synchronization primitives exist with normalized timing semantics.
- Stage 3: substantial; packed INT2/ternary/INT4, MoE access, streaming/layout,
  reuse, cache, and PI-sensitive execution-form probes are implemented.
- Stage 4: **active through schema 15**. The architecture-motif ROM covers
  recurrent state, packed formats, MoE access, GQA attention, two-matrix vs
  gated FFN topology, vocabulary-head topology, looped/shared depth, local
  convolution, DeltaNet-shaped linear state, and MTP/speculative verification.
  Interactive PI samples are capped at 16 KiB and long-tail MoE work is deferred
  to the end. Ares validates 38/38; physical work is still iterating on the
  Case-18 FFN transition and the deferred tail before architecture conclusions
  are considered stable.
- Stage 5: **implemented and physically exercised** through the composed layer
  archetype harness (including the schema-13 hybrid set). More repeated
  physical measurements and cross-archetype calibration are still needed.
- Stage 6: **infrastructure underway**. Tensor64 can emit timing-free Chakra
  execution plans for mapped candidates and now has provenance-bound physical
  primitive calibration, a resource-constrained scheduler/predictor, and a
  host-side Perfetto exporter. Prediction/observation joins are keyed by stable
  plan-node IDs; physical overlays remain pending mapped-event captures with
  exact CP0 intervals and runtime-bound profile provenance. Predictions remain
  unavailable until every required plan event has complete, profile-bound
  physical calibration evidence.
- Stages 7–10: partial Falcon-specific evidence exists, but the general
  cross-architecture validation, end-to-end, robustness, and final
  architecture-decision loops remain future work.

## Immediate benchmark / co-design plan

1. Finish a clean physical schema-15 Stage-4 run through Case 38, preserving
   any Case-18 or deferred-tail crash evidence until the underlying cause is
   understood.
2. Collect direct schema-17 `COST_PRIMITIVE` physical samples across at least
   two feature sizes and three observations per event kind, with exact
   event/kernel identity, runtime-bound hardware profile, and complete capture
   provenance. Preserve isolated primitive baselines separately from
   mixed-overlap rows. Keep component timings distinct from each case's elapsed
   wall interval. Do not derive PI throughput from CPU-exposed wait or add
   overlapping component durations to estimate wall time.
3. Use the existing schema-16 resource-overlap suite when scheduler residuals
   show that shared-resource or overlap evidence is missing. Capture it as a
   separate run from schema 17. Do not expand overlap combinations until the
   first primitive calibration identifies a concrete gap.
4. Fit the physical cost calibration and use the Chakra scheduler to predict
   candidate wall-time intervals, resource occupancy, and critical paths.
   Keep prediction artifacts separate from the timing-free Chakra plan.
5. Repeat Stage-5 composed archetypes on physical hardware and compare measured
   wall intervals against the scheduler predictions. Treat disagreement as a
   calibration/modeling signal, not as justification to tune predictions from
   Ares timings.
6. Promote only candidates whose physical intervals and composed-layer
   validation remain competitive into Stage-6 trace-faithful simulation and
   later partial-model/end-to-end testing.

When a ROM enables both resource-overlap and cost-primitive suites, select one
suite before measurements begin and emit only that suite's schema for the
capture: schema 16 for overlap or schema 17 for direct primitives. Each SRAM
payload must remain independently complete and parseable. Preserve the
unmodified capture bundle for every run; a combined ROM does not imply a
combined telemetry payload.

For Phase-5 Perfetto correlation, the next mapped-candidate ROM/capture path
must emit a `T64BENCH/MAPPED_EVENT` row for each mapped plan event and preserve
these stable IDs on each row: model revision, semantic operator, deployed
layout, candidate, mapping, kernel, and `plan_node_id`. Emit the event kind,
exact `raw_start_counter` / `raw_end_counter`, and
`trace_start_ticks` / `trace_end_ticks` offsets from a declared per-run CP0
epoch, plus the CP0 tick frequency. Preserve the raw counters when exporting
normalized evidence. Join observations only by `plan_node_id`; do not infer a
join from labels or nearby timestamps. Keep formatting, persistence, and host
capture work outside the measured interval. Ares rows retain Ares profile and
clock-domain labels and never enter physical primitive fits.
