# Tensor64 physical N64 benchmark ladder

This document defines the staged research process for deciding which model
architectures, data layouts, kernels, and runtime schedules are actually good
fits for a Nintendo 64 with Expansion Pak and SummerCart64.

The key rule is that each stage answers a different class of question. A later
stage may combine earlier measurements, but it must not substitute for them.

## Living-document and checkpoint contract

This file is the living operational record for the physical benchmark program.
It must stay current as implementation and physical evidence change. Update it
in the same small commit that materially changes a ladder stage when practical,
or in the immediately following documentation checkpoint when code and evidence
need to land first.

The working discipline is **frequent and incremental always wins**:

- make regular user-visible check-ins during long implementation or physical
  validation sessions;
- checkpoint small coherent changes to `main` frequently and push them, rather
  than accumulating a large local-only change;
- a checkpoint may intentionally contain a known limitation, incomplete
  implementation, failed physical hypothesis, or diagnostic-only behavior when
  that state is useful, isolated, buildable, and documented clearly;
- preserve failed runs, crash evidence, and disproven hypotheses instead of
  rewriting history around the eventual successful implementation;
- do not postpone a useful checkpoint merely because a larger architectural
  change is still in progress; decompose large changes into independently
  reviewable milestones whenever possible;
- frequent checkpoints must not prevent large changes: use additive interfaces,
  feature gates, versioned schemas, and staged migrations so ambitious work can
  advance safely over multiple commits;
- the repository workflow still applies before every commit; use
  subsystem-appropriate deterministic tests. The historical Falcon exact-output
  and exact-pack checks are deprecated as repository-wide gates and are run only
  when explicitly validating Falcon compatibility;
- after every meaningful physical run, record enough status here (or in a
  linked preserved result artifact) that a new agent can tell what was proven,
  what failed, and what should happen next without rediscovering the session.

Maintain three distinct sections below as the program evolves:

1. **Current Tensor64 coverage** — present-tense truth only.
2. **Recent accomplishments archive** — append dated milestones and important
   negative results; do not silently erase them when status advances.
3. **Immediate benchmark / co-design plan** — ordered future work, updated when
   evidence changes the priority.

## Evidence and clock-discipline rules

Physical timing evidence is canonical only when the physical console measured
it. Emulator execution is for control-flow, persistence, correctness, and
software debugging unless a result is explicitly labeled as emulator-derived.
Host USB/SD transfer rates are not N64 PI bandwidth measurements.

For new physical records, preserve raw CP0 Count observations
(`raw_start_counter`, `raw_end_counter`, and wrap-safe raw delta) as the primary
timing evidence. Vendor CPU documentation agrees that Count advances relative
to PClock, but the indexed N64 documentation conflicts on the absolute Count
rate. Therefore:

- do not discard raw Count values after converting to seconds;
- treat any seconds conversion as derived from an identified calibration and
  record the calibration method/profile;
- keep the current nominal display conversion where useful for UI continuity,
  but do not let a hard-coded nominal rate become the sole stored evidence;
- add an external-time calibration for each identified physical console before
  using absolute seconds as a high-confidence hardware claim.

Correctness and timing stay coupled: every DMA/performance point must carry a
checksum or independent oracle, and new boundary-sensitive DMA probes should
use guard regions/sentinels so an apparently fast corrupted transfer is a
failure rather than a performance sample.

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

## Fundamental hardware research inputs to Stage 1

The external N64 research corpus currently provides source/documentation
hypotheses rather than a controlled physical PI/SDRAM timing dataset. Treat
these as experiments to run, not expected numerical results:

- **SC64 2 KiB source-row hypothesis.** SC64 source maps the SDRAM active
  bank/row using address bits that imply a 2,048-byte active row. Add fixed-size
  source-offset sweeps that stay within a row, end at a row boundary, cross one
  row, and cross multiple rows.
- **SC64 8-byte PI FIFO scale.** SC64 source describes four 16-bit words of PI
  FIFO capacity. Add transaction-scale probes around 8-byte multiples before
  relying only on KiB-scale throughput measurements.
- **RDRAM `0x800` destination-edge correctness.** libdragon history reports a
  separate destination-side RDRAM edge/data-loss issue. Test this independently
  from the SC64 source-row experiment even though both involve 2 KiB-scale
  boundaries; mixing them would make causality ambiguous.
- **64 KiB source-decode caveat.** Preserve a separately labeled transfer case
  that crosses the documented SC64 address-decode condition; do not fold it
  anonymously into an ordinary size sweep.
- **CPU identity and semantics.** Record CP0 PRId and CP1 FCR0 in physical-run
  provenance. Keep CPU correctness probes (including revision-sensitive
  instruction behavior) separate from timing loops.
- **RSP DMA domain.** Keep documented-valid 8-byte alignment/length experiments
  separate from PI byte-rate tests and label the RSP timing/completion domain.
- **Host/cart conditions.** USB disconnected, USB attached-idle, sparse AUX,
  continuous logging, SD idle/active, and save-writeback conditions are
  separate experimental conditions. SC64 arbitration source code predicts
  priority behavior but does not substitute for physical measurements.

The first PI/SC64 matrix should span at least 8, 16, 24, 32, 64, 256, 512,
1,024, 2,048, 4,096, and 8,192-byte transfers plus longer sequential cases.
For fixed lengths, vary source and destination offsets independently so length,
source-row crossing, destination-edge behavior, and alignment are not
confounded. Program PI `LAT`, `PWD`, `PGS`, and `RLS` one field at a time before
selected combinations, hash-check every read, and preserve the raw programmed
register values.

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

_Last reconciled: 2026-10-06._

- Stage 0: **strong and improving**. SRAM telemetry, partial checkpoints, crash
  capsules, passive capture, exact-ROM/ELF capture bundling, build provenance,
  and optional Falcon-local regression checks exist. Falcon verification now preserves
  a complete physical terminal payload, and the host extractor now recognizes
  it as a first-class falcon_hardware_verify evidence kind without assigning a
  fake component-suite schema.
  Runtime hardware-profile v2 captures CP0 PRId, CP1 FCR0, the CP0 Count clock
  domain, and an explicit nominal-unverified Count-rate/calibration slot
  alongside PI/RI registers. Normalized measurements now expose a typed 32-bit
  counter_interval whenever raw endpoints are emitted, including wrap-safe
  start/end delta and optional start/issue/end decomposition. The first
  physical schema-17 set has this interval on all 48 records, and revision 3
  preserves it across all 72 direct observations. Existing v1 captures remain
  readable. Older suites still need endpoint emission. An accepted external
  Count-rate calibration and stable clock-binding artifact now authorize
  derived-seconds conversion for this physical profile while raw Count remains
  canonical.
- Stage 1: **strong and now physically grounded by revision-2 PI research**. PI
  frontier/timing work, CPU cache working-set curves, SP-DMA size curves, RSP
  synchronization floor, shared-RDRAM contention curves, and PI/SP overlap
  measurements exist. Dedicated schema-16 resource-overlap calibration is
  available. Schema 18 provides a separate pi_research contract. Physical
  revision 2 under qualified PI 5/7/15/1 passed all 24 tested RDRAM destination
  0x800 edge cases, all 39 transaction-size observations, and all 16 alignment
  cases with byte/CRC/guard correctness. Median issue-to-completion cost falls
  from 75 raw Count ticks at 8 B to 4069 ticks at 1 KiB, showing strong fixed
  overhead amortization. One 32-byte source_mod_8=6/dst_mod_16=0 alignment cell
  measured 220 ticks versus 183 for most peers and is explicitly a replication
  target, not yet an inferred hardware penalty. Physical revision 3 now adds 45
  source-row observations with all correctness checks passing: ending at the
  2 KiB edge or crossing by only 8 bytes is essentially neutral at matched
  sizes, while the half-crossing placement adds a small repeatable ~16-17 raw
  Count ticks. Multi-row transfers remain correct and approximately linear, so
  current evidence supports a modest placement effect rather than a large row
  cliff. Physical revision 4 now independently tests the documented 64 KiB
  source-decode crossing caveat using a stitched non-crossing reference oracle:
  all 48 cases pass correctness, with only +21/+18 raw Count ticks for the 64 B
  and 256 B cross-half cases and no measurable distinct crossing penalty at
  1 KiB or 4 KiB. Current evidence does not justify a separate 64 KiB decode
  penalty in the model. Revision 5 now targets the lone rev2 32-byte alignment
  outlier with seven rotated-order samples per alignment cell.
- Stage 2: **substantial and now directly consumable by co-design**. CPU, RSP,
  GEMV, recurrent, attention, packed-format, synchronization, and schema-17
  direct cost primitives exist. Physical schema-17 revision 3 now preserves 72
  normalized direct observations with three samples at every required Falcon
  feature point under qualified PI 5/7/15/1. PI coverage spans 1,024 through
  262,144 bytes and includes the exact 221,184-byte Falcon projection slab; the
  other previously uncovered Falcon-scale points are 3,104-byte activation
  quantization, 1,024-byte weight SP DMA, 24,576-byte RSP wait/invalidate, and
  52,256-byte CPU affine epilogue. All five real Falcon projection plans are now
  100% inside the physical feature ranges. Repeatability and broader
  operating-condition samples are still required before broad fits are treated
  as production-stable.
- Stage 3: **substantial**. Packed INT2/ternary/INT4, MoE access,
  streaming/layout, reuse, cache, and PI-sensitive execution-form probes are
  implemented. Boundary-sensitive and host-condition variants remain future
  Stage-1/3 calibration work rather than assumptions. The SD/PI streaming ROM
  set was attempted on 2026-10-17/18, but P-A, P-B, and P-C all stopped before
  guest telemetry appeared; no new contention, staging, or overlap rates were
  measured. The run receipts and exact blockers are summarized in
  [the SD streaming probe report](research_notes/2026-10-17_sd_streaming_probes_v1.md).
- Stage 4: **active through schema 15**. The 38-case architecture-motif ROM
  covers recurrent state, packed formats, MoE access, GQA attention, FFN
  topology, vocabulary-head topology, looped/shared depth, local convolution,
  DeltaNet-shaped linear state, and MTP/speculative verification. Recent
  physical debugging localized Case 18 to a MIPS ABI-sensitive streaming helper
  and then to multi-chunk PI behavior; the helper was made register-only,
  Stage-4 scratch was de-heapified in several motifs, a vocabulary DMA overflow
  was fixed, and the interactive FFN sample was bounded to one 16 KiB chunk.
  A clean physical 38/38 schema-15 completion is still outstanding.
- Stage 5: **implemented and physically exercised** through the composed-layer
  archetype harness. More repeated physical measurements and comparison against
  scheduler predictions are required.
- Stage 6: **infrastructure underway, with full primitive-range coverage now
  achieved**. Tensor64 emits timing-free Chakra plans, has provenance-bound
  physical primitive calibration, a resource-constrained scheduler/predictor,
  and Perfetto export. Stable `plan_node_id` joins and mapped physical-event
  overlays are the next major bridge from component evidence to trace-faithful
  validation. The real Falcon gate projection has five generated, validated
  Chakra plans (588–772 nodes each) with the linked RSP ELF's 3,168-byte DMEM
  and 3,192-byte IMEM footprints enforced. Schema-17 revision 3 gives all five
  plans complete physical feature coverage with zero out-of-range nodes. The
  first fully physical primitive predictions rank candidate `5d10...` best at
  1,691,941 raw Count ticks, followed by `f13b...`, `13da...`, `5fc0...`, and
  `c18d...`; contention calibration is still explicitly pending and no mapped
  candidate has yet been measured on physical hardware.
  A separate telemetry ROM with the co-design operator probe suite is
  staged at `codesign/results/codesign-perf-cases-next-cartridge/`; it is marked
  `not_captured` and was not uploaded, so the active run remains undisturbed.
- Stage 7: **partial**. Real Falcon blocks/checkpoints and host references exist,
  but generalized cross-architecture partial-model validation remains future
  work.
- Stage 8: **major Falcon milestone achieved**. Commit `9edaf1f` produced a
  dedicated 24-token hardware-verification mode. On physical N64 + Expansion
  Pak + SummerCart64 it completed the full 14-token `What is gravity?` prompt
  and 24 generated tokens bit-exact against the native golden:
  `Gravity is a fundamental force of nature, discovered by Sir Humphrelle of
  Pascal in the early 17`. The preserved SRAM records
  `FALCON_VERIFY_RESULT ... golden_match=1`, `SMOL_RUN_DONE,1`, and
  `FALCON_DECODER_DONE,1`. This is an end-to-end validation consumer, not a
  replacement for component calibration.
- Stages 9–10: **future/partial**. Some reset/relaunch and long-tail evidence
  exists, but systematic production-margin qualification and architecture
  feedback combining quality with calibrated physical efficiency remain ahead.

## Recent accomplishments archive

### 2026-10-17

- **SD, cart-SDRAM, and PI-streaming attempts preserved as blocked runs.**
  P-A, P-B, and P-C ROMs were uploaded on the physical SC64, but each guest
  stream contained only the initial 17-byte debug line and no probe rows or
  terminal marker. The uploader reported no AUX response for Halt/Reboot;
  the bounded runner reset succeeded after each timeout. Receipts, ROMs, empty
  raw telemetry files, and upload logs remain under the ignored
  benchmarks/n64/results/physical-sc64/sd-streaming-20261017/ tree. These
  attempts add no performance calibration. The report records the previous
  0x4000 ROM-write-enable source finding and the follow-up pipeline probes
  still needed.

### 2026-10-05

- **First bit-exact 24-token physical Falcon-H1-Tiny-90M verification.**
  Corrected an accidental one-token prompt truncation, made verification use the
  full 14-token prompt, retained the final generated text onscreen, skipped the
  unrelated post-decode PI suite, compacted telemetry, and recorded a physical
  `golden_match=1` terminal run (`9edaf1f`).
- **Physical capture artifacts became self-symbolizing.** SC64 capture bundles
  now retain the exact ROM and ELF needed to reproduce/symbolize the run
  (`768b877`). The bit-exact Falcon milestone is preserved in
  `20261005-143948--0700-falcon-h1-24tok-bitexact-stage8`.
- **Direct physical cost-primitives pipeline landed.** Schema-17
  `COST_PRIMITIVE` measurements, extraction, evidence ingestion, and tests
  provide a direct calibration path for the co-design predictor (`8aa0d84`).
- **Predictor-to-Perfetto export landed.** Scheduler predictions and evidence
  can be exported for timeline/critical-path analysis while preserving stable
  identities (`cf4ee26`).
- **Research-constrained PI frontier completed a full physical reliability run.**
  A pre-canonical ROM built from `3da143e` with tracked dirty provenance nevertheless
  completed all six neighborhood burn-ins plus the final selected-tuple burn-in
  with zero correctness failures. The material-gain policy selected PI 5/7/15/1;
  LAT=0 remained clean but did not clear the 1,000-ppm matched-canary improvement
  threshold and was not promoted. The exact 76 KiB capture bundle is preserved as
  `20261005-230908-0700-pi-frontier-precanonical-3da143e-dirty`. Because the build
  provenance is not clean, this remains supporting reliability evidence rather than
  the canonical frontier result.
- **The constrained PI frontier now has a canonical verified physical repeat.**
  The exact clean `f5852ae` ROM (SHA-256
  `99688dba7e071260313a0d022f405c9a486f060d94020928f915e3d17c7b64e8`, embedded
  build ID `t64rom1:f5852ae8d43fbb5408847e99`) first reached semantic completion in
  Ares, then completed on the physical N64 with all six neighborhood burn-ins and
  final path-100 burn-in clean. Physical selection again retained PI 5/7/15/1; the
  LAT=0 matched canary was only 93 raw Count ticks faster (8,634,358 versus
  8,634,451), far below the 1,000-ppm material-gain threshold. The self-contained
  bundle `20261006-004342--0700-pi-frontier-verified-f5852ae-self-contained` retains
  the exact ROM, ELF, Ares completion log, validated-complete SRAM, and reports
  `rom_telemetry_association.status=verified`. Repository HEAD moved concurrently
  during capture, but immutable ROM identity is independently bound by the retained
  bytes, SHA-256, and matching embedded telemetry build ID.
- **Stage-4 physical Case-18 failure was materially narrowed.** Crash capsules
  exposed an ABI-sensitive output-pointer/hidden-return failure in the
  streaming helper. The helper was reduced to a register-only call shape
  (`8d2ed5b`), loop/MTP/FFN scratch use was hardened (`56bb705`, `5c46f01`,
  `ae69756`), and a clustered-vocabulary DMA overflow was fixed (`eb22666`).
  The remaining clean 38/38 physical Stage-4 completion is still open; this
  archive intentionally records the incomplete state.
- **Schema-18 revision 4 isolated the SC64 64 KiB source-decode caveat.** Four
  transfer sizes (64/256/1024/4096 bytes) compare within-before, end-at-boundary,
  cross-half, and within-after placements with three observations each. The
  measured operation is one DMA; its expected buffer is stitched from reads
  that individually stay within a 64 KiB decode window, preventing identical
  crossing corruption from becoming a false oracle. All 48 rows carry guards,
  CRC/byte correctness, crossing metadata, and raw Count endpoints. The scope
  builds and persists a complete validated payload in Ares; physical behavior
  remains intentionally unknown.
- **Schema-18 revision 3 isolated the SC64 2 KiB source-row hypothesis.** A
  separate source-row scope holds destination behavior fixed while varying
  source placement for 64/256/1024-byte boundary cases and 2/4/8 KiB multi-row
  transfers. It produces 45 three-sample-controlled rows with CRC/byte/guard
  correctness and raw Count endpoints, deliberately staying inside one 64 KiB
  source-decode region. The complete Ares payload is 15,925 bytes and passes.
- **Schema-18 revision 2 added transaction/FIFO-scale characterization.** It
  contributes 39 size-curve observations plus 16 independent source/destination
  alignment cases while keeping both sides within one 2 KiB region. All rows
  use byte comparison, CRC, guards, and raw Count endpoints. The complete Ares
  payload is 26,002 bytes, so the upcoming source-row suite will be a separate
  research scope instead of overfilling the 32 KiB SRAM evidence channel.
- **Schema-18 fundamental PI research mode landed.** Revision 1 isolates the
  reported RDRAM 0x800 destination-edge correctness question from SC64
  source-side behavior. It runs 24 cases over 32-1024-byte transfers at
  within-region, exact-edge, +8-byte crossing, and +16-byte crossing placements,
  with fixed same-row source address, byte comparison, CRC, guard regions, and
  raw Count endpoints. An initial diagnostic using a 2-byte-shifted raw PI
  destination stalled Ares; libdragon documents the raw primitive as requiring
  8-byte-aligned RDRAM destinations, so that invalid-alignment behavior was
  removed from the edge baseline and preserved as a separate future question.
  The valid-alignment revision completes 24/24 in Ares.
- **Raw CP0 Count intervals became first-class evidence.** Measurement records
  now retain typed 32-bit raw start/end endpoints, optional issue endpoints,
  wrap-safe total delta, and start-to-issue / issue-to-end deltas. The archived
  schema-17 physical set was regenerated through this contract and all 48
  records carry a counter_interval.
- **Physical PI research builds now reject stale cross-mode ROM artifacts.** A
  rev4 preflight caught a shared final-ROM target containing schema 13 despite
  a scope-2 object build. The new physical PI research builder uses a unique
  ROM target per research revision, packages the exact ELF beside it, applies
  the qualified 5/7/15/1 physical header, and refuses to emit a candidate unless
  its embedded schema/revision/scope markers match the requested experiment.
- **Schema-18 revision 5 now targets the lone alignment outlier directly.**
  The scope repeats all eight 32-byte source-mod-8/destination-mod-16 cells seven
  times in rotated order, for 56 correctness-checked raw-Count observations.
  Its exact physical builder and extractor contract are Ares-clean; physical
  replication is pending.
- **Physical schema-18 revision-3 source-row research completed.** All 45 rows
  passed under PI 5/7/15/1. Matched 64/256/1024-byte comparisons show no large
  2 KiB boundary cliff: cross-by-8 is essentially neutral, while half-crossing
  adds about 16-17 raw Count ticks. The exact bundle is
  20261005-171910--0700-pi-research-rev3-pi5-7-15-1.
- **External CP0 Count calibration completed and passed its quality gate.** Nine
  idle AUX probes over about 20 seconds fit 46,875,216.657835 ticks/s, only
  +4.622 ppm from nominal, with conservative bounds
  46,873,322.822335–46,877,253.154334. The calibration is cryptographically
  bound to the physical CPU/PI/RI identity; documented dynamic RI_REFRESH bit
  16 is normalized only for cross-capture identity comparison. Exact artifacts
  are preserved in
  20261005-200623--0700-count-calibration-control-pi5-7-15-1.
- **Physical schema-18 revision-5 alignment replication retired the rev2
  outlier.** Seven rotated-order repeats of each of eight 32-byte alignment
  cells all passed correctness. The prior source_mod_8=6/dst_mod_16=0
  220-tick observation did not reproduce; its seven samples have median 185
  ticks, so no dedicated alignment penalty is justified. The exact bundle is
  20261005-195852--0700-pi-research-rev5-pi5-7-15-1.
- **Physical schema-18 revision-4 64 KiB decode test completed.** All 48
  physical cases matched an independently stitched non-crossing reference.
  Small 64/256-byte crossings add only about +21/+18 raw Count ticks and
  1/4-KiB crossings show no distinct penalty. The exact bundle is
  20261005-180615--0700-pi-research-rev4-pi5-7-15-1; current evidence does
  not support a separate 64 KiB decode-cliff model term.
- **First physical schema-18 revision-2 PI research run completed.** Under PI
  5/7/15/1, all destination-edge, transaction-size, and alignment correctness
  cases passed. The raw Count size curve shows substantial fixed-cost
  amortization (75 ticks at 8 B; 4069 ticks at 1 KiB). One isolated 32-byte
  source_mod_8=6 alignment result is retained as a replication target rather
  than promoted to a conclusion. The exact bundle is
  20261005-161215--0700-pi-research-rev2-pi5-7-15-1.
- **First complete physical schema-17 cost calibration was captured.** The
  qualified PI 5/7/15/1 run records 48 normalized direct primitive observations
  under CP0 PRId 0x00000b10 / FCR0 0x00000a00, with raw start/issue/end
  Count values and a runtime-bound hardware-profile ID. The exact ROM/ELF/SRAM
  bundle is archived as
  20261005-150045--0700-cost-primitives-schema17-profile-v2-pi5-7-15-1.
- **Physical schema-17 revision 3 closed the Falcon primitive-coverage gaps.**
  The post-reset physical run at
  `20261005-2232--0700-cost-primitives-schema17-rev3-post-reset` completed
  autonomously with validated SRAM, all PI signatures/guards passing, and 72
  normalized direct observations. The 221,184-byte PI slab measured
  867,786/867,814/867,316 raw Count ticks; new Falcon-scale CPU/SP points also
  completed. The calibrator now uses nonnegative least squares over the measured
  domain, allowing a negative zero-feature intercept when the bounded fit stays
  positive and projecting noisy negative-size slopes to a constant
  setup-dominated model. All eight primitive models calibrate from revision-3
  physical evidence alone, and all five Falcon Chakra plans are fully covered.
- **Schema-17 revision-4 scoped `sp_in` evidence is now physically accepted
  after a strict A/B diagnosis.** Two unmodified scoped runs showed the same
  impossible one-tick redundancy defect in 43/84 and 52/84 rows when generated
  code consumed the final CP0 Count value immediately. Commit `e7a7abb`
  inserts one post-endpoint `nop` before duration arithmetic; two physical
  runs of that exact artifact then produced 0/84 mismatches and passed the
  unchanged strict extractor. The canonical bundle is
  `20261006-092846--0700-cost-primitives-schema17-rev4-sp-in-count-spacing-e7a7abb`,
  with replication at
  `20261006-093351--0700-cost-primitives-schema17-rev4-sp-in-count-spacing-repeat-e7a7abb`.
  Because the spacer executes only after the recorded endpoint, it does not
  inflate the measured SP-DMA interval. Treat this as a proven physical
  code-generation/immediate-consumer interaction for this loop, not yet as a
  general R4300 CP0 architectural rule.
- **Physical profile binding reached the real Falcon plan.** A structured
  bound resource manifest preserves the exact complete run ID, capture hashes,
  PI/RI registers, CPU identity, Count-rate provenance, and calibration
  revision. The eight direct primitive models fit from all 48 observations,
  then the five runtime-profile Chakra plans were calibrated. The scheduler
  refused the gate projection because its 221,184-byte PI slab exceeds the
  measured feature range; no prediction was published.
- **The real Falcon projection reached a timing-free Chakra plan.** Timeloop v4
  searched the fixed 32-row RSP contraction and checked operation count,
  unique RDRAM words, and DMEM use. Five retained row-command candidates now
  have standard Chakra protobuf plans with deterministic plan-node IDs and the
  linked ELF footprint. Its 49,152 cycles are labeled analytical-only; physical
  projection timing and mapped-event correlation remain outstanding.
- **External CP0 Count calibration gained an explicit measurement path.** A new
  idle-only SC64 AUX command returns raw CP0 Count, while the host
  count-calibrate workflow brackets each probe with monotonic_ns, unwraps
  the 32-bit counter, fits ticks/second, and emits conservative lower/upper
  bounds from endpoint AUX RTT uncertainty plus a stable calibration ID. A
  dedicated schema-19 Count-control ROM now boots directly into an AUX-capable
  idle loop, records runtime-profile-v2 provenance, and persists a recognized
  readiness payload; its exact physical candidate is Ares-clean. The host
  calibration now has an explicit quality gate and is cryptographically bound
  to the schema-19 CPU + PI/RI identity. Co-design uses a separate
  count_clock_binding artifact to authorize seconds conversion without
  rewriting historical measurements or their hardware-profile IDs. A hardened
  physical builder now uses a unique final ROM target, packages the exact ELF,
  applies PI 5/7/15/1, and rejects schema-marker mismatches before staging. The command is
  deliberately unsafe during timed PI work because Tensor64 AUX recovery can
  abort/reset an in-flight PI transaction. Physical calibration is still
  pending; the existing 46,875,000 value remains nominal_unverified.
- **Physical hardware identity and Count provenance advanced to runtime profile
  v2.** New physical-capable calibration ROMs read CP0 PRId and CP1 FCR0
  directly with mfc0 c0_prid / cfc1 c1_fir outside timed sections, bind them
  into the effective hardware profile, and label the compile-time Count rate as
  nominal_unverified with count_calibration_id=none. Historical v1 captures
  remain supported. An Ares control-flow check exposed an existing schema-17
  RSP-GEMV output-buffer cache-alignment assertion; the cached RSP output is now
  explicitly 16-byte aligned, and schema 17 again completes and persists a
  validated v2 payload in Ares.
- **Research-driven hardware hypotheses were promoted into the ladder.** The
  SC64 2 KiB source-row mapping, 8-byte FIFO scale, independent libdragon
  RDRAM-`0x800` destination-edge issue, raw-Count requirement, and separation
  of emulator/host throughput from physical PI claims are now explicit planned
  experiments rather than implicit assumptions.

## Immediate benchmark / co-design plan

Execute the **active 2026-10-06 queue** below incrementally. Each numbered
item should land as multiple small checkpoints when needed; do not wait for the
whole item to be finished before committing useful infrastructure, tests,
diagnostics, or preserved negative results.

1. **Close architecture-relevant physical telemetry gaps first.** Expand direct
   measurements for PI, RDRAM/RI, CPU cache behavior, SP DMA, RSP kernel shapes,
   synchronization, and alignment only where the result could change a model,
   layout, or schedule decision.
2. **Replace yes/no overlap assumptions with measured interference models.**
   Measure CPU/RSP/PI/SP combinations across representative working sets and
   fit slowdown/service curves that allow partial concurrency rather than a
   single exclusive-RDRAM lock.
3. **Audit every simulator primitive against the physical operation it claims
   to represent.** Split composite measurements before fitting independent
   resources, prevent double charging, give each feature a physical definition,
   and retain exact-shape measurements when affine fitting is not justified.
4. **Build held-out simulator validation.** Reserve physical cases that are not
   used for fitting, including composed layer-like schedules, and report
   prediction error, uncertainty, and out-of-domain status explicitly.
5. **Add model-level rooflines and memory accounting.** Every prospective model
   should expose cartridge bytes/token, RDRAM traffic, SP-DMA traffic, CPU/RSP
   work, persistent state, transient buffers, and unavoidable barriers before
   detailed scheduling is trusted.
6. **Define concrete N64-native candidate manifests.** Cover multiple plausible
   mixer families, widths/depths, FFN structures, vocab/head strategies,
   quantization/grouping choices, recurrent/KV state formats, and layouts. A
   candidate does not need a trained checkpoint to enter the simulator.
7. **Generate synthetic execution probes from candidate manifests.** Exercise
   the exact transfer sizes, tile shapes, dependencies, and ownership changes
   expected by a candidate using deterministic/random payloads, so physical
   viability can be tested before training.
8. **Start controlled training sweeps in parallel.** Train small matched
   candidates under comparable parameter and token budgets; retain configs,
   seeds, checkpoints, training curves, and evaluation outputs.
9. **Use a common quality evaluation harness and build Pareto reports.** Compare
   quality against measured/simulated latency, bytes/token, active parameters,
   state size, and training cost. Reject architectures that are hardware-fast
   but quality-poor, and stop over-optimizing architectures that train well but
   cannot meet the physical envelope.
10. **Iterate the architecture from combined evidence.** Feed surprising
    training results back into hardware probes and surprising physical results
    back into candidate geometry/layout choices. Prefer experiments that can
    eliminate whole architecture families or identify a clear Pareto frontier.
11. **Keep Falcon as a reference consumer, not the objective.** Use preserved
    Falcon captures or task-local regression checks only when they validate a
    generalized simulator/hardware claim. Further Falcon-specific latency work
    and the old ~1.0 s/token target remain paused unless explicitly reactivated.
12. **Preserve reproducibility without imposing Falcon identity.** New models
    get their own config/data/checkpoint/pack hashes and numerical contracts.
    Byte-identical Falcon output or the historical Falcon pack hash is not a
    project-wide acceptance criterion.

### Superseded 2026-10-05 work queue

The list below is preserved as historical planning context. Items may still be
useful when they directly support the active queue above, but they are no longer
the project priority and must not reactivate Falcon optimization by inertia.

1. **Maintain Falcon verification as a first-class preserved evidence type.**
   Host extraction recognizes the complete Falcon verification payload without
   assigning a fake component schema, and the first bit-exact physical Stage-8
   run is preserved as a self-contained repository capture bundle. Keep this
   evidence path covered as the payload evolves and add repeatability runs after
   the lower-level calibration work below advances.
2. **Use the accepted physical Count calibration for derived seconds while
   preserving raw counters as primary evidence.** The schema-19 control run
   produced an accepted external rate of 46,875,216.657835 ticks/s
   (+4.622 ppm from nominal), with conservative bounds
   46,873,322.822335–46,877,253.154334 ticks/s. Calibration ID
   t64:count_calibration:v1:3ff7f99a72e857d4ea29200f is bound to the exact
   runtime hardware profile by
   t64:count_clock_binding:v1:fb4aa9c6b79c564cca475661. Continue requiring raw
   start/issue/end Count endpoints in every new physical suite; derived seconds
   must name this binding (or a later explicitly accepted replacement).
3. **Maintain the physically validated PI correctness baseline.** Physical
   schema-18 revision 2 has exercised the independent RDRAM 0x800 destination
   edge plus transaction-scale/alignment matrix under qualified PI 5/7/15/1,
   with all byte/CRC/guard checks passing. Keep malformed or unsupported
   alignment behavior separate, and use this correctness matrix as a
   qualification gate for future PI timing-register candidates.

4. **Treat the 32-byte alignment anomaly as resolved noise unless future
   evidence reopens it.** Physical revision 5 repeated all eight alignment
   cells seven times in rotated order with 56/56 correctness passes. The prior
   source_mod_8=6,dst_mod_16=0 220-tick datum became
   [185,167,184,185,185,167,185] (median 185), indistinguishable from the
   common ~185-tick mode. Do not add a source-mod-8=6 alignment penalty to the
   PI model.
5. **Use physical SC64 source-boundary evidence as measured constraints.**
   Revision 3 found no large 2 KiB row cliff: cross-by-8 is essentially neutral
   while half-crossing adds only about 16-17 raw Count ticks. Revision 4 found
   48/48 correct 64 KiB boundary cases against an independently stitched
   non-crossing oracle, with no distinct 1/4-KiB crossing penalty. Retain the
   small rev3 placement effect as a replication/model-fit candidate, but do not
   add a standalone 64 KiB decode penalty.

6. **Finish a clean physical schema-15 Stage-4 38/38 run.** Use the bounded
   Case-18 FFN path and recent ABI/scratch fixes. Preserve any new failure as a
   checkpoint and route it into the smallest Stage-1/2/3 regression probe
   instead of growing Stage 4 into a generic hardware test suite.
7. **Maintain and replicate the Falcon-scale schema-17 revision-3 calibration.**
   The exact 221,184-byte PI slab and every other feature required by the five
   Falcon projection plans are now physically measured and normalized from one
   complete 72-observation run. All five plans report zero out-of-range nodes.
   Repeat the revision-3 run under selected cold/warm and host/cart conditions,
   but do not merge mixed-overlap evidence into isolated primitive fits. Treat
   large residuals or first-sample effects as explicit follow-up experiments.
8. **Use schema-16 overlap only where calibration residuals demand it.** Add
   bounded CPU/RSP/PI/SP overlap combinations to answer specific scheduler
   uncertainty rather than expanding the suite indiscriminately.
9. **Challenge the now-fully-covered Chakra scheduler.** All five Falcon
   projection plans now schedule from the same revision-3 physical primitive
   calibration with zero extrapolation. Candidate `5d10...` is currently the
   minimum estimated wall-tick plan because it minimizes activation/weight SP-DMA
   granularity while preserving the same PI/RSP/result-store work. Export these
   predictions to Perfetto, integrate only physically justified contention
   behavior, and repeat Stage-5 composed archetypes to compare measured wall
   intervals against predictions. Treat disagreement as a modeling/calibration
   signal rather than an invitation to fit from Ares timing.
10. **Add mapped physical events for Stage 6.** Emit stable model/operator/
    layout/candidate/mapping/kernel/`plan_node_id` identities with exact raw CP0
    intervals so measured physical events can overlay the timing-free Chakra
    plan without fuzzy label joins.
11. **Use Falcon as an integrated validation consumer.** Compare physical Falcon
    prefill/token/stage measurements against the component-calibrated model,
    while keeping end-to-end evidence out of primitive fitting. Promote only
    candidates that survive both component/co-design calibration and
    end-to-end correctness/quality checks.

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
