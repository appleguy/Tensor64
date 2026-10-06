# Tensor64 ML Co-Design Architecture Synthesis and Sequential Implementation Plan

**Status:** Canonical implementation direction  
**Date:** 2026-10-05  
**Repository state reviewed:** main at 57309a47e3bfd470e5070dd7ef265d12c5eb2052  
**Scope:** Workload representation, mapping/search, calibrated performance modeling, execution plans, traces, physical correlation, and simulator escalation for Tensor64.

## 1. Purpose

Tensor64 now has four substantial research inputs that cover complementary parts of the ML hardware/software co-design problem:

1. [ML co-design infrastructure deep research report 1](ML_CODESIGN_INFRASTRUCTURE_DEEP_RESEARCH_REPORT_1_2026-10-04.md)
2. [ML co-design infrastructure deep research report 2](ML_CODESIGN_INFRASTRUCTURE_DEEP_RESEARCH_REPORT_2_2026-10-04.md)
3. [General open-source ML workload simulation stacks survey](OPEN_SOURCE_ML_WORKLOAD_SIMULATION_STACKS_FOR_HARDWARE_SOFTWARE_CODESIGN_2026-10-04.md)
4. [ML workload IR, graph, trace, and interchange formats deep research](ML_WORKLOAD_IR_GRAPH_TRACE_FORMATS_DEEP_RESEARCH_2026-10-04.md)

Those reports intentionally explored different parts of the design space and do not always recommend the same starting point. This document is the decision record that reconciles them into one implementation architecture for Tensor64.

The central conclusion is:

> Tensor64 should reuse existing graph, mapping, execution-DAG, and trace standards immediately, while owning only the calibrated N64-specific cost/resource semantics that no existing framework can provide.

This is a refinement of the earlier phrase "Tensor64-native analytical model first." Tensor64 should **not** begin by inventing a Tensor64 graph IR, contraction language, execution DAG, or trace format. It should begin with existing tools and formats from day one. The Tensor64-native component is the relatively narrow but essential layer that models the physical Nintendo 64 + SummerCart64 resources, timing, contention, and overlap.

Physical-console measurements remain the ultimate timing ground truth.

## 2. The target is not a conventional ML accelerator

The chosen architecture is driven by the unusual target:

- VR4300 / R4300-class CPU
- tiny CPU caches
- RSP programmable vector coprocessor
- 4 KiB RSP IMEM
- 4 KiB RSP DMEM
- explicit SP DMA between RDRAM and RSP local memory
- shared RDRAM and contention among hardware clients
- explicit PI DMA / cartridge streaming through SummerCart64
- explicit synchronization and queueing
- substantial CPU/RSP/PI/SP overlap opportunity
- physical timing profiles that may depend on PI timing, RI/RDRAM tuning, alignment, transfer size, and concrete console/SC64 configuration

The RSP is not a systolic array. The console is not a multi-core NPU. The PI path is not ordinary DRAM. Therefore no generic accelerator simulator should be allowed to define Tensor64's timing truth.

The right abstraction is a heterogeneous resource/event system whose operation costs are empirically calibrated.

## 3. Canonical representation stack

Tensor64 should use a layered representation rather than one universal IR.

~~~text
PyTorch / Hugging Face
        |
        | source capture / import provenance
        v
torch.export / FX
        |
        v
+------------------------------------------------------------+
| CANONICAL SEMANTIC WORKLOAD                                |
| ONNX                                                       |
|                                                            |
| logical tensors, operators, shapes, quantization semantics |
| explicit recurrent/KV/state inputs and outputs             |
| external parameter data                                    |
| custom domains/functions only where genuinely necessary    |
+------------------------------------------------------------+
        |
        +-----------------------> StableHLO / MLIR / IREE
        |                         optional compiler path
        |
        +-----------------------> TVM Relax / TensorIR
        |                         optional compiler path
        |
        v
contraction extraction
        |
        v
+------------------------------------------------------------+
| ANALYTICAL MAPPING BACKEND                                 |
| Timeloop v4 problem + architecture + mapping artifacts     |
|                                                            |
| generated backend artifacts, not Tensor64's universal IR   |
| contraction tiling, reuse, storage placement, traffic      |
+------------------------------------------------------------+
        |
        | retain several feasible mappings
        v
+------------------------------------------------------------+
| MAPPED EXECUTION PLAN                                      |
| Chakra Execution Trace protobuf used as a dependency DAG   |
|                                                            |
| CPU / RSP / PI / SP events                                 |
| data dependencies                                           |
| control and buffer-reuse dependencies                       |
| tensor64.* resource-binding attributes                      |
| no authoritative physical timing                            |
+------------------------------------------------------------+
        |
        v
+------------------------------------------------------------+
| TENSOR64 N64 CALIBRATED COST + SCHEDULING BACKEND          |
|                                                            |
| CPU cost                                                    |
| RSP cost                                                    |
| SP DMA                                                      |
| PI / SC64 service                                           |
| shared RDRAM                                                |
| sync / queue costs                                          |
| contention and legal overlap                                |
| calibrated uncertainty                                      |
+------------------------------------------------------------+
        |
        v
+------------------------------------------------------------+
| PERFETTO TIMELINES                                          |
|                                                            |
| analytical prediction                                      |
| emulator/simulator observation                              |
| physical N64 measurement                                   |
| all correlated by stable IDs and explicit provenance       |
+------------------------------------------------------------+
        ^
        |
T64HW02 / existing compact target-side physical telemetry
~~~

Each format owns the abstraction it is good at. None becomes a universal Tensor64 IR.

## 4. Canonical semantic graph: ONNX

### Decision

**ONNX is the canonical persisted semantic workload representation.**

StableHLO is a valuable secondary compiler interchange, not the canonical model database.

### Why ONNX wins

For Tensor64, ONNX gives the best combination of:

- framework-neutral graph interchange
- protobuf serialization
- broad PyTorch/Hugging Face interoperability
- symbolic tensor dimensions
- custom functions and operator domains
- current low-bit tensor support
- external tensor data
- graph functions/subgraphs
- explicit state inputs and outputs
- easy host-side inspection without embedding a full compiler stack
- compatibility with ZigZag and many other analysis paths
- no commitment to TVM, MLIR, OpenXLA, or any single compiler

The semantic graph should describe **what is computed**, not how the N64 computes it.

For example, a projection remains a logical MatMul/GEMV-like operation. RSP tiling, PI chunks, double buffering, SP DMA, physical pack layout, or CPU epilogue placement must not be embedded into the semantic ONNX graph.

### Recurrent and stateful execution

Falcon-H1 decode should initially be modeled as one decode step with recurrent/KV/state values as explicit inputs and outputs. Recurrence occurs between invocations. ONNX Loop/Scan remains available if an in-graph loop is ever needed, but the first implementation does not need it.

### Physical weight layout

Logical tensor semantics and physical cartridge packing must stay distinct.

ONNX may identify a logical tensor and external parameter data. Tensor64's small layout overlay binds that semantic tensor to a concrete deployed representation such as:

- tensor64 pack file
- byte offset and length
- physical quantization packing
- group size
- tile order
- alignment
- scale tensor relationship

Changing the physical packing must not require changing the semantic model.

## 5. Timeloop from day one, but not as the N64 timing oracle

### Decision

**Timeloop v4 should be integrated in the first vertical slice.**

The earlier plan to build a standalone native analytical model and only later integrate Timeloop is superseded.

However, Timeloop does not own total N64 latency.

### Timeloop should answer

- What is the contraction iteration space?
- What tilings are legal?
- What reuse does a mapping produce?
- What storage level receives each tensor tile?
- How much data moves at each modeled hierarchy level?
- Which mappings reduce data movement?
- Which candidate schedules should be evaluated further?

### Tensor64 must answer

- How long does this particular RSP kernel take?
- What does INT4 unpack/dequantization cost?
- Is the generated candidate actually IMEM/DMEM feasible after real scratch usage?
- What are PI issue/setup/completion characteristics?
- What does SP DMA cost?
- How do CPU, RSP, PI, SP, and shared RDRAM interfere?
- Which events may overlap?
- How much latency is exposed versus hidden?
- What uncertainty applies to the prediction?

### Required adapter behavior

ONNX contraction-like operators should mechanically lower to Timeloop problem descriptions.

A representative GEMV is logically:

    Y[o] += W[o,k] * X[k]

The adapter must generate:

- Timeloop problem
- RSP-oriented architecture description
- mapping constraints
- reproducible search configuration
- retained candidate mappings
- mapping IDs and hashes that flow into later Chakra and physical telemetry records

Timeloop results are backend artifacts and should be checked into experiment outputs when useful for reproducibility, but Timeloop YAML is not the canonical Tensor64 workload graph.

### Timeloop acceptance

Before trusting Timeloop search results:

- static operation and byte counts must agree with Tensor64 hand/native accounting to within 1% where exact agreement is not possible and exactly where deterministic byte accounting should be exact;
- mappings must obey actual DMEM/IMEM and alignment constraints;
- retained mappings must be materially diverse rather than superficial permutations;
- at least one nontrivial mapped candidate should be physically competitive, or Timeloop must materially reduce the engineering cost of mapping enumeration.

If Timeloop does not satisfy these criteria, it remains a useful analytical cross-check but must not block the rest of the Tensor64 stack.

## 6. Chakra as the mapped execution-plan DAG

### Decision

**Adopt Chakra Execution Trace protobuf as the persisted mapped execution-plan DAG.**

Do not use Chakra timing fields as Tensor64 timing truth.

### Why Chakra fits

The current schema already has concepts close to the missing Tensor64 layer:

- compute nodes
- memory load/store nodes
- storage/data-operation nodes
- explicit control dependencies
- explicit data dependencies
- tensor/storage identity
- arbitrary typed attributes

This is enough to represent plans containing:

- PI DMA
- SP DMA
- RSP compute
- CPU compute
- synchronization
- explicit dependency chains
- double-buffer reuse dependencies
- prefetch
- legal overlap

### Chakra timing caveat

Chakra's standardized timing fields are microsecond-resolution integers. That is too coarse for N64 cycle-scale events. Tensor64 must therefore treat Chakra primarily as a **plan/dependency format**, not a measurement trace.

Predicted or observed fine-grained timing belongs in Perfetto.

### Minimal attribute namespace

Do not fork Chakra. Use typed custom attributes.

The initial namespace should be deliberately small:

    tensor64.artifact_kind
    tensor64.resource_id
    tensor64.src_space
    tensor64.dst_space
    tensor64.buffer_id
    tensor64.bytes
    tensor64.contention_group
    tensor64.semantic_op_id
    tensor64.mapping_id
    tensor64.kernel_id
    tensor64.hardware_profile_id

Use standard Chakra tensor/storage fields instead of duplicating them whenever possible.

The canonical plan should have:

    tensor64.artifact_kind = EXECUTION_PLAN

Predicted, simulated, emulator-observed, and physically measured timing must never overwrite the plan artifact.

## 7. Perfetto as prediction and measurement trace

### Decision

**Use Perfetto as the normalized timing/analysis trace for predictions, emulator/simulator observations, and physical N64 measurements.**

Keep the artifacts distinct by provenance and preferably by file.

Recommended artifacts:

    plan.chakra.pb
    prediction.perfetto-trace
    ares.perfetto-trace
    physical.perfetto-trace

They may be merged for visualization, but the underlying records must stay distinguishable.

### Why Perfetto fits

Tensor64 needs:

- nanosecond-level normalized timestamps
- preserved raw console counters
- duration slices
- resource tracks
- counters
- causal flows
- custom annotations
- custom clock-domain conversion
- SQL analysis
- mature visualization

Perfetto supplies all of these without asking the N64 to emit protobuf during inference.

### Provenance

Every event must carry a closed provenance classification:

    ANALYTICAL_PREDICTION
    SIMULATOR_PREDICTION
    EMULATOR_OBSERVATION
    PHYSICAL_MEASUREMENT

Other essential correlation fields include:

    tensor64.plan_node_id
    tensor64.semantic_op_id
    tensor64.mapping_id
    tensor64.run_id
    tensor64.model_revision
    tensor64.hardware_profile_id
    tensor64.calibration_revision
    tensor64.raw_clock_domain
    tensor64.raw_start_counter
    tensor64.raw_end_counter
    tensor64.uncertainty_ns

Raw counters should be preserved even after host-side clock conversion so that future calibration changes do not destroy the original observation.

## 8. The irreducible Tensor64-native layer

Tensor64 does need native infrastructure, but much less than originally contemplated.

The irreducible persisted schema is a **small resource/calibration/layout overlay**, not a new graph IR.

### Resource model

The first version should name at least:

- cpu
- rsp
- rdram
- rsp_dmem
- rsp_imem
- sp_dma
- pi_dma
- cartridge
- synchronization/queue resources where needed

A minimal manifest can be YAML or JSON validated by JSON Schema.

Example conceptual shape:

~~~yaml
schema_version: 1

resources:
  - id: cpu
    kind: compute
    clock_domain: cpu

  - id: rsp
    kind: compute
    clock_domain: rsp

  - id: rdram
    kind: memory
    capacity_bytes: 8388608
    contention_group: rdram_service

  - id: rsp_dmem
    kind: memory
    capacity_bytes: 4096

  - id: rsp_imem
    kind: memory
    capacity_bytes: 4096

  - id: sp_dma
    kind: dma
    src: rdram
    dst: rsp_dmem
    contention_group: rdram_service

  - id: pi_dma
    kind: dma
    src: cartridge
    dst: rdram
    contention_group: rdram_service

contention_models:
  - id: rdram_service
    model: tensor64:rdram_calibrated_v1
    calibration_ref: calib/rdram-profile.json
~~~

Exact values come from actual target configuration and calibration; the manifest only supplies stable semantics.

### Hardware profiles

Hardware configuration must be versioned.

A HardwareProfile should include, as applicable:

- console identity/provenance
- SC64 firmware/version
- ROM/source/model/config hashes
- PI timing profile and registers
- RI/RDRAM profile and registers
- service curves
- alignment/size regimes
- cache assumptions
- RSP kernel revision
- contention coefficients or service model
- calibration run set
- calibration date/revision
- fit method
- validity domain
- uncertainty/error model

Ares and physical N64 data must never share one HardwareProfile.

Aggressive PI or RI/RDRAM timing settings are separate hardware-profile dimensions, not global constants.

## 9. Scheduler model: resource/event DAG, not additive magic

The calibrated predictor should be implemented as a resource-constrained event DAG.

Avoid a model of the form:

    total = compute + memory + dma + sync - magic_overlap

because overlap is not a scalar correction. It follows from dependencies, resources, queueing, and event duration.

The scheduler should compute wall time from the critical path of a mapped plan while respecting resource constraints.

The initial event/resource vocabulary can be small:

- CPU_PIPE
- RSP_CORE
- SP_DMA
- PI_DMA
- shared RDRAM service
- synchronization/queue
- named buffers / DMEM capacity

Each event needs:

- stable plan node ID
- event type
- required resource(s)
- dependencies
- bytes or operation counts
- alignment/address class where relevant
- buffer identity
- legal-overlap metadata
- kernel/mapping IDs
- cost-model reference

A full general discrete-event simulator is not required for the MVP. A deterministic scheduler over this constrained resource set is enough.

## 10. Physical timing semantics are authoritative

The existing physical benchmark work must be consumed, not reinvented.

Relevant current documentation includes:

- [Physical N64 benchmark ladder](PHYSICAL_N64_BENCHMARK_LADDER.md)
- [Ares timing model and hardware correlation](ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md)
- [Real hardware telemetry ROM plan](REAL_HARDWARE_TELEMETRY_ROM_PLAN.md)
- [RDRAM/RI tuning plan](N64_RDRAM_RI_TUNING_PLAN_2026-10-04.md)
- [RDRAM/RI tuning handoff](HANDOFF_RDRAM_RI_TUNING_2026-10-04.md)

The host-side normalizer must preserve the distinctions already established in the repository:

- wall/end-to-end interval
- PI bytes issued
- CPU-visible PI blocking/exposed wait
- PI issue-to-observed-completion where explicitly instrumented
- RSP submit-through-observed-drain interval
- CPU epilogue interval
- emulator guest ticks
- physical console ticks/counters

In particular:

> Never infer PI wire/service throughput by dividing issued PI bytes by CPU-visible blocking time.

DMA and compute may overlap, so exposed wait is not total DMA duration.

Similarly, component timers must not be naively summed to validate wall time when overlap exists.

## 11. Target-side telemetry remains compact

The physical N64 should not construct Chakra or Perfetto messages.

Continue using a small fixed binary telemetry ABI such as the existing T64HW02 infrastructure. Host-side tooling should normalize it to MeasurementRecords and emit Perfetto.

The target needs only enough information to preserve:

- event/correlation ID
- raw counter/timestamp
- event kind
- resource ID
- optional value such as byte count or counter
- checkpoint/run provenance as already supported by the physical harness

This transport ABI is not a competing persistent trace format.

## 12. Stable identity across every layer

The implementation must establish stable IDs early. Without them, prediction-versus-measurement correlation will degrade into fragile timestamp/name heuristics.

At minimum:

- model_id / model_revision
- semantic_op_id
- tensor_id
- layout_id
- kernel_id
- candidate_id
- mapping_id
- plan_node_id
- hardware_profile_id
- calibration_revision
- run_id

The expected lineage is:

    ONNX semantic op
        -> extracted contraction
        -> Timeloop mapping
        -> Tensor64 candidate
        -> Chakra plan nodes
        -> predicted Perfetto events
        -> physical telemetry IDs
        -> physical Perfetto events

The same plan_node_id should join prediction and observation mechanically.

## 13. First decisive milestone: Falcon quantized projection predictor

The first milestone remains deliberately narrow.

Before attempting whole-model co-design, Tensor64 must be able to predict and rank real candidate implementations of representative Falcon-H1 quantized projections.

### Primary shape suite

Start with:

1. 768 x 512
2. 512 x 768
3. 512 x 512
4. 1696 x 512

A vocabulary-head slice/full case can follow after the basic system is stable.

Use the actual Tensor64 packed format and real pack/slab geometry, not idealized four-bit byte counts.

### Candidate matrix

Build approximately 24-48 physically runnable candidates covering useful combinations of:

- CPU versus RSP execution
- row/tile sizes
- serial versus pipelined PI/RSP operation
- one versus two staging buffers
- PI chunk sizes spanning measured service regimes
- cache policies where applicable
- RSP epilogue alternatives
- submit/batching variations
- production-safe PI timing profile
- separately characterized alternate PI/RI profile only when safe and explicitly versioned

This matrix should reuse the existing model-shaped benchmark and physical telemetry infrastructure.

### Prediction before observation

For held-out evaluation, persist prediction artifacts **before** ingesting the corresponding physical candidate timings.

That protects the validation from hindsight leakage.

## 14. Calibration methodology

The first HardwareProfile should be fitted from primitive measurements rather than from the held-out Falcon candidate wall times.

Use:

- CPU loop/memory microbenchmarks
- RSP vector/GEMV microbenchmarks
- SP DMA size/alignment curves
- PI issue-to-completion service curves from uncontaminated measurements
- PI alignment/chunk behavior
- RDRAM/RI measurements
- PI + RSP / CPU contention measurements
- setup and synchronization costs

Prefer:

- constrained robust regression
- piecewise interpolation
- low-dimensional physically interpretable models

Avoid a global magic scale factor.

Parameters should retain meanings such as:

- setup ticks
- bytes-per-service-region
- size/alignment knots
- per-tile compute costs
- cache regime
- synchronization cost
- contention term

Prediction uncertainty is required. If two candidates are inside the modeled uncertainty band, the result should be "unresolved; run both on hardware," not fake precision.

## 15. Two separate success gates

Tensor64 must distinguish **candidate-ranking usefulness** from **absolute latency accuracy**.

### Gate A: useful co-design predictor

A model may be valuable even if absolute timing still has moderate error.

Target acceptance:

- Spearman rank correlation >= 0.90 overall
- >= 90% correct pairwise ordering for candidates separated by at least 3% physical latency
- predicted winner regret <= 5% versus physical best
- physical best appears in predicted top 3 for each primary shape
- CPU-versus-RSP winner correct for all primary shapes, or >= 90% on a larger ladder
- deterministic issued-PI-byte prediction exact; discrepancy is an accounting bug
- wall-latency median absolute percentage error <= 15%
- wall-latency p90 absolute percentage error <= 25%

If Gate A passes, the model is allowed to prune/search candidates.

### Gate B: credible absolute predictor

Stricter target:

- median wall-latency error <= 10%
- p90 wall-latency error <= 15%
- PI central service estimate <= 10% error on uncontaminated held-out cases
- RSP observed interval <= 10-15% error
- overlap-fraction absolute error <= 0.08
- no systematic residual trend large enough to reverse important rankings

Do not block useful architecture search solely because Gate B has not yet passed if Gate A is already strong.

## 16. Residual-driven refinement

Every prediction/measurement mismatch should be classified rather than immediately adding model complexity.

Initial residual taxonomy:

- measurement noise
- missing static accounting
- CPU cache/pipeline
- RSP dependency/local-store
- PI size/alignment/locality
- SP DMA
- RDRAM contention/arbitration
- synchronization/queue
- schedule/overlap
- hardware-profile drift or unsafe timing
- unknown

Add model complexity only when:

1. the residual is systematic;
2. there is a plausible hardware mechanism;
3. the change improves a predeclared held-out metric;
4. it does not materially degrade ranking elsewhere; and
5. the added parameter remains interpretable.

## 17. Role of the surveyed external tools

### Direct / early dependencies

**ONNX**
- canonical semantic workload

**Timeloop v4**
- first mapping/search backend for contractions
- generated workload/architecture/mapping artifacts

**Chakra**
- persisted mapped execution-plan DAG

**Perfetto**
- normalized prediction/simulation/physical trace and analysis surface

**Existing Tensor64 physical harness**
- physical timing authority and calibration input

### Optional adapters and later compiler tools

**StableHLO**
- secondary compiler interchange when entering OpenXLA/MLIR/IREE

**MLIR**
- strong candidate for an eventual serious compiler backend
- especially linalg, affine/scf, memref, async, vector
- memref memory spaces and DMA constructs map unusually well to RDRAM/DMEM/explicit transfers
- a tiny Tensor64 dialect may eventually be justified for genuinely N64-specific intrinsics, but not for model serialization

**TVM Relax / TensorIR**
- possible graph/schedule/codegen path after the calibrated cost model already works
- do not make TVM IR canonical

**ZigZag**
- independent analytical/mapping cross-check
- useful model diversity because it can ingest ONNX
- not a second required core dependency

**Accelergy**
- later energy/action accounting if physical power characterization becomes a project goal

### Bounded fidelity experiments

**CEN64**
- first N64-specific simulator escalation candidate
- preferred before gem5 for questions involving N64 timing/arbitration because it starts from the target architecture

**SMAUG + gem5-Aladdin**
- worth one bounded experiment because its conceptual decomposition resembles CPU + accelerator + DMA + shared memory
- do not place on the critical path
- retain only if a small prototype naturally represents the Tensor64 problem and usefully predicts/ranks measured schedules

**gem5**
- later CPU/cache/pipeline escalation only if residuals show that CPU microarchitecture error is limiting co-design decisions

### Cross-check/reference, not critical path

- MAESTRO: dataflow/reuse theory
- STONNE: cycle-level accelerator methodology/activity counters, but wrong base microarchitecture for RSP
- SCALE-Sim: systolic methodology only
- ONNXim: event/scheduling/memory methodology, but wrong NPU machine model
- VTA: excellent compiler/hardware co-design inspiration
- Gemmini/Chipyard/FireSim: RTL/full-system methodology; directly relevant only if Tensor64 eventually has credible N64-like RTL to run
- Accel-Sim: GPU methodology/reference
- ASTRA-sim: distributed systems; not relevant to the single-console critical path

## 18. High-fidelity escalation gates

### CEN64 go/no-go

Only escalate after:

1. measurement repeatability is established;
2. static byte/op accounting is correct;
3. the relevant physical HardwareProfile has been recalibrated;
4. Gate A still fails or a consequential misranking remains; and
5. residuals point toward N64-specific timing behavior a simulator could expose.

Start with aggregate region/resource counters rather than giant instruction traces.

Continue investment only if CEN64:

- reaches approximately rho >= 0.90 ranking correlation on a useful held-out subset; or
- reduces the targeted residual by roughly 30%; or
- clearly explains important candidate misrankings.

Otherwise stop.

### SMAUG + gem5-Aladdin go/no-go

Run only a bounded spike on one already-measured projection schedule set.

Keep it only if it can represent CPU/RSP/DMA/shared-memory overlap without replacing most of the framework and if it improves decomposition or candidate ranking enough to justify maintenance.

If the prototype immediately becomes "rebuild the N64 inside Aladdin," stop and prefer CEN64/native modeling.

### gem5 go/no-go

Only proceed if:

- remaining error is specifically CPU-heavy/cache-sensitive;
- the calibrated native CPU model remains >15% wrong on held-out CPU cases;
- that error changes CPU/RSP/schedule decisions; and
- CEN64 is insufficient.

The first gem5 prototype should be CPU-only microbenchmarks. Do not build an elaborate RCP/RSP device model unless decision metrics improve first.

## 19. Suggested repository structure

A practical initial layout:

~~~text
codesign/
  README.md

  schemas/
    resource_manifest.schema.json
    layout_overlay.schema.json

  tensor64_codesign/
    __init__.py
    ids.py
    onnx_import.py
    contraction.py
    timeloop.py
    chakra.py
    resources.py
    calibration.py
    scheduler.py
    prediction.py
    perfetto.py
    telemetry.py
    residuals.py
    metrics.py

  configs/
    hardware/
      physical-safe.yaml
      ares.yaml
    falcon/
      projection_suite.yaml

  experiments/
    falcon_projection_v1/
      split.yaml
      candidates.yaml

  adapters/
    timeloop/
    zigzag/

  tests/
    ...
~~~

This is illustrative rather than sacred. Prefer integration with existing repository conventions over creating parallel infrastructure.

## 20. Sequential implementation plan

### Phase 0: freeze semantics and inventory current evidence

Deliverables:

- document timing-field semantics from current T64HW02 and model-shaped benchmarks;
- define stable ID rules;
- define resource/calibration manifest schema;
- define layout overlay schema;
- identify existing physical measurements usable for primitive calibration;
- explicitly separate physical and Ares profiles.

No new simulator is needed.

**Exit condition:** a host tool can parse current evidence without conflating issued bytes, exposed wait, issue-to-completion, RSP observed interval, wall time, or emulator ticks.

### Phase 1: one real ONNX projection

Deliverables:

- obtain/export a real Falcon-H1 projection;
- canonicalize it as ONNX;
- preserve logical quantization semantics;
- bind real Tensor64 packed weight data through the layout overlay;
- implement a small inspector that prints exact shape, dtype/quantization, parameter bytes, state/dependency information, and stable semantic IDs;
- add round-trip/schema tests.

Start with 768 x 512.

**Exit condition:** Tensor64 can identify the exact real projection from ONNX without depending on Timeloop, TVM, or MLIR.

### Phase 2: Timeloop contraction adapter

Deliverables:

- extract the projection contraction;
- generate Timeloop v4 problem;
- generate an RSP-oriented Timeloop architecture from Tensor64 resource data;
- generate mapping constraints;
- enforce real DMEM feasibility;
- run search;
- retain multiple mappings;
- assign mapping/candidate IDs;
- validate operations/bytes against independent Tensor64 accounting.

**Exit condition:** generated counts agree and several physically meaningful mappings survive legality checks.

### Phase 3: materialize mapped execution in Chakra

For each retained mapping, emit a plan with nodes such as:

- PI weight-slab transfer
- SP DMA into DMEM
- RSP GEMV/dequant compute
- optional concurrent CPU work
- CPU epilogue
- double-buffer/control dependencies
- next-slab prefetch where legal

Deliverables:

- Chakra protobuf writer
- Tensor64 attribute namespace
- deterministic stable plan_node_id assignment
- plan validator
- human-readable plan dump for debugging

Do not populate fine timing as authoritative Chakra timing.

**Exit condition:** the plan is a complete dependency/resource description before any cost model is applied.

### Phase 4: calibrated Tensor64 scheduler

Implement the minimal deterministic resource scheduler and first cost functions.

Deliverables:

- PI service model
- SP DMA service model
- RSP projection-kernel model
- CPU epilogue model
- shared-RDRAM contention model
- synchronization/setup model
- uncertainty propagation sufficient to mark close candidates unresolved
- critical-path and bottleneck reporting

Fit from primitive measurements only.

**Exit condition:** every Chakra node receives predicted start/end/duration from a named calibration revision, and the wall prediction comes from the resource-constrained schedule rather than additive component summation.

### Phase 5: Perfetto export

Deliverables:

- prediction trace
- CPU/RSP/PI/SP tracks
- flows matching plan dependencies
- byte/occupancy counters where useful
- plan IDs and calibration provenance as annotations
- host-side physical telemetry converter to the same event vocabulary

**Exit condition:** prediction and physical data can be opened together and joined by plan_node_id rather than timestamps/names.

### Phase 6: first held-out physical candidate ladder

Generate the initial 24-48 candidate matrix across the primary projection shapes.

Before physical runs:

- freeze candidate definitions;
- freeze held-out split;
- persist predictions.

Then run on physical N64 + SC64 using the established safe profile and existing crash/watchdog/recovery mechanisms.

Deliverables:

- prediction records
- physical records
- joined comparison table
- Perfetto overlays
- residual classification
- Gate A and Gate B scorecard

**Exit condition:** either Gate A passes or there is a concrete residual-driven plan explaining why it does not.

### Phase 7: improve only from residual evidence

If Gate A fails:

- first fix semantics/static accounting;
- then primitive calibration;
- then schedule/resource constraints;
- then individual subsystem cost models.

Do not respond to failure by immediately adding TVM, gem5, or another simulator.

### Phase 8: Timeloop usefulness decision and ZigZag cross-check

Once the physical projection ladder exists:

- quantify how often Timeloop's retained mappings contain the physical winner/top candidates;
- check whether Timeloop actually saves search effort;
- run a small ZigZag cross-check over equivalent semantic work where practical;
- investigate disagreements rather than averaging them.

### Phase 9: Stage 5 / layer archetypes

Ingest and model the existing layer-archetype physical benchmarks.

Require the model to work across:

- compute-dominant cases
- PI-streaming-dominant cases
- state/RDRAM-dominant cases
- mixed CPU/RSP overlap cases

This is the bridge from one projection to a meaningful model-level predictor.

### Phase 10: compiler integration only when justified

Choose TVM or MLIR only after manual candidate construction is demonstrably a bottleneck.

A likely MLIR path is:

    ONNX / StableHLO
        -> linalg
        -> affine / scf
        -> memref memory spaces + DMA
        -> async dependencies
        -> vector
        -> Tensor64 RSP lowering

A likely TVM path is:

    ONNX
        -> Relax
        -> TensorIR
        -> Tensor64 cost queries / schedule search
        -> N64/RSP lowering

Do not choose between them before the calibrated predictor has proven useful.

## 21. Implementation discipline

The implementation agent should work sequentially and keep each layer independently testable.

For every phase:

1. run the repository's required main-only preflight before repository operations;
2. inspect and reuse current benchmark/telemetry code before adding parallel infrastructure;
3. make small commits directly to main;
4. run subsystem-appropriate deterministic tests before every commit; the
   historical Falcon exact-output / exact-pack checks are opt-in for explicitly
   scoped Falcon regression work rather than repository-wide gates;
5. preserve the numerical contract of the subsystem being changed; prospective
   Tensor64 models may intentionally define new quantization, layout, and output
   contracts and are not required to remain bit-exact with Falcon;
6. keep all new co-design analysis host-side unless target instrumentation is genuinely required;
7. avoid touching live physical-console control while another worker owns the serial/testing channel;
8. record generated artifacts and provenance so experiments can be reproduced;
9. never report Ares guest timing as physical timing;
10. never infer PI throughput from CPU-visible blocking time.

## 22. What not to build

Unless a later measured need proves otherwise, do not build:

- a Tensor64 semantic graph IR
- a Tensor64 einsum/contraction language
- a Tensor64 mapped-execution graph schema
- a Tensor64 persistent trace/visualization format
- an N64-specific fork of Chakra
- a giant general-purpose discrete-event simulator
- a target-side protobuf/Perfetto encoder
- a TVM backend before cost-model validation
- a custom MLIR dialect before generic linalg/memref/async/vector have been exhausted
- a gem5 RSP/RCP model before CPU residuals justify it
- a system built around ONNXim, SCALE-Sim, STONNE, or Gemmini abstractions that would require pretending the RSP is a conventional NPU

## 23. Immediate first commits

A sensible first implementation sequence is:

1. add codesign README and schema skeleton;
2. add stable ID helpers and resource/layout manifest validation;
3. add ONNX projection fixture/importer/inspector;
4. add exact static accounting tests;
5. add Timeloop v4 adapter and generated 768 x 512 projection problem;
6. add RSP architecture/mapping constraints;
7. add candidate retention and IDs;
8. add Chakra plan generation;
9. add first deterministic resource scheduler;
10. add primitive calibration readers using existing telemetry;
11. add Perfetto prediction exporter;
12. add physical telemetry-to-Perfetto converter;
13. freeze the first held-out candidate matrix;
14. run and score the physical ladder;
15. only then decide what higher-fidelity or compiler work is justified.

## 24. Final decision record

The final choices are:

| Layer / question | Decision |
|---|---|
| Canonical semantic workload | **ONNX** |
| PyTorch capture | **torch.export / FX as import provenance** |
| StableHLO | **Secondary compiler interchange, not canonical** |
| Logical contractions | **Extract from ONNX; Timeloop problem and optionally MLIR linalg** |
| Mapping/search | **Timeloop v4 from the first vertical slice** |
| Timeloop timing | **Not authoritative for whole-N64 latency** |
| Independent mapping check | **ZigZag optional/cross-check** |
| Mapped execution plan | **Chakra ET protobuf + small tensor64.* attributes** |
| Fine-grained timing trace | **Perfetto** |
| Physical target telemetry | **Existing compact Tensor64/T64HW02 ABI, converted on host** |
| Architecture/calibration schema | **Small Tensor64-owned resource/calibration/layout overlay** |
| Predictor structure | **Resource/event DAG scheduler with calibrated subsystem costs** |
| Ultimate timing truth | **Physical Nintendo 64 + SummerCart64** |
| Ares | **Correctness and useful observation; separate profile, never physical timing truth** |
| First decisive workload | **Real Falcon-H1 quantized projection suite** |
| First success standard | **Candidate ranking Gate A before demanding publication-grade absolute timing** |
| First N64-specific simulator escalation | **CEN64, only if residual evidence justifies it** |
| SMAUG + gem5-Aladdin | **Bounded optional experiment** |
| gem5 | **Later CPU-specific escalation only** |
| TVM / MLIR | **Later compiler paths after predictor usefulness is proven** |
| Tensor64 native graph/trace IR | **Do not build** |

## 25. Core architectural principle

The project should aggressively reuse standards around the one part nobody else can provide.

ONNX says **what the model means**.

Timeloop says **how a tensor contraction might be tiled and moved through an accelerator-like hierarchy**.

Chakra says **what mapped events exist and what depends on what**.

Tensor64 says **how those events consume the actual N64 + SC64 resources and how long they are expected to take under a specific calibrated hardware profile**.

Perfetto says **when prediction, emulator/simulator observation, or physical hardware says those events happened**.

The physical N64 decides whether the prediction was right.

That division gives Tensor64 a standards-based co-design stack without surrendering the unusual machine-specific behavior that makes the project interesting in the first place.
