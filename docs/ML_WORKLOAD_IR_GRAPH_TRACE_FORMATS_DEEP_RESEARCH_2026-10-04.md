# Tensor64: Reusing Existing ML IRs, Mapping Formats, Execution DAGs, Architecture Schemas, and Trace Standards

## Executive recommendation

The cleanest architecture for Tensor64 is **not one universal IR**. The formats that are best at preserving ML semantics are conspicuously bad at saying “PI DMA this cartridge slab while the RSP computes on the other DMEM buffer,” while the formats that are good at execution timelines have essentially no business defining what a quantized Falcon projection *means*. Trying to force those layers together would create exactly the bespoke infrastructure Tensor64 is trying to avoid.

The recommended stack is:

```text
PyTorch / Hugging Face model
        │
        │ optional capture/import
        ▼
 torch.export / FX
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ CANONICAL SEMANTIC MODEL                                    │
│ ONNX                                                        │
│ - logical tensors and operators                             │
│ - symbolic dimensions                                      │
│ - explicit recurrent/state inputs and outputs               │
│ - INT4 / blocked quantization where expressible             │
│ - external weight data                                      │
└──────────────────────────────────────────────────────────────┘
        │
        ├──────────────► StableHLO / MLIR / IREE
        │                optional compiler interchange
        │
        ├──────────────► TVM Relax → TensorIR
        │                optional compiler/codegen path
        │
        ▼
 contraction extraction
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ANALYTICAL KERNEL BACKEND                                   │
│ Timeloop v4 Problem YAML                                    │
│       + Timeloop Architecture YAML                          │
│       + Timeloop Mapping YAML                               │
│ - generated, not canonical                                  │
│ - RSP contraction tiling / DMEM movement / mapping search   │
└──────────────────────────────────────────────────────────────┘
        │ selected mapping
        ▼
┌──────────────────────────────────────────────────────────────┐
│ MAPPED EXECUTION PLAN                                       │
│ Chakra Execution Trace protobuf, used as a DAG              │
│ - CPU/RSP/PI/SP events                                      │
│ - data dependencies                                         │
│ - control/buffer-reuse dependencies                         │
│ - Tensor64 resource-binding attributes                      │
│ - NO authoritative physical timing                          │
└──────────────────────────────────────────────────────────────┘
        │
        ├──────────► Tensor64 calibrated N64 cost/scheduler model
        │               +
        │            small resource/calibration manifest
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ PREDICTED / SIMULATED / MEASURED TIMELINES                  │
│ Perfetto protobuf / TrackEvent                              │
│ - nanosecond timestamps                                     │
│ - tracks, slices, counters, flows                           │
│ - prediction and hardware observations distinguished        │
│ - Perfetto UI + SQL analysis                                │
└──────────────────────────────────────────────────────────────┘
```

That recommendation follows directly from the boundaries in the underlying formats. ONNX is a versioned protobuf model IR with graph functions, metadata, symbolic dimensions and external tensor storage; current ONNX also has native 4-bit integer representation and blocked quantization support. StableHLO has a particularly strong formal compatibility story—portable artifacts are covered by a five-year backward-compatibility guarantee—and excellent compiler semantics, but it remains much more tightly coupled to MLIR/OpenXLA infrastructure. Timeloop v4, meanwhile, deliberately represents tensor workloads as Einstein-summation-style operation spaces with projections to data spaces, and its mapping format describes temporal/spatial loop mapping through an accelerator hierarchy. That is almost ideal for analyzing an RSP GEMV tile and almost completely wrong for representing a whole CPU+RSP+PI+SP concurrent inference step. Chakra is the closest existing open schema to Tensor64's missing **execution-plan/resource DAG** layer: its current protobuf has compute, memory-load/store, storage and data-operation node types, distinct control and data dependencies, timing fields and arbitrary typed attributes. But its standard timing fields are still integer **microseconds**, and the project's own open issue requesting finer time resolution explicitly calls out sub-microsecond compute nodes; that is a serious mismatch for cycle-scale N64 activity. Perfetto, by contrast, accepts nanosecond timestamps and gives Tensor64 tracks, duration slices, counters, causal flows, custom annotations, extensible protobuf payloads and custom clock-domain handling. The resulting ownership should therefore be:

| Representation layer | Tensor64 recommendation | Why |
|---|---|---|
| **Semantic computation graph** | **ONNX canonical** | Portable, lightweight protobuf, external data, symbolic shapes, custom domains, current low-bit support. |
| **Logical contraction** | Extract mechanically from ONNX; optionally represent in **MLIR `linalg`** | `linalg.generic` has explicit affine indexing maps and parallel/reduction iterator types. |
| **Mapping/schedule** | **Timeloop v4** artifact for supported contractions; MLIR Transform or TVM TensorIR only inside compiler paths | Mapping is backend-specific rather than universal. |
| **Hardware architecture** | **Small Tensor64 calibration/resource manifest**, generating Timeloop architecture; optional InfraGraph exporter | No mature existing format captures the N64's heterogeneous topology, shared RDRAM arbitration and empirically calibrated service laws together. Timeloop handles the accelerator-hierarchy subset well; InfraGraph is promising but still emerging. |
| **Execution-plan/resource DAG** | **Chakra ET protobuf + a small `tensor64.*` attribute namespace** | Best available reusable typed DAG; dependencies are first-class and protobuf extensibility is adequate. |
| **Simulation/prediction trace** | **Perfetto** | High-resolution timing, tracks, counters, flows, extensibility and excellent analysis/UI. |
| **Physical measurement trace** | **Perfetto after host-side conversion** | Same observable vocabulary as prediction without forcing the console to emit heavyweight protobuf; raw N64 cycles can be preserved as annotations. |

The important negative recommendation is equally strong: **Tensor64 should not invent its own semantic graph, its own contraction notation, its own execution DAG, or its own visualization trace format.** The only genuinely irreducible Tensor64-specific persisted data is the N64 resource/calibration model plus a very small extension namespace that binds generic DAG and trace events to N64 resources.

## Landscape of reusable formats

The landscape makes much more sense when the seven abstractions are kept separate. A format can be excellent in one row and genuinely terrible in the next.

**Semantic ML representations**

| Project / format | Status, owner, serialization and versioning | Intended abstraction, tooling and extensibility | Tensor64 assessment |
|---|---|---|---|
| **ONNX** | Linux Foundation/ONNX ecosystem; actively maintained. Protobuf `ModelProto`, explicit IR version plus imported operator-set versions; metadata properties and function definitions are part of the IR. | Framework-neutral model graph. Symbolic dimensions use named `dim_param`s; tensors can reside in external files with location, offset, length and checksum metadata. Custom operator domains and functions provide extension points. | **Best Tensor64 canonical semantic format.** Simple enough to inspect without embedding a compiler, yet broadly consumable. |
| **StableHLO** | OpenXLA; actively maintained MLIR dialect and portable artifact format. Explicit five-year backward compatibility policy for portable artifacts. | Compiler-oriented functional tensor program. Dynamic shapes, regions/control flow, quantized types and `custom_call`; `while` explicitly carries loop state. | **Excellent secondary compiler IR**, but not the preferred lightweight model database. |
| **OpenXLA HLO / MHLO** | HLO is XLA's compiler-level operation representation; MHLO was the MLIR-hosted predecessor/evolutionary path that led into StableHLO. StableHLO is now the portability-facing choice. | Rich compiler semantics, layouts and backend lowering concerns. | Use only as an implementation detail of an OpenXLA path; do not make HLO/MHLO a Tensor64 storage contract. |
| **MLIR `tensor`** | LLVM/MLIR core dialect; textual MLIR plus versioned MLIR bytecode. | Value-semantics tensor manipulation. It describes tensor values rather than physical storage. | Useful lowering substrate, not a model exchange format. |
| **MLIR `linalg`** | LLVM/MLIR core/contributed dialect. `linalg.generic` explicitly carries affine `indexing_maps` and iterator classifications such as `parallel` and `reduction`. | Structured tensor contractions and elementwise/reduction computation. | **Extremely good logical-contraction IR.** This is probably the strongest existing compiler-grade representation of the “what loop space is this tensor operation?” layer. |
| **MLIR `affine`** | LLVM/MLIR; maintained core dialect. Its maps/sets distinguish dimensions and symbolic quantities and directly model affine loop/tensor structures. | Polyhedral-style affine loops, indexing and dependence-friendly representations. | Valuable after semantic lowering; too low-level for canonical Falcon semantics. |
| **MLIR `scf`** | LLVM/MLIR core structured control-flow dialect. `scf.for` has explicit loop-carried SSA values. | Structured loops, conditions and parallel constructs. | Natural for decode loops and lower-level schedules; not model exchange. |
| **MLIR `vector`** | LLVM/MLIR. It provides target-independent virtual vector operations intended to lower toward hardware-vector dialects/ISAs. | Vectorized implementation IR. | Very attractive for an eventual RSP compiler backend; irrelevant to canonical model semantics. |
| **MLIR `memref`** | LLVM/MLIR. Memrefs can have layouts, strides and memory spaces; crucially, the dialect actually contains non-blocking `memref.dma_start` plus `dma_wait`. | Explicit buffers, aliases/views, memory spaces and transfers. | Surprisingly relevant to Tensor64's low-level implementation. A custom lowering can map cartridge/RDRAM/DMEM spaces and DMA operations quite naturally. |
| **MLIR TOSA** | Arm-originated TOSA specification with maintained MLIR dialect. It targets a bounded, implementation-friendly tensor operator set, including control flow, variables and explicit quantization semantics. | Portable tensor-level inference/code-generation contract aimed at CPUs, GPUs and NPUs. | Technically viable but less attractive than ONNX for Falcon/Hugging Face interchange and custom unusual operations. |
| **MLIR Transform dialect** | LLVM/MLIR; actively developed fine-grained transformation-control dialect, with tiling/vectorization/bufferization and other extension operations. | A program that *transforms another IR*. | Excellent compiler schedule language; **not an execution-plan DAG** and not a runtime trace. |
| **TVM Relax** | Apache TVM's current graph-level representation; TVM explicitly describes its current cross-level design as Relax at graph level plus TensorIR at tensor-program level. | High-level tensor programs, graph transformations, fusion and calls to lower-level tensor programs/libraries. | Strong compiler working IR if Tensor64 adopts TVM; weak choice for long-lived cross-tool serialization. |
| **TVM TensorIR / TIR** | Apache TVM's tensor-program representation and schedule system, central to current TVM. | Explicit loop/block/buffer implementation and scheduling. | Very useful for an RSP backend; analogous in role to combinations of MLIR linalg/affine/memref/vector. Not a semantic interchange standard. |
| **TVM Relay** | Architecturally important predecessor to Relax; TVM's current documentation and repository emphasize Relax/TensorIR instead. | Functional graph IR used by older TVM flows. | Study for lessons, but do not start a new Tensor64 interface around it. |
| **NNEF** | Khronos open standard. Stable registry version remains NNEF 1.0.5 from 2022; NNEF 2.0 is being developed openly. Khronos publishes parsers/tools and framework converters. | Framework-neutral neural-network exchange using a deliberately explicit, auditable representation. | Credible and pleasantly simple, but its ecosystem and modern low-bit/compiler interoperability are weaker than ONNX/StableHLO. Not the Tensor64 first choice. |
| **TensorFlow GraphDef / SavedModel** | TensorFlow GraphDef is protobuf and separately versioned; current TensorFlow guidance says direct GraphDef APIs are TF1-oriented and SavedModel is the preferred serialization. | TensorFlow operation/dataflow graph plus function library and checkpoints. | Mature but ecosystem-specific. A poor new canonical format unless Tensor64 becomes TensorFlow-centric. |
| **TensorFlow MLIR dialects** | TensorFlow compiler stack maps TF programs into MLIR dialects and then lower representations. | Compiler working IR rather than independent cross-framework model standard. | StableHLO is the more sensible Tensor64-facing entry into this ecosystem. |
| **PyTorch `torch.export` / EXIR / FX** | PyTorch's current AOT export path produces `ExportedProgram`; the underlying graph is FX, includes tensor metadata and supports symbolic `Dim`s with range/linear constraints. Custom ATen operators are supported; explicit higher-order ops represent conditionals/loops/maps/scans. | Faithful capture of PyTorch programs before deployment/compiler lowering. | **Excellent importer/source capture**, particularly for Hugging Face. Too PyTorch-specific and evolution-coupled to be Tensor64's durable canonical interchange. |
| **AOTInductor** | Current PyTorch compiler path consuming exported models and producing compiled artifacts. | Deployment compiler/package, not a portable semantic IR. | Potential source of implementation ideas, but not Tensor64 interchange. |
| **ExecuTorch ATen/Core-ATen/Edge/Backend dialects** | Current ExecuTorch documentation describes ATen dialect → Core ATen → Edge → backend-specific dialect, ultimately serialized for its runtime using FlatBuffers. Edge allows predefined edge ops and registered custom ops; backend dialects become target-aware. | Embedded/mobile AOT deployment. | Relevant precedent for an embedded N64 compiler, but it would effectively make Tensor64 an ExecuTorch backend. Not a neutral canonical representation. |
| **IREE compiler IRs** | IREE is actively maintained and imports ONNX, PyTorch, JAX and TensorFlow-family models; its compiler exposes Flow, Stream, HAL and VM dialect layers and supports bare-metal targets. | End-to-end executable lowering with host/device separation; IREE also externalizes large parameters as asynchronously accessible resources. | Architecturally fascinating for Tensor64, especially Stream/HAL, but these are compiler internals rather than external standards. |
| **TFLite/LiteRT FlatBuffer, OpenVINO IR, GGML/GGUF, SafeTensors** | Open formats/ecosystems with narrower roles. | TFLite/OpenVINO are deployment representations; GGUF/SafeTensors are primarily parameter/container formats rather than complete computation semantics. | Useful import/container compatibility only. They do not solve Tensor64's seven-layer representation problem. |

A key semantic distinction emerges here: **logical aliases/views and physical layout should not be confused**. ONNX can express view-like semantic operations and external tensor byte ranges, but a cartridge offset, an RSP-DMEM tile format or a double-buffer slot is a deployment property, not an ONNX tensor meaning. ONNX external data specifically provides file location, offset, length and checksum information, which is useful for large weights but is not a hardware memory-space model. MLIR `memref`, by contrast, explicitly distinguishes underlying memory from strided views and permits address-space-like memory-space attributes. **Contraction, mapping and accelerator-analysis formats**

| Format | Representation | Interchange quality | Tensor64 use |
|---|---|---|---|
| **Timeloop v4 Problem** | Dimensions define operation space; data spaces are projections from that space, following Einstein-summation concepts. | **Good generated interchange with Timeloop, not a universal ML IR.** | Generate from ONNX/`linalg` for GEMM/GEMV/attention contractions. |
| **Timeloop Mapping** | Temporal/spatial/bypass mapping directives, factors/permutations and hierarchy targets. | Tool-oriented schedule/mapping input. | Store as a generated candidate/selected mapping artifact. |
| **Timeloop Architecture** | Hierarchical/parallel components, storage and compute components, including storage bandwidth and latency attributes. | Reusable within accelerator analysis; not a generic heterogeneous-machine topology. | Generate an RSP-centric architecture from Tensor64's calibrated hardware description. |
| **Sparseloop** | Timeloop-family analytical modeling of sparse accelerator behavior. | Backend analytical representation. | Useful only if Tensor64 explores structured/unstructured sparsity. |
| **ZigZag** | Uses ONNX workloads and its own hardware/mapping descriptions; its internal layer model carries equations, dimension relations, precision and spatial/temporal mappings. | Serious tool input, but not a broadly adopted interchange standard. | Worth using as a second mapping/DSE backend, not as Tensor64's canonical schema. |
| **MAESTRO** | Analytical accelerator/dataflow modeling with dataflow mappings. Its public project remains a reference implementation for accelerator dataflow analysis. | Architecture/dataflow-specific input language. | Mechanically generatable from contractions, but Timeloop is a more natural first backend. |
| **SCALE-Sim** | Systolic-array configuration plus layer/topology descriptions; produces timing/bandwidth traces and statistics. Current project material continues through its v3-era work. | Tool-specific and strongly systolic-array-shaped. | Poor match to an RSP vector coprocessor. |
| **STONNE** | Cycle-level simulator for configurable DNN accelerators, including tile/dataflow configurations. | Internal simulator configuration rather than interchange. | Useful comparative simulator research, not a reusable Tensor64 format. |
| **ONNXim** | ONNX workload input plus NPU hardware JSON and explicit mapping files describing loop factors; current implementation models a multicore NPU with systolic/vector units and memory-system simulation. | Well-engineered simulator input, but architecture-specific. | Very useful precedent for “ONNX semantic graph + separate mapping/hardware configuration”; do not copy its NPU-specific schema. |
| **MLIR `linalg` + affine maps** | Explicit iteration domains, access maps and reductions. | Compiler IR rather than standalone exchange standard, but semantically very reusable. | Best optional normalized contraction layer. |
| **TVM TIR** | Explicit tensor-program loops, buffers and schedules. | TVM-specific compiler IR. | Strong implementation path when TVM is doing code generation. |
| **isl/polyhedral sets/maps/schedule trees** | General affine domains, relations and schedules. | Library-level mathematical representation rather than ML interchange. | Could represent access relations perfectly, but adopting it as an artifact format buys little over MLIR affine/linalg. |

The common pattern is that **all serious contraction/mapping tools are mechanically targetable from a richer semantic graph**. A `MatMul`, `Gemm`, attention score product or linear projection can be lowered into dimensions plus affine tensor projections; the mapping tool does not need to own the original model. Timeloop's own v4 representation makes this especially explicit. **Execution-plan and resource-DAG candidates**

Chakra stands apart. The current schema's `NodeType` vocabulary includes compute, memory load/store, communications, storage and generic data operations, while `Node` separately carries `ctrl_deps` and `data_deps`, timing and arbitrary attributes. Chakra's tooling includes conversion, graph visualization and timeline generation, and its feeder is integrated with ASTRA-sim; the current user guide describes ASTRA-sim as the simulator supported by the Chakra feeder. This makes it substantially more promising as an exchange DAG than simulator-specific task graphs.

MLIR is the technically strongest alternative. `async.execute` makes dependencies explicit with tokens/values and permits the enclosed body to execute concurrently with successor operations; the specification explicitly says implicit shared-state dependencies are illegal and must be made explicit. Combined with `memref.dma_start`/`dma_wait`, memory spaces and normal SSA, MLIR could represent a CPU/RSP/DMA program remarkably faithfully. The catch is operational rather than expressive: it would turn the execution-plan artifact into compiler IR and force every analyzer/viewer to understand an MLIR program, while Chakra gives Tensor64 a far smaller protobuf DAG.

The MLIR Transform dialect should **not** be mistaken for the execution plan. It represents instructions for finding and transforming payload IR; it is a compiler schedule/optimization language. Likewise, IREE Stream/HAL is highly relevant design precedent—especially its explicit compiler/runtime and host/device separation—but adopting those dialects as public Tensor64 artifacts would couple Tensor64 to IREE's lowering architecture. VTA's task-level command/dependency machinery is architecturally informative because VTA is built around explicit movement/compute stages, but it is an ISA/runtime contract for a particular accelerator rather than a neutral serialization standard. gem5/Aladdin/SMAUG similarly offer rich simulation machinery but their internal task/program representations are coupled to those simulators. ONNXim and STONNE have the same problem from the NPU side. FireSim is even lower-level: it is an FPGA-accelerated cycle-accurate/full-system RTL simulation environment, and TracerV records RISC-V instruction traces rather than generic ML execution DAGs. OpenMP tasks, OpenCL/SYCL command queues/graphs, CUDA/HIP graphs, StarPU, PaRSEC and Legion demonstrate useful heterogeneous-DAG semantics, but they are APIs, programming models or runtime-specific representations rather than stable neutral files/protobuf schemas. They do not displace Chakra for Tensor64's interchange purpose.

**Trace and measurement formats**

Perfetto is unusually strong for Tensor64 because its abstractions line up with hardware observability rather than framework semantics. Track events support time-bounded slices, numeric counter tracks and flows connecting events on different tracks; tracks naturally model independent execution resources and may be hierarchically grouped. The SDK accepts explicit nanosecond timestamps, has custom clock support and permits arbitrary debug annotations or extension protobuf fields. That combination maps almost embarrassingly well to `CPU`, `RSP`, `SP DMA`, `PI DMA` and RDRAM-occupancy tracks.

Chrome Trace Event JSON is useful as a compatibility/export format, particularly because a huge ecosystem already understands the event model and Chakra's timeline tooling can emit Chrome/Perfetto-compatible visualization data. For Tensor64's canonical trace, however, Perfetto's protobuf and explicit nanosecond/custom-clock facilities are preferable. OpenTelemetry traces are structured around traces and spans describing causal work, making them useful for **run-level provenance** or host orchestration, but substantially less natural for hundreds or thousands of DMA/vector hardware events and shared-memory occupancy. Its conceptual model remains span-oriented observability rather than microarchitectural execution. PyTorch profiler/Kineto and XLA/XProf are useful integration sources rather than canonical formats. XProf's current trace viewer explicitly separates host CPU and device tracks, reports durations, bytes/FLOPs where available, supports flow events and can represent asynchronous host offload. It is nevertheless GPU/TPU/XLA oriented, and its own documentation distinguishes directly collected events from various derived tracks. Tensor64 should import such traces into its comparison pipeline when useful, not standardize on XProf's internal profiling representation.

Other credible trace ecosystems—Common Trace Format/LTTng, OTF2 from HPC, Linux `perf`/ftrace, gem5 traces/statistics and simulator-specific traces—can all transport useful events or measurements. None offers a better combination than Perfetto of compact extensible storage, nanosecond timelines, flows, counters, interactive visualization and query tooling for this particular target. FireSim's TracerV, for example, is excellent at what it is designed for—capturing RISC-V instruction traces—but is too ISA-specific to represent PI/SP DMA and RSP work portably. Timeloop/Accelergy, MAESTRO, SCALE-Sim, STONNE and ONNXim outputs should therefore be treated as **simulator/analytical source data**, not as trace standards. Their metrics can be converted into Tensor64's predicted-event records. The same rule applies to ASTRA-sim and Accel-Sim: preserve their native output for reproducibility, normalize only the events/metrics required for cross-comparison.

**Hardware-description candidates**

Timeloop architecture YAML is strong within its intended domain. Its current architecture model can represent hierarchical/parallel structures, storage and compute components and properties such as storage widths/depths, bandwidth and network latency. This is sufficient to model an analytical RSP kernel hierarchy such as `RDRAM → DMEM → RSP compute`, but not a complete machine in which a CPU, PI DMA and SP DMA independently contend for the same RDRAM service resource while cartridge traffic follows another path.

Accelergy complements Timeloop by describing energy-relevant components/actions and allowing custom component attributes/models. Timeloop's own architecture machinery explicitly exposes custom attributes to its Accelergy integration. That is useful if Tensor64 eventually calibrates energy, but it does not solve queueing/contention/service-curve semantics.

ZigZag has its own accelerator/memory-hierarchy representation and mapping objects, and ONNXim has a concrete NPU JSON schema; both are credible examples of simulator architecture configuration, but each is deliberately shaped around its cost model. SCALE-Sim's configuration is even more specifically shaped around systolic arrays. **InfraGraph is the most interesting emerging exception.** Its public project explicitly frames itself as a vendor-neutral infrastructure-description graph and presents Chakra workload graphs plus InfraGraph infrastructure descriptions as complementary pieces of a workload/infrastructure ecosystem. Its repository exposes graph nodes, edges and properties, supports annotation/extensions and generates schemas/APIs from its model. But as of October 2026 it remains substantially younger than ONNX, MLIR, Perfetto or Timeloop, and its public material is oriented toward AI/data-center infrastructure rather than fine-grained SoC components and empirically fitted arbitration laws. I would implement an InfraGraph exporter, but **not make Tensor64's calibration database depend on it yet**.

That leaves a real gap in the ecosystem: there is no mature, broadly standardized open schema whose natural primitives are simultaneously “R4300 CPU,” “tiny cache,” “RSP,” “4 KiB DMEM,” “SP DMA engine,” “PI DMA engine,” “cartridge,” “RDRAM contention group,” “piecewise calibrated service curve” and “confidence interval.” A tiny Tensor64 resource/calibration schema is justified here; importantly, it need not become yet another graph IR.

## Capability comparison matrix

The notation below is deliberately strict:

**●** means the concept is first-class or very natural; **◐** means useful but incomplete; **○** means representable mainly through generic attributes/extensions; **—** means the format is fundamentally the wrong abstraction.

The two tables together cover the requested capability columns.

| Format | Semantic graph | Tensor contraction | Mappings | Schedules | Explicit DMA | Memory spaces | Hardware resources | Dependencies | Concurrency | Timing | High-res timing | Physical addresses / offsets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ONNX** | ● | ◐ | — | — | — | ○ | — | ● | — | — | — | ◐ |
| **StableHLO** | ● | ● | — | — | — | ◐ | — | ● | ◐ | — | — | — |
| **MLIR linalg/affine/scf** | ◐ | ● | ● | ● | — | ◐ | ○ | ● | ◐ | — | — | ◐ |
| **MLIR memref + async** | — | ◐ | ◐ | ● | **●** | **●** | ○ | **●** | **●** | ○ | ○ | ◐ |
| **MLIR Transform** | — | ◐ | ● | **●** | ○ | ◐ | ○ | ● | — | — | — | — |
| **TVM Relax** | ● | ◐ | ◐ | ◐ | ○ | ◐ | ○ | ● | ◐ | — | — | — |
| **TVM TensorIR** | ◐ | ● | **●** | **●** | ○ | ● | ◐ | ● | ◐ | ○ | ○ | ◐ |
| **Timeloop v4** | — | **●** | **●** | **●** | ◐ | ● | **●** | ◐ | ● spatially | ● cycles | ● cycles | — |
| **ZigZag** | ◐ | ● | **●** | **●** | ◐ | ● | ● | ◐ | ◐ | ● cycles | ● cycles | — |
| **Chakra ET** | — | — | ◐ | ◐ | ◐ | ○ | ○ | **●** | **●** | **●** | **—** current µs fields | ◐ |
| **Perfetto** | — | — | — | — | ◐ | ○ | ● as tracks | ◐ flows | **●** | **●** | **● ns** | ○ |
| **InfraGraph** | — | — | — | — | ◐ | ● structurally | **●** | — | — | ○ | — | ○ |
| **ONNXim** | ● input | ● | ● | ● | ◐ | ● | ● | ◐ | ● | ● cycles | ● cycles | ◐ |
| **SCALE-Sim** | — | ◐ | ● systolic | ● systolic | ◐ | ◐ | ● systolic | ◐ | ◐ | ● | ● cycles | — |
| **STONNE** | — | ● | ● | ● | ◐ | ● | ● accelerator | ◐ | ● | ● cycles | ● cycles | — |
| **IREE Stream/HAL** | ◐ | ◐ | ● | ● | ◐ | ● | ● devices | ● | ● | ○ | ○ | ◐ |
| **FireSim/TracerV** | — | — | — | — | — | — | ● RTL system | — | ● observed | ● cycles | ● cycles | ● ISA trace |

The judgments for MLIR are grounded in concrete semantics rather than “MLIR is flexible” hand-waving: `linalg.generic` gives affine tensor projections/reduction loops, `memref` supplies explicit memory spaces and actual asynchronous DMA start/wait operations, while `async.execute` requires dependencies to be explicit. Timeloop's strengths similarly come directly from its einsum-like problem model, loop mappings and architecture hierarchy. Chakra's high-resolution-timing score is intentionally harsh because its actual protobuf fields remain `start_time_micros` and `duration_micros`; the unresolved project issue asking for nanoseconds confirms that this is not merely cosmetic. Perfetto explicitly accepts nanosecond timestamps. | Format | Quantization | Persistent / recurrent state | Custom operations | Provenance | Predicted values | Measured values | Visualization ecosystem | Simulator integrations | Compiler integrations | Extensibility | Serialization stability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ONNX** | **●** | ◐ explicit I/O | **●** | ● metadata | ○ | ○ | ● | ● | **●** | **●** | **●** |
| **StableHLO** | ● | ● explicit SSA/loop state | **● `custom_call`** | ◐ | ○ | ○ | ◐ | ◐ | **●** | **●** | **●, explicit 5-year guarantee** |
| **PyTorch Export/FX** | ● | ● | **●** | ● source metadata | — | — | ● Python tooling | ◐ | **● PyTorch** | **●** | ◐ framework-coupled |
| **NNEF** | ◐ | ◐ | ● fragments/extensions | ◐ | — | — | ◐ | ◐ | ◐ | ● | **● Khronos spec** |
| **TOSA** | **●** | ● variables/control flow | ● custom op | ◐ | — | — | ◐ | — | **● MLIR** | ◐ | ● spec/dialect |
| **MLIR stack** | **●** | **●** | **● dialects** | ● locations/attrs | ○ | ○ | ◐ | ◐ | **●** | **●** | ● bytecode; dialect caveat |
| **TVM Relax/TIR** | ● | ◐ | **●** | ○ | ○ | ○ | ◐ | ◐ | **● TVM** | **●** | ◐ internal IR |
| **Timeloop** | ◐ precisions | — | ◐ | ○ | **●** | — | ◐ | **●** | ◐ | ● model plug-ins | ◐ YAML/tool-versioned |
| **Chakra ET** | ○ | ○ | **● attrs/names** | ○ | ○ | **● intended ET** | **● graph/timeline tools** | **● ASTRA-sim feeder** | ◐ | **● attrs** | ◐ evolving protobuf |
| **Perfetto** | ○ | ○ | **● event schema/extensions** | **●** | **● synthetic traces** | **●** | **●** | ● via conversion | ● profiler ecosystems | **●** | **●** |
| **InfraGraph** | — | — | — | ◐ | ○ | ○ | ◐ graph ecosystem | emerging | — | **● properties/annotations** | ◐ emerging |
| **ONNXim** | ● | ◐ | limited supported-op set | ◐ | **●** | — | ◐ | **●** | ONNX | ◐ | ◐ project schema |
| **XProf** | ○ | ○ | ● annotations | **●** | ◐ derived lines | **●** | **●** | XLA stack | **● OpenXLA** | ● annotations | ◐ profiler-internal |
| **OpenTelemetry** | — | ○ | ● span/event attrs | **●** | ○ | **●** | **●** | observability | ● host software | **●** | **● OTLP ecosystem** |

ONNX's quantization rating is materially stronger in 2026 than it would have been a few years ago. Official ONNX documentation defines packed INT4/UINT4 values, and current `QuantizeLinear` semantics include low-bit types and blocked quantization. That still does **not** turn ONNX into a physical-layout specification: a custom RSP tile interleave, cartridge alignment or scale-table placement belongs elsewhere.

For state, the best pattern for Tensor64 is actually the functional one. ONNX explicitly characterizes ordinary inference models as stateless apart from special cases such as random-number state, so KV caches, recurrent SSM state and similar persistent model state should be visible as graph inputs/outputs rather than hidden mutable machine storage. StableHLO's `while` similarly carries loop state explicitly through operands and results. Physical persistence—“this state remains in RDRAM between decode steps”—is a mapping/execution concern.

## Deep dive on ONNX, StableHLO, Chakra, Perfetto, and Timeloop

**ONNX versus StableHLO**

This is the closest decision in the entire investigation. StableHLO is absolutely not merely “another model format”; on several technical dimensions it is stronger than ONNX.

| Question | ONNX | StableHLO | Tensor64 consequence |
|---|---|---|---|
| **Long-term compatibility** | Mature versioned protobuf plus independently imported opsets. | Explicit five-year backward-compatibility commitment for portable artifacts. | **StableHLO wins formal guarantee.** |
| **Framework interoperability** | Designed specifically as cross-framework/model exchange. | Strong in JAX/OpenXLA/MLIR; PyTorch export is available through PyTorch/XLA tooling. | **ONNX wins neutral interchange.** |
| **Compiler interoperability** | Many compiler/runtime frontends; semantics remain relatively high-level. | Native MLIR/OpenXLA compiler representation. | **StableHLO wins compiler-native semantics.** |
| **Custom operations** | Namespaced custom domains/functions. | `stablehlo.custom_call` has call target, backend configuration, side-effect flag, called computations and output/operand alias information. | Both work; StableHLO is particularly powerful for backend calls but therefore easier to make non-portable. |
| **Quantization** | Current built-in INT4/UINT4 plus blocked low-bit quantization semantics. | Quantized tensor types include standard per-tensor/per-axis schemes; operation-level support is less directly aligned with arbitrary group-packed LLM weights. | **ONNX is the better 2026 fit for Tensor64's group-quantized weights.** |
| **Symbolic shapes** | Named symbolic dimensions, but essentially symbolic labels rather than a rich constraint algebra. | Dynamic tensor dimensions and compiler-oriented shape semantics. | StableHLO is richer inside compiler pipelines; ONNX is sufficient for Falcon decode shapes. |
| **Rich export-time constraints** | Limited relative to compiler capture systems. | Depends on frontend. | `torch.export` can retain richer named-dimension ranges/relations before conversion if Tensor64 needs them. |
| **Recurrent/stateful execution** | Make persistent inference state explicit inputs/outputs; Loop/Scan-style graph control is available. The IR's inference semantics deliberately avoid hidden state. | Functional SSA plus explicit region/loop-carried state. | Both are good if Tensor64 keeps logical state explicit. |
| **External weights** | First-class external tensor data: relative location plus offset, length and checksum. | Portable artifacts can package constants through surrounding tooling, but external weight storage is not the central StableHLO semantic contract. | **ONNX wins substantially.** |
| **Functions/subgraphs** | `FunctionProto` and graph-valued control-flow constructs. | MLIR functions/regions and region-bearing ops. | Both adequate. |
| **Physical layout** | Mostly semantic; external byte layout is not target memory layout. | Mostly semantic at StableHLO level; lower MLIR levels add buffers/layouts. | Neither should own cartridge/RDRAM/DMEM placement. |
| **Lightweight analysis** | Protobuf can be parsed directly in a small standalone tool. | Proper handling usually means participating in the MLIR/StableHLO ecosystem. | **ONNX strongly wins for a small experimental runtime project.** |
| **Timeloop extraction** | MatMul/Gemm/Conv/etc. are straightforward to pattern-match and lower into contractions. | `dot_general` and related forms are similarly regular. | Both work; ONNX requires less compiler infrastructure. |
| **TVM/compiler route** | Natural model-level frontend boundary for compiler tooling. | Very natural for OpenXLA/MLIR/IREE-type compilation. | Keep both routes open rather than forcing one compiler. |
| **Weird N64 hardware** | Target-neutral enough not to fight it. | Also target-neutral, but subsequent lowerings are compiler-oriented. | Neither should contain PI/SP scheduling. |

So: **Tensor64 should use ONNX as its canonical semantic artifact and support StableHLO as a generated secondary representation.** This is not a popularity vote. StableHLO has the better formal artifact-compatibility guarantee and the cleaner compiler semantics. Its five-year guarantee deserves real weight. ONNX nevertheless wins for Tensor64 because three unusually important requirements line up in its favor at once: external weight storage, modern low-bit quantization, and the ability to perform useful analysis with nothing more complicated than a protobuf library. Tensor64 can preserve a StableHLO artifact when entering an MLIR/OpenXLA/IREE pipeline without making every workload-analysis script depend on that compiler stack.

PyTorch's own current export machinery reinforces this “source capture versus canonical interchange” separation. `torch.export` produces a normalized AOT graph, tracks tensor dtype/shape metadata, supports named symbolic dimensions and ranges and lowers computation to ATen/custom operators. It is an excellent **front door** for Falcon, but binding Tensor64's persistent databases to PyTorch's internal operator universe would be unnecessary coupling.

**Chakra in depth**

Chakra should be adopted—but in a narrower role than its name “Execution Trace” initially suggests.

Current Chakra is an MLCommons research project centered on an open graph representation for AI/ML workload/software-hardware co-design, with protobuf tooling and simulator integration. Its 2026-era schema is materially richer than the older distributed-communication-only mental model some people still associate with Chakra.

The current node vocabulary includes:

```text
INVALID
METADATA
MEM_LOAD
MEM_STORE
COMP
COMM_SEND
COMM_RECV
COMM_COLL
STORAGE
DATA_OP
```

and each node can carry its own ID/name/type, separate control and data dependencies, timestamps/durations, I/O information and an arbitrary list of typed attributes. That is enough to encode a fine-grained single-device DAG even though the dominant ecosystem grew out of distributed AI workloads.

Its newer storage schema also adds storage nodes and storage hierarchy concepts, while Chakra tensor descriptors have IDs, storage IDs, offsets, element counts/byte widths and device strings. That gives Tensor64 something to build on, but not a finished N64 memory model: the typed storage hierarchy is oriented toward filesystem/page/block/device concepts, not `RDRAM`, `DMEM`, `IMEM`, cartridge and DMA-engine-local queues. N64 spaces should therefore be expressed through a very small Tensor64 attribute namespace.

The important capability assessment is:

| Chakra question | Finding for Tensor64 |
|---|---|
| **Fine-grained single-device execution?** | **Yes structurally.** Compute and memory nodes plus data/control dependencies are generic enough. |
| **Compute vs memory?** | First-class node types. |
| **Data vs control dependencies?** | Explicitly separate `data_deps` and `ctrl_deps`. |
| **Typed resource ownership?** | **No generic first-class `resource_id`/engine-binding concept sufficient for N64.** Use attributes. |
| **Memory spaces?** | Partial storage/device concepts; not a generic SoC address-space schema. |
| **DMA?** | `MEM_LOAD`/`MEM_STORE` provide a suitable generic event category, but PI/SP DMA identity, endpoints and channels need attributes. |
| **Concurrency?** | DAG independence naturally permits concurrent scheduling. |
| **Timing resolution?** | Standard fields are microseconds. This is **not good enough** as Tensor64's authoritative fine-grained time representation. |
| **Nested operations/regions?** | No MLIR-style first-class nested execution regions in the basic node schema. Flattening is the natural representation. |
| **Repeated execution?** | A fully materialized trace can repeat nodes, but compact loop/template semantics are not first-class. |
| **Custom attributes?** | Strong; `AttributeProto` is explicitly generic and typed. |
| **Serialization overhead?** | Protobuf is compact enough for host-side workload artifacts; fully unrolled long decode traces can still become large. |
| **Graph visualization?** | Chakra tooling provides graph conversion/visualization. |
| **Timeline visualization?** | Chakra tooling can generate Chrome/Perfetto-compatible timeline output. |
| **Simulator integration?** | Chakra feeder integration exists with ASTRA-sim; current guide describes ASTRA-sim as the supported feeder consumer. |
| **Maturity concerns?** | Open issues remain around time resolution and dependency fidelity; a 2026 issue documents cases in which linked GPU kernels can become graph leaves without the expected downstream dependencies. |

That last point matters. Chakra is mature enough to reuse and young enough that Tensor64 should not pretend its semantics cover every detail. Cute format, no magic wand.

**Should Tensor64 generate Chakra before running anything? Yes.** An ET graph can represent a *projected mapped execution*: fill the node DAG, resource-binding attributes, buffer identities and transfer byte counts, and leave the standard timestamps non-authoritative. Tensor64's scheduler/cost model then consumes the DAG.

**Should the same Chakra file be the prediction trace and physical trace? No.** Technically arbitrary attributes make this possible, but it would create unnecessary semantic ambiguity around whether `duration_micros` means “estimated,” “cycle simulation,” “emulator result” or “measured on a Nintendo 64.” The microsecond resolution problem makes that even less attractive. The better contract is:

```text
Chakra = what is intended to execute, and what depends on what
Perfetto = what a particular timing source says happened
```

That is the most useful distinction in the whole design.

**Chakra and InfraGraph**

InfraGraph is genuinely relevant rather than buzzword-adjacent. Its public project explicitly positions infrastructure graphs alongside Chakra workload representations, and its graph/property model is extensible enough to describe arbitrary structural resources. Tensor64 could map CPU, RSP, RDRAM, PI, SP and cartridge into InfraGraph nodes/edges and attach N64 properties.

I would nevertheless make this **an exporter first**, because the missing Tensor64 information is not mainly topology. It is behavior: “PI startup cost versus transfer size,” “SP DMA alignment penalty,” “CPU/RSP simultaneous RDRAM degradation,” “RSP kernel cycles as a function of K/N tile and quantization,” and corresponding calibration provenance/uncertainty. InfraGraph's current public emphasis is vendor-neutral infrastructure modeling, and its surrounding converter ecosystem is still described as work in progress. Pinning the performance model to InfraGraph now would replace a tiny local manifest with a young dependency without eliminating the custom calibrated fields.

**Perfetto versus Chakra**

Perfetto is not a competing workload DAG; it is a better **event-record and observability representation**.

A Perfetto trace can create separate tracks for RSP, CPU, PI DMA and SP DMA; slices describe execution intervals, counters record RDRAM traffic or buffer occupancy, and flows connect causally related intervals across tracks. Explicit timestamps are nanoseconds, and custom clocks can be represented through Perfetto's timestamp extension machinery. Custom debug annotations and protobuf extensions provide enough room for Tensor64 correlation/provenance fields without defining a parallel trace schema. But a Perfetto flow arrow means “these events are related,” not “this edge is part of the legality conditions of a scheduler.” That is why moving the execution-plan DAG entirely into Perfetto would be a mistake. Chakra owns legal dependencies; Perfetto owns temporal observations.

This gives Tensor64 a particularly clean prediction/measurement comparison:

```text
              same plan_node_id
                    │
        ┌───────────┴───────────┐
        ▼                       ▼

prediction trace             hardware trace
Perfetto                     Perfetto

track = pred/RSP             track = measured/RSP
node_id = 120                node_id = 120
dur = 18,220 ns              dur = 19,104 ns
source = analytical          source = physical_n64
model_rev = abc123           run_id = run_00427
σ = 600 ns                   raw_cycles = ...
```

They can remain separate provenance-preserving trace files and optionally be merged into one comparison view. Perfetto's track model is explicitly designed for independent parallel timelines and supports causal flows across them. **Timeloop's exact boundary**

Timeloop should own three things:

1. the mathematical contraction description generated for an analyzable op,
2. the RSP-relevant accelerator hierarchy used for that analysis,
3. the spatial/temporal mapping search and its predicted per-kernel data movement/cycles.

Its v4 problem representation is explicitly an operation space plus tensor projections, while its mapping language expresses spatial/temporal loop transformation and its architecture format defines compute/storage hierarchy. It should **not** own:

- ONNX-level recurrent state;
- PI/cart streaming policy;
- CPU work;
- whole-program synchronization;
- double-buffer ownership across unrelated engines;
- system-level RDRAM arbitration against CPU/PI traffic;
- physical measurements;
- measured-versus-predicted provenance.

Even when Timeloop predicts an RSP kernel correctly in isolation, its number is only an input to Tensor64's calibrated system scheduler. This distinction is essential on the N64 because the machine-level optimum can depend on overlap and contention rather than the locally fastest RSP mapping.

## Worked Falcon projection across the stack

Consider the requested projection:

```text
input                 [1 × 768]
quantized weight      [768 × 512]
output                [1 × 512]

weights:
    grouped INT4
    packed in cartridge storage

pipeline:
    cartridge
       │ PI DMA
       ▼
    RDRAM buffer A/B
       │ SP DMA
       ▼
    RSP DMEM tile
       │
       ▼
    RSP dequant + vector GEMV
       │
       ▼
    RDRAM partial/output
       │
       ▼
    CPU epilogue

while:
    next PI transfer can overlap RSP execution
    CPU may perform independent concurrent work
    all RDRAM clients can interfere
```

**In canonical ONNX**, only the model meaning belongs there. Conceptually:

```text
input:
    x : tensor<...>[1, 768]

initializers:
    Wq     : tensor<int4>[768, 512]    # external data
    scale  : tensor<...>[group scales]
    zero   : optional zero-points
    bias   : tensor<...>[512]

nodes:
    W  = DequantizeLinear(Wq, scale, zero, ...blocked/group parameters...)
    y  = MatMul(x, W)
    z  = Add(y, bias)

outputs:
    z : tensor<...>[1, 512]
```

Current ONNX's low-bit representation and blocked quantization machinery make this substantially less custom than it once would have been. `Wq` can use ONNX external data so a giant packed tensor need not live inline in the model protobuf; external-data metadata gives file location, offset, length and optionally checksum. What **must not** be inferred from that ONNX representation is that the external-data offset is a Nintendo 64 cartridge address. It is model-artifact storage information. The cartridge image placement, PI alignment and transfer slab shape belong to the physical layout/mapping layer.

For a full Falcon-H1 decode step, recurrent or cache-like state should be similarly explicit:

```text
inputs:
    token/input activation
    state_0
    state_1
    ...

outputs:
    logits/output activation
    next_state_0
    next_state_1
    ...
```

That keeps the semantic graph deterministic and analyzable; ONNX's inference semantics favor explicit state rather than hidden mutable state. **The contraction lowered to Timeloop** is far smaller:

```text
Dimensions:
    N = 512
    K = 768

Computation:
    Y[N] += X[K] * W[K,N]

Data spaces:
    X : (K)
    W : (K,N)
    Y : (N), read/write
```

That is almost exactly Timeloop v4's preferred problem formulation: dimensions define the operation space and data spaces are projections from it. Tensor64 can generate it mechanically from ONNX `MatMul`, or from an intermediate `linalg.generic` with maps equivalent to:

```text
X : (n, k) -> (k)
W : (n, k) -> (k, n)
Y : (n, k) -> (n)

iterator types:
    n = parallel
    k = reduction
```

This is precisely the sort of access structure MLIR linalg's indexing maps and iterator types are designed to describe. The Timeloop architecture generated for this analysis might contain an RSP compute component, DMEM-like storage and RDRAM-facing storage/network characteristics. Its mapper then searches `K`/`N` factors, temporal ordering and data retention/bypass choices. There are two important qualifications.

First, **INT4 dequantization is not merely a normal multiply operand-width change**. If the RSP interleaves unpacking, scale loads and integer/vector arithmetic, Tensor64 should either account for those extra actions in the RSP analytical cost model or model a dequant microkernel separately. It should not quietly reinterpret a vanilla MAC count as equivalent work.

Second, **DMEM feasibility must use the actual Tensor64 buffer layout**, not just the logical tensor tile:

```text
DMEM usage =
      packed weight tile
    + activation tile
    + quantization scales / zero points
    + partial sums
    + DMA double-buffer slot(s)
    + RSP kernel scratch
    + any ABI/runtime-reserved bytes
```

The selected Timeloop mapping therefore becomes a candidate, not a commandment.

**The same selected mapping lowered into Chakra** could become:

| Chakra node | Type | Resource binding | Meaning | Dependencies |
|---|---|---|---|---|
| `P0` | `MEM_LOAD` | `pi_dma` | Cartridge slab 0 → RDRAM buffer A | initial availability |
| `S0` | `MEM_LOAD` | `sp_dma` | RDRAM A → DMEM slot 0 | data from `P0` |
| `R0` | `COMP` | `rsp` | unpack/dequant/GEMV tile 0 | data from `S0` |
| `P1` | `MEM_LOAD` | `pi_dma` | slab 1 → RDRAM buffer B | buffer-B availability only |
| `S1` | `MEM_LOAD` | `sp_dma` | RDRAM B → DMEM slot 1 | `P1`, DMEM-slot availability |
| `R1` | `COMP` | `rsp` | tile 1 | `S1`, any accumulator dependency |
| `Cind` | `COMP` | `cpu` | unrelated CPU work | whatever semantic input it needs |
| `Cepi` | `COMP` | `cpu` | final projection epilogue | final RSP/partial-output dependency |

Because `P1` does **not** depend on completion of `R0` when the RDRAM and DMEM buffer assignments permit it, a scheduler can overlap the next PI slab with RSP execution. That concurrency comes from the absence of an unnecessary dependency, while explicit control edges enforce buffer-reuse safety.

A useful Chakra extension payload might look conceptually like:

```text
P0.attrs:
    tensor64.resource_id       = "pi_dma"
    tensor64.src_space         = "cart"
    tensor64.dst_space         = "rdram"
    tensor64.buffer_id         = "weight_A"
    tensor64.bytes             = 4096
    tensor64.contention_group  = "rdram"

S0.attrs:
    tensor64.resource_id       = "sp_dma"
    tensor64.src_space         = "rdram"
    tensor64.dst_space         = "rsp_dmem"
    tensor64.buffer_id         = "dmem_weight_0"
    tensor64.bytes             = ...
    tensor64.contention_group  = "rdram"

R0.attrs:
    tensor64.resource_id       = "rsp"
    tensor64.kernel            = "q4_gemv_tile"
    tensor64.mapping_id        = "tl_mapping_007"
    tensor64.contention_group  = "rdram"
```

These fields belong in arbitrary Chakra attributes rather than a fork of `et_def.proto`; Chakra already has a typed generic attribute mechanism. Notice what is **not** in the Chakra plan: a claim that `R0` starts at time 27.1 µs. The graph says what can execute and what owns which resource. The Tensor64 scheduler produces the timing.

The hardware resource model then binds `rdram` to a calibrated shared service model:

```text
CPU cache miss ─┐
                │
SP DMA ─────────┼──► shared RDRAM service / arbitration model
                │
PI DMA ─────────┘

RSP loads/stores may also contribute through the relevant RDRAM path.
```

This is where a generic accelerator architecture YAML finally runs out of road. Timeloop can describe storage bandwidth and hierarchy properties, but it is not designed to model arbitrary independent host and I/O actors competing over a whole-console memory bus. **Predicted execution then becomes a Perfetto trace.** Suggested tracks:

```text
Prediction
  ├── CPU
  ├── RSP
  ├── SP DMA
  ├── PI DMA
  ├── RDRAM utilization
  └── DMEM occupancy

Physical
  ├── CPU
  ├── RSP
  ├── SP DMA
  ├── PI DMA
  ├── RDRAM-derived counters
  └── telemetry/markers
```

Perfetto slices naturally encode `P0`, `S0`, `R0`, etc.; flows can visually connect their causal chain, while counters can display bytes in flight or DMEM occupancy. Every slice carries the same `plan_node_id` used in Chakra, so prediction and hardware observation can be joined mechanically.

For a prediction:

```text
event:
    plan_node_id = R0
    provenance_kind = ANALYTICAL_PREDICTION
    resource = rsp
    start = 81_420 ns
    duration = 19_200 ns
    lower_bound = 18_500 ns
    upper_bound = 20_100 ns
    calibration_revision = "rsp-q4-2026-10-a"
```

For the console measurement:

```text
event:
    plan_node_id = R0
    provenance_kind = PHYSICAL_MEASUREMENT
    resource = rsp
    raw_start_cycle = ...
    raw_end_cycle = ...
    start = 82_017 ns       # converted on host
    duration = 19_744 ns
    run_id = "n64-run-00427"
```

Perfetto's native event timestamp should hold the normalized nanosecond value; raw console cycles remain an annotation so a later clock-calibration change does not destroy the original observation. Perfetto explicitly supports custom timestamps/clocks and arbitrary event annotations. That setup also makes a whole class of calibration errors visible. A correct `R0` duration combined with an incorrect start time points toward dependency/resource-contention modeling; a systematically wrong `R0` duration points toward the RSP kernel model; incorrect `P0` scaling with byte size points toward PI service calibration. This separation is much more valuable than one monolithic “simulated decode = 3.7 ms” number.

## Minimal Tensor64-specific surface

The reuse strategy can be aggressive enough that **Tensor64 does not need a native graph IR at all**.

It does, however, need a small amount of information that no existing standard captures faithfully. The trick is to make that information an **overlay**, not a new universe.

**The resource/calibration manifest**

A minimal versioned YAML or JSON document, validated with JSON Schema, is sufficient. It should be a resource table plus performance-model definitions, not another computation graph:

```yaml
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

  - id: cartridge
    kind: storage

contention_models:
  - id: rdram_service
    model: tensor64:rdram_calibrated_v1
    calibration_ref: calib/rdram-2026-10-01.json
```

The exact numeric resource values above should, of course, come from Tensor64's target configuration and hardware calibration; the schema's job is only to name resources and attach behavior.

The irreducible fields are surprisingly few:

| Field group | Minimum information | Why existing formats do not completely cover it |
|---|---|---|
| **Resource identity** | stable `resource_id`, kind | Chakra has generic attrs but not a sufficient N64 resource ontology. |
| **Memory topology** | source/destination memory-space IDs for DMA engines | MLIR can express this internally, but Chakra/Timeloop do not provide one portable end-to-end machine model. |
| **Capacity/alignment constraints** | bytes, alignment/burst restrictions where relevant | Required for DMEM and DMA legality. |
| **Shared-service identity** | `contention_group` or equivalent | Central to CPU/RSP/PI/SP RDRAM interference. |
| **Cost-model reference** | model identifier/version | Keeps resource topology separate from calibration implementation. |
| **Calibration provenance** | hardware/run set, date/revision, model fit/version | Essential to keep empirical truth auditable. |
| **Uncertainty model** | error/interval parameters where available | None of the candidate hardware formats gives Tensor64's calibrated prediction uncertainty standard semantics. |

Anything more elaborate should earn its way into the schema through an actual calibrated experiment.

**Chakra extensions**

Do not fork Chakra's protobuf. Use its generic attribute list. The minimal namespace is:

```text
tensor64.resource_id
tensor64.src_space
tensor64.dst_space
tensor64.buffer_id
tensor64.bytes
tensor64.contention_group
tensor64.semantic_op_id
tensor64.mapping_id
```

Several of these can be omitted whenever standard Chakra fields already carry equivalent data. For example, use Chakra's tensor/storage IDs and offsets instead of duplicating them when a transfer is tied directly to a represented tensor. I would add one global attribute:

```text
tensor64.artifact_kind = EXECUTION_PLAN
```

and deliberately forbid `PREDICTED`, `SIMULATED` or `MEASURED` from masquerading as that plan artifact.

**Physical tensor-layout overlay**

ONNX can preserve the logical INT4 tensor and ONNX-defined packing; it should not be extended just because Tensor64 chooses an RSP-friendly physical tile order. Define layout records only when the deployed layout deviates from the logical/external representation:

```yaml
layouts:
  - id: falcon_proj_q4_rsp_v1
    semantic_tensor: model.Wq
    storage: cartridge
    encoding: onnx_int4       # or tensor64 custom only when truly necessary
    group_size: 64
    scales: model.W_scale
    tile:
      k: 128
      n: 8
    alignment_bytes: 16
    physical_offset: ...
```

An even better outcome is for `encoding` to remain standard ONNX INT4 and only tile/alignment placement be Tensor64-specific.

**Perfetto annotations**

Perfetto already owns timestamps, durations, track IDs, counters and causal flows. Tensor64 only needs to add semantics Perfetto cannot infer:

```text
tensor64.plan_node_id
tensor64.semantic_op_id
tensor64.provenance_kind
tensor64.run_id
tensor64.model_revision
tensor64.calibration_revision
tensor64.raw_clock_domain
tensor64.raw_start_cycle
tensor64.raw_end_cycle
tensor64.uncertainty_ns        # prediction only
tensor64.bytes                 # where useful
```

`provenance_kind` should be a closed enum, not arbitrary prose:

```text
ANALYTICAL_PREDICTION
SIMULATOR_PREDICTION
EMULATOR_OBSERVATION
PHYSICAL_MEASUREMENT
```

That one field prevents a surprisingly nasty class of mistakes.

The top-level artifacts should also stay distinct on disk:

```text
plan.chakra.pb
prediction.perfetto-trace
simulator.perfetto-trace
physical.perfetto-trace
```

They may be merged for visualization, but a measured duration should never overwrite a predicted value in a common record.

**Runtime telemetry**

There is one more practical irreducible piece: requiring a physical Nintendo 64 to construct protobuf messages or JSON during inference would be deeply upside-down. The target should emit the smallest possible fixed binary telemetry ABI and let a host tool convert it to Perfetto.

For example:

```c
struct T64TelemetryRecord {
    uint32_t plan_node_id;
    uint32_t cycle_count;
    uint16_t event;       /* BEGIN, END, COUNTER, ... */
    uint16_t resource_id;
    uint32_t value;       /* bytes / counter / optional argument */
};
```

The exact widths depend on the available clock/counter scheme. This wire ABI is not a competing “trace format”; it is analogous to an instrumentation transport. The **persisted analysis trace remains Perfetto**.

The console-side instrumentation should preserve raw counters before any host conversion. Perfetto's support for explicit nanosecond timestamps and custom clock-domain conversion makes it a suitable normalized endpoint. **Where MLIR fits if Tensor64 becomes more compiler-heavy**

There is a particularly elegant future lowering that requires almost no conceptual invention:

```text
ONNX / StableHLO
       ↓
linalg
       ↓
affine / scf
       ↓
memref memory spaces:
    0 = RDRAM
    1 = RSP DMEM
    2 = cartridge-like external space
       ↓
memref.dma_start / dma_wait
       +
async.execute / await
       ↓
vector
       ↓
Tensor64 RSP-specific codegen
```

The generic ingredients already exist: linalg gives iteration/access semantics; memref gives spaces, striding and non-blocking DMA; async gives explicit concurrent dependencies; vector gives virtual-vector operations awaiting hardware lowering. A tiny **Tensor64 MLIR dialect** could eventually be justified for genuinely N64-specific operations such as RSP vector intrinsics or PI commands. That is a compiler extension, though—not a new Tensor64 model/execution serialization standard.

## Prototype and decision record

The smallest proof of concept should deliberately test the entire representation boundary without attempting whole-model compilation.

**Start with one real projection.** Capture a Falcon-H1-Tiny projection from its PyTorch implementation using `torch.export` or an equivalent PyTorch path. `torch.export` is useful here because the current representation records tensor shapes/dtypes, symbolic dimensions/range constraints when needed, lifted parameters and source metadata. Export the semantic artifact as ONNX with one 768×512 projection and its bias/scales. Put the INT4 weights in ONNX external data rather than bloating the protobuf. **Validate the semantic representation independently of N64 code generation.** A host-side Tensor64 inspector should be able to answer, from ONNX alone: operator type, tensor dimensions, quantization group/block semantics, parameter byte size, state inputs/outputs and semantic dependency graph. No Timeloop or MLIR dependency should be needed for that basic inspection.

**Extract one contraction into Timeloop v4.** Convert the projection to `K=768, N=512`, `Y[N] += X[K] * W[K,N]`; generate an RSP-oriented Timeloop architecture and mapping-search constraints. Timeloop's workload, mapping and architecture formats already cleanly separate those three concerns. **Search only mappings that are physically DMEM-feasible.** Include packed weights, scales, input tile, accumulator, DMA buffers and scratch in the 4 KiB budget. Retain several good mappings, not only the single local Timeloop winner, because whole-system overlap can reverse their ordering.

**Materialize one mapping as Chakra.** Emit PI-transfer, SP-transfer, RSP-compute and CPU nodes plus data/control edges and the `tensor64.*` resource attributes. Do not populate Chakra timing as authoritative performance data. Chakra's actual schema already supplies the node IDs/types, dependency lists and flexible attributes required for this. **Calibrate the N64 resource manifest with microbenchmarks before trying full-model accuracy.** At minimum collect separate curves for PI DMA size/alignment, SP DMA size/alignment, representative RSP INT4 GEMV/dequant kernels, CPU epilogues, and pairwise/multi-client RDRAM interference. Keep calibration data and fit revision separate from the plan. The fundamental reason for doing this outside Timeloop is that its architecture abstraction is an accelerator storage/compute hierarchy, not an arbitrary whole-console contention simulator. **Run a small discrete-event scheduler over the Chakra DAG.** The scheduler should enforce dependency readiness, exclusive engines/queues, buffer lifetimes and shared-resource service constraints. It produces exact predicted start/end times in Tensor64's internal integer time unit and immediately exports them to Perfetto nanoseconds plus raw/model-cycle annotations.

**Emit the prediction as Perfetto.** Use separate CPU, RSP, PI and SP tracks, causal flows corresponding to key Chakra dependencies, and counters for at least outstanding RDRAM traffic and DMEM buffer occupancy. Perfetto directly supports these three primitives—slices, flows and counters—and nanosecond timestamps. **Instrument exactly the same plan nodes on physical hardware.** The runtime emits the compact telemetry records keyed by `plan_node_id`. The host converter resolves wraparound/clock-domain issues, preserves raw cycles and writes `physical.perfetto-trace`.

**Compare by stable IDs rather than names or timestamp heuristics.** For every mapped node calculate:

```text
duration_error_ns   = observed_duration - predicted_duration
relative_error      = duration_error / observed_duration
start_error_ns      = observed_start - predicted_start
end_error_ns        = observed_end - predicted_end
```

At the schedule level additionally compare overlap windows, engine idle time, critical-path length and RDRAM-contention intervals. A model can have excellent isolated kernel errors while still badly predicting the total projection because it placed events at the wrong times.

**Only after that works, expand to a decode step.** The second prototype should add explicit recurrent/cache state, attention/SSM operations, more CPU/RSP partition alternatives and repeated execution. This is where ONNX state I/O and Chakra's flattened plan semantics will receive a much more meaningful stress test. ONNX's functional inference-state model and Chakra's explicit dependency model are well suited to making those state transitions visible rather than implicit. The resulting decision record is unusually crisp:

| Decision | Recommendation | Rationale |
|---|---|---|
| **Should Tensor64 use ONNX, StableHLO, something else, or more than one?** | **ONNX is the canonical semantic workload representation. Generate StableHLO when entering an MLIR/OpenXLA/IREE path.** | ONNX wins Tensor64's combination of lightweight analysis, cross-framework interchange, external weights and current low-bit quantization. StableHLO wins formal compiler-artifact compatibility and compiler semantics, so it is too useful to ignore but need not be canonical. |
| **Should PyTorch Export/FX be retained?** | **Yes, as source capture/import provenance, not canonical storage.** | Current `torch.export` preserves useful symbolic constraints and source/tensor metadata but is PyTorch-specific. |
| **Should Tensor64 adopt Chakra?** | **Yes.** | It is the best existing open typed workload/execution DAG for CPU/RSP/DMA-style mapped events, with separate data/control dependencies and arbitrary attrs. |
| **Should Chakra be the execution plan, trace, both or neither?** | **Execution plan only as Tensor64's authoritative use.** | Its graph semantics are useful; its microsecond timing fields and lack of an explicit predicted/simulated/measured provenance taxonomy make it a poor physical timing truth format. |
| **Could Tensor64 also export simulated Chakra ETs?** | Yes for interoperability, but they should be derivative artifacts clearly labeled as simulation. | Avoid conflating them with the canonical plan or physical trace. |
| **Should Perfetto be used alongside Chakra?** | **Definitely yes.** | Nanosecond timestamps, multiple tracks, slices, flows, counters, extensible annotations and a mature UI/analysis stack are almost exactly Tensor64's trace requirements. |
| **Predicted and measured traces: same format?** | **Yes, Perfetto; separate provenance and preferably separate source files, optionally merged for visualization.** | This gives identical event vocabulary while retaining semantic distinction. |
| **Should Chrome Trace JSON be canonical?** | No; support it as an export/import convenience. | Chakra tooling already interoperates with Chrome/Perfetto timelines, while native Perfetto gives stronger timestamp/analysis facilities. |
| **Should OpenTelemetry be the hardware trace?** | No. | Its span-oriented distributed-observability abstraction is useful for orchestration provenance but not as natural for fine-grained RSP/DMA timelines. |
| **Should Timeloop workload YAML be a Tensor64 interchange IR?** | **No. Generate it as backend input and preserve it as a reproducibility artifact.** | Its einsum/data-space model is superb for tensor contractions but intentionally narrower than complete ML or heterogeneous execution. |
| **Should Timeloop Mapping YAML be retained?** | **Yes, as the mapping artifact for Timeloop-analyzed kernels.** | It exactly records the spatial/temporal mapping whose result led to a chosen plan. |
| **Should Timeloop own the N64 architecture?** | No. Generate an RSP-relevant Timeloop architecture from the broader Tensor64 resource model. | Timeloop's hierarchy is excellent for accelerator storage/compute; it does not naturally own heterogeneous console-wide arbitration. |
| **Should Tensor64 use TVM?** | Potentially, as an independent compiler backend: ONNX → Relax → TensorIR → N64/RSP lowering. | Current TVM explicitly centers Relax and TensorIR as its graph/tensor-level representations. |
| **Should Tensor64 make TVM Relax or TIR canonical?** | No. | They are compiler IRs tied to TVM's transformation/runtime ecosystem. |
| **Should Tensor64 use MLIR?** | **Very likely for an eventual serious compiler, but not required for the first calibrated-model prototype.** | `linalg` contractions, `memref` memory spaces/DMA, `async` dependencies and `vector` lowering are an unusually good match for RSP compilation. |
| **Should MLIR Async replace Chakra?** | No for persisted cross-tool plans; possibly yes for compiler-internal lowered programs. | Async is more expressive but substantially heavier and compiler-oriented. |
| **Should Transform dialect be the execution schedule?** | Only the **compiler transformation schedule**, never the machine execution DAG. | Its documented purpose is fine-grained control of transformations of payload IR. |
| **Should Tensor64 adopt InfraGraph?** | **Track it closely and build an exporter; do not make it mandatory in the first implementation.** | It is public, extensible and explicitly complementary to Chakra, but still an emerging infrastructure model rather than a mature fine-grained calibrated SoC standard. |
| **Should ZigZag/MAESTRO/SCALE-Sim/STONNE/ONNXim become interchange standards?** | No. | Each is valuable as an analytical/simulation backend or reference design; their mapping/hardware formats are tool- or accelerator-specific. |
| **Does FireSim/TracerV supply a useful common trace?** | No. | It provides excellent cycle-level RTL/RISC-V instrumentation but is ISA/platform-specific rather than a generic ML-resource trace. |
| **Is a Tensor64-native semantic graph necessary?** | **No.** | ONNX covers the semantic job. |
| **Is a Tensor64-native execution graph necessary?** | **No.** | Chakra plus a small attribute namespace covers it. |
| **Is a Tensor64-native trace format necessary?** | **No.** | Perfetto covers it; only a tiny target-side telemetry ABI is needed for transport. |
| **Is any Tensor64-native schema necessary?** | **Yes, but only a small resource/calibration/layout overlay.** | Existing architecture formats do not jointly encode N64 resource topology, shared RDRAM contention laws and empirically calibrated uncertainty. |
| **What is the irreducible minimum?** | Stable resource IDs; memory/DMA endpoints; capacities/alignment constraints; contention groups; physical-layout records when nonstandard; calibration model/version/provenance/uncertainty; and correlation IDs binding ONNX → Timeloop → Chakra → Perfetto. | Everything else should stay in existing standards. |

The practical architecture therefore ends up pleasantly boring—in the good, “professional” sense. ONNX says **what the model means**. Timeloop says **how a contraction might be tiled on an accelerator-like RSP hierarchy**. Chakra says **which mapped pieces may execute and what depends on what**. A very small Tensor64 resource/calibration layer says **how this bizarre little 1990s machine actually behaves**. Perfetto says **when prediction, simulation or physical hardware says those pieces occurred**. MLIR or TVM can sit beside that pipeline when Tensor64 grows from performance co-design into a real compiler.

That division minimizes bespoke infrastructure while preserving the one thing Tensor64 cannot outsource to any generic ML standard: **calibrated physical-N64 truth.**