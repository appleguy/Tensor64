# Open-Source Infrastructure for N64 ML Performance Modeling, Rooflining, and Hardware–Software Co-Design

> **Report 1 of 2 — Deep Research, 2026-10-04**
>
> This is the first of two independent research reports on open-source infrastructure for Tensor64 model/hardware co-design. The companion report should be committed separately as **Report 2** and compared against this one rather than silently merged into it.

## Executive summary

There is no existing open-source tool that can model Tensor64 on a Nintendo 64 end-to-end with trustworthy accuracy out of the box. The strongest path is a **calibrated multi-fidelity stack**:

1. represent candidate model graphs and quantization/layout choices in ONNX or a compiler IR;
2. use an ML-oriented analytical framework for tensor reuse, mapping, memory traffic, and design-space exploration;
3. lower hot regions to R4300 CPU kernels and RSP kernels;
4. validate functionality in an accuracy-oriented emulator;
5. gather detailed timing/memory behavior in an instrumentable simulator/emulator;
6. treat physical-console measurements as the timing authority;
7. continuously fit the analytical model against measured runs.

The best starting point is:

- **ZigZag** for graph-level analytical modeling and design-space exploration;
- a thin **Tensor64-specific multi-roofline model** for CPU, RSP, RDRAM, PI/ROM streaming, DMA/setup, and synchronization;
- **direct C / TensorFlow Lite Micro-style kernels** initially rather than building a full compiler first;
- **ares** for functional validation;
- **CEN64** as a candidate timing/instrumentation substrate, but calibrated against physical hardware;
- the existing Tensor64 physical benchmark harness as ground truth;
- later, **TVM Relax/TIR + BYOC** and **Timeloop/Accelergy** for deeper compiler-driven partitioning and mapping exploration.

The key principle is that **accelerator analytical models are not N64 simulators**. They are useful for reasoning about tensor reuse, tiling, traffic, and candidate mappings, while real hardware must calibrate CPU pipeline effects, cache behavior, RSP scheduling, DMA overhead, RDRAM contention, PI streaming behavior, and synchronization.

## Recommended stack

| Layer | MVP recommendation | Advanced recommendation | Notes |
|---|---|---|---|
| Model representation | ONNX + Tensor64 sidecar YAML/JSON | TVM Relax/TIR; optionally MLIR later | Keep model semantics separate from measured results and hardware-specific hints. |
| Analytical model | **ZigZag + custom Tensor64 roofline/cost model** | **Timeloop + Accelergy** | ZigZag is the easiest graph-oriented entry point; Timeloop is stronger once mapping search becomes central. |
| Runtime / lowering | Direct generated C + project-owned kernels; optionally TFLite Micro structure | **TVM BYOC/AOT** with explicit CPU and RSP backends | Avoid a large runtime on the N64. |
| CPU backend | R4300 C / hand-tuned assembly kernels | TVM-generated C + tuned library | Treat datatype and layout as model variables. |
| RSP backend | Template-selected RSP microcode | TVM BYOC partition + RSP codegen/template selector | CPU/RSP placement should be a co-design variable. |
| Functional emulator | **ares** | ares | Accuracy gate, not timing truth. |
| Timing/instrumentation emulator | **CEN64 fork** | Heavily instrumented/calibrated CEN64 | Validate every timing assumption against real hardware. |
| Ground truth | **Physical N64 + Tensor64 benchmark harness** | Same, with richer trace correlation | This is authoritative for latency. |
| Search | Python sweeps / Optuna-style outer loop | Timeloop mapper / GAMMA + outer optimizer | Use multi-fidelity pruning: analytical → emulator → hardware. |

## Candidate analytical / DSE projects

### ZigZag

Project: https://github.com/KULeuven-MICAS/zigzag

ZigZag is the strongest **MVP** candidate because it is modular, Python-oriented, supports ONNX ingestion, and already models memory hierarchy, latency, energy, and data reuse. Its abstractions are accelerator-oriented, so Tensor64 would need adapters, but it is a practical place to add:

- CPU and RSP execution engines;
- RDRAM and streaming-weight traffic;
- Tensor64-specific setup/synchronization terms;
- measured bandwidth and throughput tables;
- layout and tile metadata;
- calibration factors learned from physical runs.

Use ZigZag as the front-end analytical substrate, not as a literal model of the N64 microarchitecture.

### Timeloop

Project: https://github.com/NVlabs/timeloop

Timeloop is a strong long-term substrate for mapping and memory-hierarchy exploration. It is particularly attractive when Tensor64 begins asking:

- which tile factors win;
- which loops should be spatial versus temporal;
- how much buffering is worthwhile;
- how dataflow choices alter traffic;
- how a candidate RSP kernel should be mapped.

Timeloop's built-in mapping search is valuable, and GAMMA can provide an alternative genetic mapping search. Timeloop should be treated as a **mapping oracle** feeding Tensor64's compiler/search layer, not as a substitute for a machine simulator.

### Accelergy

Projects:
- https://github.com/Accelergy-Project/accelergy
- https://accelergy.mit.edu/

Accelergy pairs naturally with Timeloop and offers pluggable architecture-level energy/area estimation. It could be useful for relative design comparisons, but any absolute N64 energy results would be speculative until calibrated against physical power measurements.

### MAESTRO

Project: https://github.com/maestro-project/maestro

MAESTRO provides an analytical DNN dataflow cost model with tiling/dataflow reasoning. It is a good baseline and potentially simpler than Timeloop, but less compelling if Tensor64 needs first-class modeling of CPU/RSP heterogeneity, streaming weights, arbitrary synchronization, and custom operators.

### SCALE-Sim

Project: https://github.com/scalesim-project/SCALE-Sim

SCALE-Sim offers detailed cycle/memory/bandwidth trace ideas, but its central abstraction is a systolic-array accelerator. It is useful for methodology and for hypothetical accelerator-style studies, but should **not** be used as the primary literal N64 model.

### Kerncraft

Project: https://github.com/RRZE-HPC/kerncraft

Kerncraft is worth studying for its combination of Roofline, Execution-Cache-Memory modeling, and comparison against real benchmarks. The most reusable value is methodological: define a predictive model, run real kernels, measure error, and calibrate. Its CPU assumptions would require substantial adaptation for R4300 + RSP + RDRAM + PI streaming.

## Compiler/runtime candidates

### TensorFlow Lite Micro

Project: https://github.com/tensorflow/tflite-micro

TFLite Micro is attractive as an **MVP runtime pattern** because it is designed for constrained embedded/DSP systems, supports target-specific optimized kernels, and has profiling hooks. A full TFLM port is optional; Tensor64 can borrow the operator/kernel/profiler architecture while keeping its runtime smaller.

Useful idea: map per-op profiling to the existing Tensor64 tick/timing harness so operator-level predictions can be compared directly with physical runs.

### Apache TVM

Project: https://github.com/apache/tvm  
BYOC docs: https://tvm.apache.org/docs/how_to/tutorials/bring_your_own_codegen.html

TVM is the strongest **advanced compiler** candidate.

A useful Tensor64 decomposition would be:

`n64.cpu` → generated C / tuned R4300 kernels  
`n64.rsp` → RSP microcode or template-selected kernels + DMA/synchronization glue

TVM BYOC gives the right conceptual boundary:

1. register supported patterns;
2. partition profitable subgraphs;
3. lower each region with custom codegen;
4. dispatch through a target-specific runtime.

That makes CPU/RSP placement, fusion, and kernel selection compiler-visible design variables.

### MLIR / LLVM

Docs:
- https://mlir.llvm.org/docs/Tutorials/CreatingADialect/
- https://mlir.llvm.org/docs/Quantization/
- https://mlir.llvm.org/docs/TargetLLVMIR/

MLIR is the most architecturally expressive option but has the highest engineering cost. It becomes compelling if Tensor64 eventually needs a dedicated dialect with operations such as:

- RSP local-memory residency;
- explicit DMA;
- CPU↔RSP synchronization;
- streamed weight tiles;
- quantization/requantization semantics;
- placement/fusion constraints.

For the near term, TVM is likely to deliver more value per engineering week.

## N64 emulator / simulator candidates

### ares

Project: https://github.com/ares-emulator/ares

Use ares as the **functional correctness gate**. It prioritizes accuracy and is already relevant to Tensor64 development. Do not interpret host runtime or emulator wall-clock time as console timing.

### CEN64

Project: https://github.com/n64dev/cen64

CEN64 is the most interesting candidate for **timing-oriented instrumentation** because its architecture separates VR4300, RSP, bus, RDRAM interface, RDP, and I/O subsystems and the project positions itself as cycle-accurate.

However, "cycle-accurate" must itself be validated. Tensor64 should maintain an explicit CEN64-vs-hardware error model.

The first useful additions are aggregate benchmark-region counters rather than enormous full traces:

```text
benchmark_id
region_id
cpu_cycles
cpu_instructions
rsp_cycles
rsp_active_cycles
rdram_read_bytes
rdram_write_bytes
pi_read_bytes
dma_transactions
bus_wait_cycles
sync_events
cache_events_if_reliable
```

### Mupen64Plus

Project: https://github.com/mupen64plus/mupen64plus-core

Mupen64Plus is useful as a cheap instrumentation sandbox because it already exposes debugger, instruction-count, timing, and profiling-oriented build options. It is not a trustworthy absolute timing model, but it could be the fastest place to prototype trace formats and benchmark automation.

### MiSTer N64 core

Project: https://github.com/MiSTer-devel/N64_MiSTer

The MiSTer N64 core is an independent RTL implementation and could be useful when analytical estimates, software emulators, and physical hardware disagree. It is a valuable cross-check, not original-silicon ground truth.

### paraLLEl-RSP / paraLLEl-RDP

Projects:
- https://github.com/Themaister/parallel-rsp
- https://github.com/Themaister/parallel-rdp

paraLLEl-RSP is useful for RSP semantics, disassembly, and kernel debugging. Host JIT performance is irrelevant to native N64 timing.

paraLLEl-RDP is lower priority unless Tensor64 explores graphics hardware abuse or needs to understand graphics/ML bandwidth interference.

## Tensor64 performance model

A single "N64 peak GOPS" number is too crude. Maintain separate empirical roofs for relevant execution engines and data representations.

For operator `k`:

```text
I_k = useful_ops_k / bytes_at_boundary_k
P_k <= min(P_engine, I_k * B_boundary)
```

Tensor64 should maintain multiple calibrated ceilings:

- CPU integer throughput by datatype/kernel family;
- RSP vector throughput by datatype/kernel family;
- CPU↔RDRAM sustainable bandwidth;
- RSP↔RDRAM sustainable bandwidth;
- PI/ROM streaming bandwidth and latency;
- DMA/setup latency by transfer size;
- synchronization and command submission overhead;
- contention penalties;
- layout/packing/requantization costs.

A practical operator timing decomposition is:

```text
T_total =
    T_compute
  + T_memory
  + T_dma_setup
  + T_sync
  + T_layout
  + T_contention
  - T_overlap
```

Critically, `T_overlap` must be modeled explicitly. Tensor64's physical PI work has already shown why bytes divided by CPU-visible blocking time can be misleading when transfer and compute overlap.

## Data contracts

Keep model semantics, predictions, compiled artifacts, emulator traces, and physical measurements separate.

Suggested per-operator record:

```text
op_id
op_type
input_shapes
output_shapes
input_dtype
weight_dtype
accumulator_dtype
algorithmic_ops
weight_bytes
activation_bytes
candidate_engines
layout
tile_parameters

predicted_compute_cycles
predicted_memory_cycles
predicted_dma_cycles
predicted_sync_cycles
predicted_total_cycles

emulator_cpu_cycles
emulator_rsp_cycles
emulator_memory_bytes

hardware_ticks
hardware_service_time
hardware_wait_time

peak_live_memory
git_revision
rom_hash
model_hash
config_hash
```

Predicted and measured fields must remain attached to the **exact configuration** that generated them.

Recommended storage:

- YAML/JSON for human-authored architecture/search configuration;
- JSON Lines for raw benchmark records;
- Parquet for consolidated experiment tables and analysis.

## Validation strategy

The system should answer two different questions:

1. **Absolute prediction:** how closely does predicted latency match the real console?
2. **Design-selection prediction:** does the model correctly rank candidate architectures, quantization choices, tiles, layouts, and CPU/RSP placements?

The second metric can be valuable even when absolute error is imperfect.

### Benchmark ladder

1. **CPU primitives**
   - integer add/multiply/MAC loops;
   - requantization;
   - clamp/saturate;
   - scalar dot products;
   - branch-heavy kernels.

2. **Memory**
   - sequential read/write/copy;
   - varying working-set sizes;
   - stride sweeps;
   - alignment/layout sweeps.

3. **RSP primitives**
   - vector add;
   - MAC/dot-product-like kernels;
   - loads/stores;
   - clamp/requantization;
   - tile-size sweeps.

4. **Transfer and synchronization**
   - empty RSP job;
   - job submission;
   - DMA by size;
   - chained jobs;
   - CPU/RSP overlap.

5. **ML kernels**
   - GEMV;
   - small GEMMs;
   - 1×1 and 3×3 convolution;
   - depthwise convolution;
   - elementwise operations;
   - normalization;
   - activation;
   - softmax approximations where relevant.

6. **Fused kernels**
   - projection + requantization;
   - residual + activation;
   - GEMM/GEMV + epilogue.

7. **Micro-networks / model blocks**
   - compact MLP;
   - CNN-style block;
   - state-space block;
   - attention/sequence block;
   - Falcon-H1-specific decoder components.

8. **End-to-end Tensor64 workloads**
   - full-token decode;
   - prompt/prefill path where relevant;
   - streamed-weight steady state.

### Metrics

Track:

- predicted cycles/time;
- measured physical ticks/time;
- bytes at each memory boundary;
- operational intensity;
- CPU/RSP utilization;
- DMA/PI transfer count and bytes;
- overlap;
- peak live memory;
- bottleneck classification;
- median absolute percentage error;
- p90/p95 prediction error;
- Spearman rank correlation;
- top-k regret.

The design-selection metrics are especially important for architecture search.

## Multi-fidelity co-design loop

```text
candidate model / mapping
        |
        v
memory-feasibility gate
        |
        v
analytical model (cheap)
        |
        v
promising Pareto set
        |
        v
compile CPU/RSP implementation
        |
        v
ares correctness gate
        |
        v
instrumented emulator run
        |
        v
physical N64 run
        |
        v
calibration database
        |
        +----> update analytical parameters
        |
        +----> search next candidate
```

Use the analytical model to screen thousands of candidates, the emulator to reduce that set, and the physical console to resolve the frontier.

## Search variables worth exposing

### Network architecture

- width/depth;
- channel counts;
- state dimension;
- expansion ratios;
- sequence context;
- attention dimensions if present;
- placement of recurrent/state-space operators;
- vocabulary/logit projection strategy.

### Numeric format

- weight bits;
- activation bits;
- accumulator width;
- group size;
- scale granularity;
- symmetric/asymmetric quantization;
- clipping policy;
- requantization placement.

### Graph/compiler

- fusion boundaries;
- operator replacements/approximations;
- CPU vs RSP placement;
- async overlap;
- RSP batching;
- command granularity.

### Layout/mapping

- tensor layout;
- blocking;
- alignment;
- packing;
- tile factors;
- loop order;
- double buffering;
- workspace reuse.

### Streaming/memory

- resident versus streamed weights;
- staging-buffer size;
- number of in-flight buffers;
- PI request size;
- prefetch distance;
- RDRAM partitioning;
- cache-friendly ordering.

## Phased implementation path

### Phase 0 — keep measuring the real machine

Continue Tensor64's current physical-console characterization first. The existing PI/RDRAM benchmark work should become the calibration source for the modeling stack.

Deliverables:

- stable benchmark schema;
- physical CPU/RSP/RDRAM/PI measurements;
- exact ROM/config/result provenance.

### Phase 1 — Tensor64-native analytical model

Build a small Python model before integrating a large external framework.

Inputs:

- operator shapes;
- quantization;
- engine;
- tile;
- measured bandwidth/throughput/setup constants.

Outputs:

- predicted cycles;
- bytes;
- operational intensity;
- bottleneck;
- memory footprint.

This gives a fast reference model and makes assumptions explicit.

### Phase 2 — ZigZag adapter

Use ZigZag for graph ingestion, memory/reuse analysis, and design-space bookkeeping.

Keep Tensor64's measured timing correction terms outside ZigZag where necessary rather than forcing every N64 behavior into accelerator abstractions.

### Phase 3 — automated hardware correlation

For each benchmark candidate:

1. emit analytical prediction;
2. build benchmark ROM;
3. run ares correctness check;
4. run emulator instrumentation where useful;
5. run physical console;
6. store records together;
7. fit/update model parameters;
8. report residual error.

### Phase 4 — compiler integration

Introduce TVM Relax/TIR once the cost model is good enough to make placement decisions.

Add:

- `n64.cpu` backend;
- `n64.rsp` backend;
- fusion/partition rules;
- cost-model callbacks;
- generated C / microcode selection.

### Phase 5 — mapping and architecture search

Bring in Timeloop/Accelergy/GAMMA for RSP-style mapping and memory-hierarchy exploration.

Use an outer search loop for:

- model architecture;
- quantization;
- graph partitioning;
- memory strategy;
- weight streaming;
- mapping/tile parameters.

## Initial success criterion

The highest-value early milestone is narrower than "simulate the whole model":

> Given one quantized GEMV or Falcon-H1 projection, predict with useful accuracy whether CPU or RSP wins, which tile size wins, how many bytes move through RDRAM/PI, and how the prediction compares with both emulator instrumentation and the physical console.

Once that works, the same infrastructure can be expanded to full decoder-layer and whole-model architecture search.

## Project references

Primary projects reviewed:

- ZigZag — https://github.com/KULeuven-MICAS/zigzag
- Timeloop — https://github.com/NVlabs/timeloop
- Accelergy — https://github.com/Accelergy-Project/accelergy
- MAESTRO — https://github.com/maestro-project/maestro
- SCALE-Sim — https://github.com/scalesim-project/SCALE-Sim
- Kerncraft — https://github.com/RRZE-HPC/kerncraft
- TensorFlow Lite Micro — https://github.com/tensorflow/tflite-micro
- Apache TVM — https://github.com/apache/tvm
- TVM BYOC — https://tvm.apache.org/docs/how_to/tutorials/bring_your_own_codegen.html
- MLIR dialect docs — https://mlir.llvm.org/docs/Tutorials/CreatingADialect/
- MLIR quantization docs — https://mlir.llvm.org/docs/Quantization/
- ares — https://github.com/ares-emulator/ares
- CEN64 — https://github.com/n64dev/cen64
- Mupen64Plus — https://github.com/mupen64plus/mupen64plus-core
- MiSTer N64 — https://github.com/MiSTer-devel/N64_MiSTer
- paraLLEl-RSP — https://github.com/Themaister/parallel-rsp
- paraLLEl-RDP — https://github.com/Themaister/parallel-rdp
- Optuna — https://optuna.org/

## Bottom line

The best architecture is a **calibrated hybrid**, not a monolithic simulator:

**model graph → analytical reuse/traffic model → CPU/RSP lowering → functional emulator → instrumented timing model → physical N64 → calibration loop**

For Tensor64 specifically, start with the existing physical benchmark work plus a small Tensor64-native analytical model, then integrate ZigZag. Add TVM and Timeloop only after the first correlation loop is producing useful prediction error and ranking metrics. That sequence gives the project the highest chance of learning from the real N64 instead of spending months making an elegant model of the wrong machine.
