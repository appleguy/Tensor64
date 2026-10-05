# Open-Source Infrastructure for ML Performance Modeling and Hardware–Software Co-Design on Nintendo 64

> **Report 2 of 2 — Deep Research, 2026-10-04**
>
> Companion to Report 1:
> https://github.com/appleguy/Tensor64/blob/main/docs/ML_CODESIGN_INFRASTRUCTURE_DEEP_RESEARCH_REPORT_1_2026-10-04.md
>
> Report 1 initial commit: b13a915
>
> This report is intentionally preserved as an independent second research result. Compare both reports before synthesizing conclusions.

## Executive summary

The Nintendo 64 is a genuinely interesting ML target precisely because it is **not** a miniature modern GPU. Its relevant compute resources are heterogeneous: an in-order MIPS-family R4300i CPU with very small direct-mapped caches; an RSP coprocessor with a small scalar core, an eight-element 16-bit vector unit, only 4 KiB each of instruction and data memory, and explicit DMA to main memory; and a separate RDP graphics pipeline. Main memory is shared by the CPU, RSP, RDP, and other RCP interfaces rather than being a discrete GPU-style VRAM pool. The historical Nintendo programming manual explicitly warns about CPU cache write-back versus RSP DMA visibility and about contention for shared memory/DMA resources. citeturn13view0turn13view1turn13view2turn17view2turn20search13

That architecture changes what “roofline” should mean. A conventional FLOP/s-versus-bytes roofline is too crude. The useful model is a **heterogeneous, multi-ceiling roofline** with at least four execution domains:

| Domain | Recommended performance unit | Critical resource ceilings |
|---|---|---|
| R4300i CPU | integer ops/s, FP ops/s, or kernel-specific cycles | issue/pipeline, I-cache, D-cache, shared RDRAM |
| RSP vector unit | 16-bit vector ops/s or useful MAC/s | vector instruction dependencies, 4 KiB DMEM, 4 KiB IMEM, DMA |
| Shared memory | bytes/s and transaction latency | RDRAM service rate, access size, alignment, CPU/RSP/RDP contention |
| RDP, if exploited | application-specific pixels/commands or equivalent primitive rate | command setup, raster pipeline state, memory traffic |

The strongest overall solution is therefore **not one simulator**. The recommended stack is:

**libdragon + real N64 measurements** as empirical ground truth; **Ares** as a development/correctness emulator rather than an assumed timing oracle; **Timeloop + Accelergy** as the extensible analytical performance/action-count/energy layer; **TVM** as the ML graph/tensor IR and architecture-search front end; and, only if CPU timing fidelity proves necessary, **gem5** as a later-stage detailed R4300i system model. Timeloop explicitly supports analytical mapping/performance exploration over tensor-algebra workloads, Accelergy supports user-defined architecture components and action-based energy models, TVM provides a Python-customizable tensor compiler stack, gem5 presently includes MIPS among its buildable ISAs, and libdragon targets actual N64 hardware. citeturn8view2turn8view1turn8view3turn11view2turn3search1turn3search5

**MAESTRO and SCALE-Sim are valuable secondary models, not the preferred core.** MAESTRO is excellent for exploring dataflows and bandwidth constraints, while SCALE-Sim is a strong systolic-array simulator with explicit SRAM/DRAM traces and current support for sparsity and external memory models. But an N64 RSP is a tiny explicitly managed vector processor, not a 2-D systolic array. Gemmini is even more valuable as a *design-pattern reference*—full-stack accelerator/software co-design, scratchpads, DMA, performance counters—but its RISC-V/RoCC/systolic architecture is fundamentally different from the fixed N64. citeturn8view0turn9view0turn10view2

**GPGPU-Sim should not be a core dependency.** Its execution and memory models are built around NVIDIA CUDA/OpenCL SIMT GPUs, with contemporary GPU concepts including warps, Tensor Cores, CUDA/cuDNN and NVIDIA-oriented validation. Those assumptions are structurally farther from the N64 RSP/RDP than Timeloop's abstract hierarchy or a custom analytical model. It is useful mainly as an example of how to build and validate a cycle-level simulator. citeturn10view1

A practical MVP is achievable without first building a cycle-perfect N64 simulator. Start by characterizing CPU cache/ALU behavior, RSP vector throughput, DMEM access, RSP DMA startup/bandwidth, and shared-memory contention on real hardware. Fit those measurements into a small analytical model, plug that model into Timeloop/TVM-style search, and validate against held-out ML kernels. Deep gem5 work should be an escalation path, not the gating item.

One especially important finding is that several often-repeated N64 numbers—particularly a single “RDRAM latency,” a single sustainable memory bandwidth, arbitration behavior under simultaneous CPU/RSP/RDP traffic, and even some target clock assumptions—should **not be hard-coded merely because they are commonly repeated online**. The primary documents retrieved here establish the topology and cache/local-store organization but do not provide enough information in the cited excerpts to justify a single workload-independent memory latency or sustainable bandwidth figure. Those parameters should be measured and calibrated.

## Open-source modeling ecosystem

### Project comparison

The table below separates tools that can be adapted into the actual infrastructure from tools that are primarily useful as methodological references.

| Project | License / main language | Maturity and activity | What it does well | N64 limitation | Primary sources |
|---|---|---|---|---|---|
| **Apache TVM** | Apache-2.0; C++ + Python | Very mature, high activity; the retrieved repository snapshot shows ~13.8k stars, ~4k forks and substantial current issue/PR traffic | ML graph/tensor IR, TensorIR/Relax, schedule transformation, code generation, autotuning/search; highly customizable from Python | No N64/RSP/RDP backend; MIPS ISA availability in LLVM does not create an N64 backend automatically; runtime assumptions may be excessive for N64 | [Repo](https://github.com/apache/tvm), [docs](https://tvm.apache.org/docs/) citeturn8view3 |
| **Timeloop** | BSD-3-Clause; C++ core with YAML/tooling | Mature research infrastructure; hundreds of commits and active issue tracker | Analytical mapping and performance modeling for dense/sparse tensor algebra; memory hierarchy; spatial/temporal mappings; mapper/search | Does not inherently model an in-order CPU, N64 DMA protocol, RDP, or shared RDRAM arbitration; requires a custom N64 architecture/action model | [Repo](https://github.com/NVlabs/timeloop), [docs](https://timeloop.csail.mit.edu/) citeturn8view2turn0search22 |
| **Accelergy** | MIT; Python | Mature companion to Timeloop; modular plug-in architecture | Architecture-level energy/area estimation from action counts; user-defined primitive and compound components; ERT/ART tables | Has no timing model by itself; N64 energy numbers must be characterized or measured rather than borrowed from accelerator libraries | [Repo](https://github.com/Accelergy-Project/accelergy), [project](https://accelergy.mit.edu/) citeturn8view1turn0search2 |
| **MAESTRO** | MIT; C++ core plus Python/front-end tooling | Mature research prototype; visible development history is older than TVM/gem5/SCALE-Sim | Fast analytical estimation of DNN dataflows, throughput, utilization, buffer/bandwidth demands; off-chip bandwidth constraints | Its dataflow abstraction maps only approximately to an RSP instruction stream and explicit 4 KiB DMEM tiling; no R4300i/RDP model | [Repo](https://github.com/maestro-project/maestro) citeturn8view0 |
| **SCALE-Sim** | MIT; Python | Active research simulator; current generation includes an ISPASS-era v3 feature set | Systolic-array compute cycles, stalls, utilization, double-buffered memories, SRAM/DRAM traces; newer versions add sparsity, Ramulator and Accelergy integration | RSP is not a systolic array. Built-in external-memory assumptions target modern DRAM families rather than N64 RDRAM | [Repo](https://github.com/scalesim-project/scale-sim-v2) citeturn9view0 |
| **Gemmini** | Repository license should be re-checked before redistribution; Scala/Chisel + C/C++ software stack | Highly mature academic co-design platform; ~1.5k stars and active issues/PRs in retrieved snapshot | Exceptional *full-stack methodology*: systolic datapath, scratchpad, DMA, software kernels, cycle-accurate Verilator, performance counters, configurable data types | Architecturally RISC-V/RoCC/systolic, not MIPS/RSP/RDP. Adapting Gemmini itself would amount to modeling a different machine | [Repo](https://github.com/ucb-bar/gemmini), [Chipyard docs](https://chipyard.readthedocs.io/en/stable/Generators/Gemmini.html) citeturn10view2turn0search11 |
| **gem5** | BSD-3-Clause; C++ + Python | Very mature, large active community; >23k commits and substantial current issue/PR traffic in retrieved snapshot | Detailed CPU/cache/memory/system simulation; configurable timing models; current source tree lists MIPS as a supported build ISA | MIPS support is not an N64 model. Accurate VR4300/R4300i pipeline details, RCP devices, RSP, RDP, N64 memory controller and timing all require implementation/calibration | [Repo](https://github.com/gem5/gem5), [site](https://www.gem5.org/) citeturn10view0turn11view2 |
| **GPGPU-Sim** | Project-specific license/COPYRIGHT; primarily C++ | Long-running, substantial community and validation history | Cycle-level NVIDIA GPU execution, CUDA/OpenCL workloads, GPU memory-system analysis, AerialVision/AccelWattch, newer Tensor Core and ML-oriented pathways | SIMT NVIDIA GPU model is a poor structural match to an 8-element N64 vector coprocessor and fixed raster engine | [Repo](https://github.com/gpgpu-sim/gpgpu-sim_distribution) citeturn10view1 |
| **Empirical Roofline Toolkit / NERSC roofline workflow** | Open-source toolkit lineage; exact license of the particular archived/forked copy should be checked before embedding | Established methodology, but substantially less active as a software project than TVM/gem5 | Machine microbenchmarks that discover attainable compute and memory ceilings rather than relying only on datasheet peaks | Stock kernels target modern HPC CPUs/accelerators; N64 requires replacement microkernels and non-FLOP ceilings | [NERSC roofline documentation](https://docs.nersc.gov/tools/performance/roofline/) citeturn5search3turn5search0 |
| **libdragon** | Open-source N64 SDK; C/C++/assembly-oriented ecosystem | Actively maintained N64 homebrew toolchain; documentation retrieved in this research is current into 2026 | Real-hardware deployment, RSP/microcode development, graphics and low-level hardware access; ideal measurement harness | Not itself a performance predictor or ML compiler | [Repo](https://github.com/DragonMinded/libdragon), [docs](https://libdragon.dev/) citeturn3search5turn3search17 |
| **Ares** | Open-source emulator; verify current repository license for redistribution | Actively used accuracy-focused emulator | Fast iteration and correctness/debugging before hardware; libdragon specifically identifies Ares as its preferred accuracy-focused emulator for advanced N64 use | Emulator timing must not automatically be considered hardware timing; calibrate against console measurements | [Repo](https://github.com/ares-emulator/ares) citeturn3search1 |

A useful distinction is that **TVM, Timeloop and Accelergy are abstraction frameworks**, while gem5 and GPGPU-Sim are architectural simulators. For this target, abstraction is actually an advantage early on: N64 behavior can be represented by a comparatively small number of experimentally fitted resource ceilings and latency equations before investing in a full cycle-accurate machine model. Timeloop's mapper and hierarchy descriptions are especially attractive because they already separate workload tensors, architecture, mapping and cost calculation. citeturn8view2turn0search22

Gemmini deserves inclusion despite its poor direct hardware match because its **methodology** is almost exactly the desired co-design loop: parametrized hardware, software kernels, cycle-accurate simulation, data-type customization and performance counters in one platform. It is much better used as a reference implementation for how to organize your N64 stack than as the simulator you actually execute. citeturn10view2

MAESTRO and SCALE-Sim are similarly useful as **independent analytical cross-checks**. If a tiled matrix kernel's Timeloop-derived arithmetic/memory demand disagrees dramatically with MAESTRO or SCALE-Sim under a deliberately simplified equivalent architecture, that is a useful way to expose mistakes in operation counting or tensor reuse—even though neither secondary simulator should define the final N64 timing result. citeturn8view0turn9view0

### Roofline implications for ML

The conventional roofline relationship,

\[
P \leq \min(P_{\mathrm{compute}},\; I \times B_{\mathrm{memory}})
\]

remains useful, but \(P\) should not always mean FLOP/s. For an INT16 RSP convolution, define \(P\) in **useful scalar-equivalent MAC/s or vector instructions/s** and arithmetic intensity \(I\) in useful operations per byte moved between RDRAM and DMEM. Separate rooflines should then distinguish:

\[
P_{\mathrm{RSP}}
\le
\min
\left(
P_{\mathrm{VU}},
I_{\mathrm{RDRAM}}\;B_{\mathrm{RDRAM\rightarrow DMEM}},
I_{\mathrm{DMEM}}\;B_{\mathrm{DMEM}},
P_{\mathrm{dependency}}
\right)
\]

while end-to-end tile time should explicitly contain DMA startup and synchronization:

\[
T_{\mathrm{tile}}
\approx
T_{\mathrm{dma,in}}
+
T_{\mathrm{compute}}
+
T_{\mathrm{dma,out}}
-
T_{\mathrm{overlap}}.
\]

The rationale follows directly from the N64 programming model: RSP software has only DMEM directly available and transfers data from main memory by DMA; Nintendo's manual also calls out DMA alignment and interference with other DMA activity. citeturn17view2

That makes an ERT-style empirical characterization especially appealing. Rather than claiming a nominal number is “the N64 memory bandwidth,” benchmark curves of **transfer size versus achieved bytes/cycle**, separately for cached CPU reads, uncached CPU accesses, RSP DMA and contention cases. This is exactly the spirit of empirical roofline methodology, where attainable memory and compute ceilings are discovered by controlled microkernels. citeturn5search3

## N64 characteristics the model must represent

The best primary sources located in this research are the NEC/SGI R4300i data sheet and Nintendo's original programming documentation, preserved online. The data sheet establishes the CPU microarchitecture; Nintendo's manual establishes how the CPU, RSP, RDP and shared memory are actually assembled and programmed in an N64. citeturn12view0turn15search16

### CPU and cache hierarchy

The R4300i has a **five-stage pipeline**—instruction cache, register/decode, execute, data-cache, and writeback—and the data sheet describes in-order issue/completion with nominal throughput of one instruction per pipeline clock when unstalled. It also specifies one-cycle architectural branch and load delay behavior. These details matter for small ML loops where dependency distance and scheduling can dominate. citeturn13view1turn13view2

The primary caches are unusually small by modern ML standards:

| R4300i element | Primary-source characteristic | Modeling consequence |
|---|---|---|
| Instruction cache | **16 KiB**, direct mapped, 32-byte lines | Kernel/code layout and unrolling can cause real conflict/capacity effects |
| Data cache | **8 KiB**, direct mapped, 16-byte lines, write-back | Tiny tensors may be cache-resident; modest tiling can abruptly become RDRAM-bound |
| Cache datapaths | Separate 64-bit I/D cache datapaths | L1 bandwidth should not be approximated solely from external-memory behavior |
| TLB | 32-entry joint TLB documented by data sheet/manual | Usually secondary for tightly controlled homebrew address spaces, but modelable |
| Flush buffer | Four entries in the R4300i | Relevant to uncached/write-back traffic and detailed CPU modeling |

These values and policies are specified directly in the R4300i data sheet. citeturn12view0turn13view0

The CPU also has architectural floating-point resources: the data sheet describes single- and double-precision floating-point operands and floating-point datapaths. For ML, however, CPU FP capability should be benchmarked rather than treated as automatically preferable to quantized integer code; small-cache and instruction-latency effects can dominate tiny kernels. citeturn12view0

**Target CPU clock:** the exact retail-console clock rate should remain a named configuration parameter until verified from a primary N64 clock specification or measured against a known time base. The source material retrieved here is sufficient for pipeline/cache structure but not sufficient to justify silently hard-coding a console-specific nominal frequency.

### RSP vector processor and microcode

Nintendo describes the RSP as an R4000-like processor comprising a scalar unit, vector unit, IMEM and DMEM. The vector unit exposes **eight 16-bit elements**, while both **IMEM and DMEM are 4 KiB**. That is the central architectural constraint for ML: every useful RSP kernel is an explicitly tiled local-store program. citeturn21view1turn17view2

RSP software can access DMEM directly; main-memory data must first be brought in by DMA. Nintendo's manual states that relevant DMA transfers must respect 64-bit alignment, and that the R4300/RSP software must take care over cache visibility. It also describes task startup as loading boot microcode into IMEM, the task header into DMEM, starting the RSP at PC zero, and then allowing the boot code to load the actual task microcode/data. citeturn17view2

A performance model therefore needs explicit state for:

\[
\{\text{IMEM bytes},\ \text{DMEM bytes},\ \text{vector instruction counts},\
\text{dependency stalls},\ \text{DMA bytes},\ \text{DMA transactions},\
\text{DMA/compute overlap}\}.
\]

This is more similar conceptually to a tiny scratchpad accelerator than to a cache-coherent GPU.

The cited Nintendo excerpts establish an eight-element 16-bit vector organization but do **not** fully specify every vector instruction's saturation, accumulator, rounding and fixed-point semantics. Those details should be imported directly from the SGI RSP Programmer's Guide before building a numerically accurate quantization model; that primary document is available in the preserved SGI/Nintendo documentation collection. citeturn15search9

### RDP, unified memory and interconnect

The RDP is a separate graphics-processing stage, programmed through RCP/RDP commands rather than as a general-purpose tensor core. Nintendo's documentation explicitly distinguishes RSP and RDP state and notes that the two units can execute in parallel; RDP accesses use physical addresses. This makes the RDP potentially interesting for narrowly expressible ML operations—image resampling, lookup-like texture operations or arithmetic that can be expressed by graphics combiners—but it should **not** be counted as generic MAC throughput. citeturn17view2

The key memory fact is easy to miss: **the N64 should be modeled as a unified-memory system, not a CPU plus separate “VRAM.”** Nintendo states that main memory is used in parallel by the R4300 CPU, RSP, RDP and other RCP interfaces; historical development documentation describes 4 MB of main RDRAM and notes that color/frame buffers can be placed anywhere in memory. citeturn20search13turn18search15

This has large ML implications. Model weights, activations, graphics buffers, CPU data and DMA staging buffers compete for the same main-memory capacity and service path. An Expansion Pak configuration should therefore be represented as a separate memory-capacity profile rather than conflated with a separate VRAM hierarchy; the precise expansion-memory parameters should be verified from an appropriate primary specification before being frozen.

Cache coherence is software-managed. If the CPU produces data that the RSP will DMA, the CPU's write-back cache may hold newer data than main memory, so software must write it back first. Conversely, DMA-produced main-memory data can be newer than stale CPU cache lines, requiring invalidation before CPU consumption. citeturn17view2turn20search13

### Parameters that should deliberately remain unspecified

Several values should be modeled as **calibration parameters**, not folklore constants:

| Parameter | Status for this model |
|---|---|
| Retail-console R4300i clock | Verify from primary clock documentation or measurement before hard-coding |
| RSP/RDP clock domain(s) | Same; parameterize |
| Peak raw RDRAM transfer rate | Do not substitute for achievable application bandwidth |
| Sustainable CPU→RDRAM bandwidth | Measure by working-set/access-pattern sweep |
| Sustainable RSP DMA bandwidth | Measure versus transfer length and alignment |
| RDRAM first-access latency | Measure; likely pattern- and arbitration-dependent |
| CPU/RSP/RDP arbitration policy and penalties | Empirically characterize under controlled contention |
| DMA startup cost | Fit from length sweeps |
| Maximum useful DMA overlap | Measure using compute-versus-transfer experiments |
| Full RSP fixed-point rounding/saturation semantics | Import from RSP Programmer's Guide and validate numerically |
| RDP internal timing/resource details needed for nonstandard ML use | Derive from original RDP documentation plus microbenchmarks |
| Energy per CPU instruction/RSP vector op/RDRAM byte | Not exposed as convenient hardware counters; characterize externally |

This is not a weakness in the design. It is actually a better modeling discipline: **architectural facts should be fixed; implementation/timing parameters that cannot be established reliably should be inferred from measurements.**

## Tool-to-N64 mapping and proposed architecture

### Coverage matrix

Here, ✓ means directly useful, △ means useful after customization or only as an approximation, and — means a structural mismatch.

| Tool | R4300i pipeline/cache | RSP vector + 4 KiB local store | RDP | Shared RDRAM / DMA | ML graph/search | Energy | Main gap |
|---|---:|---:|---:|---:|---:|---:|---|
| ERT-style roofline | △ | △ | △ | **✓ empirical** | — | — | Must write N64-native microkernels |
| TVM | △ | △ | — | △ | **✓** | — | Custom MIPS/RSP codegen and target cost model |
| Timeloop | — | **✓/△** | — | **✓/△** | △ | via Accelergy | Needs instruction/DMA/arbitration extensions |
| Accelergy | △ | △ | △ | △ | — | **✓** | Requires calibrated per-action energies |
| MAESTRO | — | △ | — | **✓/△** | △ | △ | Dataflow abstraction is coarser than RSP execution |
| SCALE-Sim | — | △ | — | △ | △ | via integration | Systolic-array assumption |
| Gemmini | — | △ methodological | — | △ methodological | △ | △ | Models an entirely different accelerator architecture |
| gem5 | **✓/△** | — initially | — initially | **✓/△** | — | △ | Major work to implement N64 RCP/RSP/RDP and memory timing |
| GPGPU-Sim | — | — | — | △ methodological | △ | ✓/△ | NVIDIA SIMT assumptions are fundamentally wrong for N64 |
| libdragon + Ares | **✓ measurement** | **✓ measurement** | **✓ behavioral testing** | **✓ measurement** | — | external | Measures behavior but does not provide predictive analytical search |

The ratings follow the projects' documented abstractions: Timeloop targets tensor-algebra mapping onto accelerator/memory hierarchies; Accelergy consumes architecture/action descriptions; SCALE-Sim explicitly targets systolic arrays; Gemmini implements a RISC-V-attached systolic architecture; gem5 exposes configurable processor/system simulation including MIPS; and GPGPU-Sim models NVIDIA-style GPU execution. citeturn8view2turn8view1turn9view0turn10view2turn11view2turn10view1

The most important gap is therefore **not “which existing simulator has an N64 preset?”—none of the mainstream ML co-design tools does.** The real engineering question is which framework has abstractions that are cheap to bend toward a small DMA-fed vector processor. Timeloop/Accelergy wins that comparison; gem5 wins when detailed CPU/system timing is required; TVM wins as the graph/compiler/search layer.

### Recommended analytical decomposition

Rather than force the whole console into one simulator, represent one candidate ML execution as:

\[
T_\text{inference}
=
T_\text{CPU}
+
T_\text{RSP}
+
T_\text{RDP optional}
+
T_\text{transfers}
+
T_\text{synchronization}
-
T_\text{overlap}.
\]

For an RSP operator, use a lower-level model:

\[
T_\text{RSP-op}
=
N_\text{tiles}
\cdot
\max(T_\text{compute},T_\text{DMA-steady})
+
T_\text{DMA-startup}
+
T_\text{tail}
+
T_\text{contention}.
\]

For CPU operators, combine instruction/static scheduling counts with calibrated cache-cost functions:

\[
C_\text{CPU}
=
C_\text{ideal-pipeline}
+
C_\text{dependencies}
+
C_\text{I-cache}
+
C_\text{D-cache}
+
C_\text{RDRAM}.
\]

The five-stage/in-order CPU, direct-mapped caches and explicit RSP DMA behavior are all grounded in primary R4300/Nintendo documentation. citeturn13view1turn13view2turn12view0turn17view2

### Proposed integration architecture

```mermaid
flowchart LR
    A["Model definition
    PyTorch / ONNX / custom DSL"] --> B["TVM Relax / TensorIR
    canonical op graph"]

    B --> C["Partition + schedule search
    CPU / RSP / optional RDP"]
    B --> D["Workload description
    shapes, dtypes, reuse, ops"]

    D --> E["Timeloop-based
    N64 analytical model"]
    E --> F["Custom N64 components
    RSP VU + IMEM/DMEM
    DMA + shared RDRAM"]
    F --> G["Accelergy
    action / energy model"]

    C --> H["N64 code generation"]
    H --> I["R4300i C / assembly"]
    H --> J["RSP microcode"]
    H --> K["Optional RDP commands"]

    I --> L["Ares emulator"]
    J --> L
    K --> L

    I --> M["Real N64
    libdragon harness"]
    J --> M
    K --> M

    L --> N["Correctness + traces"]
    M --> O["Timers / task latency
    DMA sweeps / external power"]

    N --> P["Calibration database"]
    O --> P
    P --> F

    E --> Q["Predicted cycles
    bandwidth / roofline position"]
    G --> Q
    Q --> R["Architecture optimizer
    Pareto ranking"]
    R --> C
```

A key design choice here is that **TVM does not have to run a conventional TVM runtime on the console**. TVM can be used off-target for graph import, canonicalization, tensor scheduling and candidate generation, then emit a compact intermediate schedule that a purpose-built N64 code generator lowers into libdragon-compatible CPU code and RSP microcode. That avoids dragging unnecessary runtime machinery into a memory-constrained console while retaining TVM's strongest capabilities. TVM's current architecture is explicitly designed around customizable high-level Relax and low-level TensorIR transformations. citeturn8view3

## Measurement, calibration, and real-hardware correlation

### Real N64 versus emulator

The real console should be the timing authority. libdragon is explicitly designed to build software for N64 hardware and provides the low-level environment needed for custom RSP work. Its documentation recommends Ares as an accuracy-focused emulator for advanced libdragon functionality, making Ares an excellent **correctness and iteration tier**. citeturn3search1turn3search5turn3search17

The hierarchy should be:

**Host analytical model → emulator → real console.**

The emulator catches functional and memory-layout mistakes quickly. The real N64 determines timing coefficients. Emulator timing is retained as another explanatory variable and can be evaluated for correlation, but it is not accepted as cycle truth merely because the emulator is accurate functionally.

For CPU regions, instrument entry/exit with a high-resolution platform timer or the CPU's CP0 Count mechanism. The R4300i explicitly exposes a Count register in CP0; the conversion from counter ticks to processor cycles should be experimentally verified rather than assumed. citeturn13view1

For RSP kernels, collect both **static** and **dynamic** information. Static assembly analysis can count vector/scalar/load/store/branch instructions and dependency chains. Dynamic measurements should timestamp RSP task launch and completion and use microcode-visible memory/mailboxes where useful to separate DMA and compute phases. The RSP task/microcode loading model documented by Nintendo makes this instrumentation practical. citeturn17view2

DMA characterization is particularly important. For each direction, sweep:

\[
\text{size} \times \text{alignment} \times \text{cache state}
\times \text{concurrent CPU load}
\times \text{concurrent RDP load}.
\]

Fit a piecewise model such as

\[
T_\mathrm{DMA}(n)
=
\alpha_\mathrm{DMA}
+
\frac{n}{B_\mathrm{eff}(n)}
+
\Delta_\mathrm{alignment}
+
\Delta_\mathrm{contention}.
\]

Nintendo's original documentation explicitly flags DMA alignment, write-back/invalidation requirements, and interference between CPU/RSP memory activity, so these cannot safely be collapsed into a single bandwidth constant. citeturn17view2turn20search13

### Calibration strategy

Calibration should happen hierarchically rather than by fitting end-to-end network latency directly.

First fit **primitive parameters**:

| Model component | Calibration workload | Fitted quantities |
|---|---|---|
| CPU pipeline | dependency-controlled ALU/branch/load loops | issue cost, load-use penalty, branch behavior |
| I-cache | increasing code footprints / conflict patterns | hit region, capacity/conflict penalties |
| D-cache | pointer/stride/working-set sweeps | hit cost, miss cost, write-back behavior |
| RSP VU | independent and dependent vector instruction chains | throughput and latency by instruction class |
| DMEM | vector/scalar load/store loops | sustainable local-store throughput |
| RSP DMA | length/alignment sweeps | startup, steady bandwidth, boundary effects |
| Shared RDRAM | CPU + RSP + optional RDP stress combinations | contention/arbitration correction |
| RDP | controlled command streams | command/service rate for any ML-relevant primitive |
| Energy | repeated steady kernels plus idle baseline | joules/inference and coarse per-action coefficients |

Then fit **kernel residuals** using GEMM/convolution/etc. Only after those stages should full-model measurements be used as an external validation set.

I would use robust regression or constrained nonlinear least squares rather than an unconstrained black-box regressor. Parameters such as bandwidth, startup latency and operation throughput have physical meaning; constraining them preserves interpretability and makes extrapolation to unseen tensor shapes much safer.

Keep at least one dimension of every benchmark family out of calibration. For example, calibrate DMA at transfer sizes \(64, 128, 256, 512,\dots\) bytes but reserve intermediate sizes and some alignments for validation. For matrix kernels, hold out entire shapes, not random repetitions of already-fitted shapes.

### Energy measurement

Do not assume an on-chip energy counter exists. Accelergy can still be useful, but its N64 primitive costs must be populated from empirical measurements rather than a modern process library. Its architecture explicitly allows user-defined primitive components and action energy tables, which is exactly what is needed here. citeturn8view1

The most defensible first energy metric is therefore external:

\[
E_\mathrm{inference}
=
\int_{t_0}^{t_1}
(P_\mathrm{active}(t)-P_\mathrm{idle})\,dt.
\]

Use a sufficiently high-rate power analyzer on the console's supply path, repeat kernels in long batches to increase signal-to-noise ratio, and subtract a matched idle/baseline phase. Report **system energy per inference**, not fictitious “RSP joules” until component-level attribution has actually been calibrated.

Accelergy can subsequently allocate that measured system energy across CPU operations, RSP vectors, DMEM actions and RDRAM traffic by fitting per-action coefficients—but those allocations should be described as a calibrated model, not direct hardware readings. citeturn8view1

## Recommended stack, experiments, and delivery plan

### Shortlist

Effort figures below are planning estimates for experienced compiler/architecture engineers with N64 hardware access; they are not claims made by the upstream projects.

| Priority | Project(s) | Role | Initial effort | Risk | Recommendation |
|---|---|---|---:|---|---|
| **Core** | **libdragon + Ares** | Measurement harness, real execution, RSP development, correctness emulator | ~2–4 engineer-weeks | Low–medium | Adopt immediately. This is the empirical foundation and prevents the model from becoming a very elegant spreadsheet about an imaginary N64. |
| **Core** | **Timeloop + Accelergy** | Analytical RSP/memory model, mapping search, calibrated energy/actions | ~5–9 engineer-weeks | Medium | Best reusable modeling core. Create custom N64 components rather than pretending the RSP is a stock accelerator. |
| **Core** | **TVM** | ML graph IR, quantization/layout transformation, operator partitioning, search | ~6–12 engineer-weeks for useful N64 integration | Medium–high | Adopt off-target. Build a small N64 lowering layer rather than a full TVM runtime port initially. |
| **Core methodology** | **ERT-style roofline harness** | Empirical compute/memory ceilings | ~2–4 engineer-weeks | Low | Reimplement the methodology as N64-native CPU/RSP microbenchmarks; do not depend heavily on legacy host-specific ERT code. |
| **Optional deep-fidelity** | **gem5** | Detailed R4300i/cache/memory/system simulator | ~12–24+ engineer-weeks | High | Add only when analytical CPU timing error demonstrably limits architecture decisions. |

Timeloop and Accelergy are especially complementary: Timeloop estimates mapping/performance and produces architecture/action information; Accelergy is designed to turn such action counts into architecture-level energy estimates using extensible plug-ins. citeturn8view2turn8view1

TVM is worth the integration cost because the ultimate question is not just “how fast is this kernel?” but **“which model architecture, tensor layout, precision, tiling and CPU/RSP partition should be generated?”** Its compiler IR and transformation/search infrastructure address that layer much better than an architecture simulator. citeturn8view3

gem5 should be a deliberate second-stage investment. Current gem5 can build a MIPS target, but MIPS ISA execution is only the starting point. A credible N64 configuration would still require a VR4300/R4300i-appropriate CPU model, cache behavior, N64 memory/controller semantics, DMA-visible RCP devices and eventually at least abstract RSP/RDP timing. citeturn11view2turn10view0

I would **not** put Gemmini, SCALE-Sim or GPGPU-Sim on the critical path. Gemmini is the best architecture/reference implementation to study; SCALE-Sim is useful for cross-checking matrix reuse; GPGPU-Sim is useful for simulator-validation methodology. None describes the target machine closely enough to justify reshaping the N64 around its abstractions. citeturn10view2turn9view0turn10view1

### Experiment matrix

The first experiments should deliberately isolate one resource at a time.

**CPU characterization.** Measure dependent and independent integer operations, multiply/divide, FP operations relevant to inference, loads/stores, branches, code-footprint sweeps, data working-set sweeps, stride/conflict patterns, cached versus deliberately uncached access, and cache write-back effects. The R4300i's five-stage pipeline and tiny direct-mapped caches make these effects first-order rather than implementation trivia. citeturn13view0turn13view1turn13view2

**RSP characterization.** Build microcode for independent and dependency-chained vector arithmetic, scalar/vector load/store combinations, DMEM copy/reduction loops, IMEM-size stress, and DMA-plus-compute overlap. Vary tile sizes until the 4 KiB DMEM capacity boundary is crossed. The RSP's eight-element vector unit and 4 KiB IMEM/DMEM capacities are fixed architectural constraints. citeturn21view1

**Memory/contention characterization.** Measure CPU alone, RSP DMA alone, RDP traffic alone where practical, then CPU+RSP, CPU+RDP, RSP+RDP, and all three. This directly measures the unified-memory contention that the Nintendo manual says exists among CPU, RSP, RDP and other interfaces. citeturn20search13

Next move to ML kernels:

| Kernel | Why it matters | Parameters to sweep |
|---|---|---|
| Quantized GEMM | Core dense/MLP primitive | M/N/K, INT16/other supported representations, tile size, CPU vs RSP |
| 1×1 convolution | GEMM-like CNN baseline | channels, spatial size, layout |
| Small direct convolution | Tests reuse and RSP DMEM pressure | kernel size, channels, tiling |
| Depthwise convolution | Very different arithmetic intensity | channel count, spatial tile |
| Activation/LUT | Tests memory versus arithmetic | table size, in-place/out-of-place |
| Reduction / pooling | Tests vector reduction and memory hierarchy | width, vectorization strategy |
| Normalization approximation | Mixes reduction, scaling, fixed-point numerics | vector size and approximation |
| Tensor transpose/layout conversion | Often hidden co-design cost | dimensions, tile size, DMA strategy |

Finally validate whole models that are small enough to be architecturally plausible: compact MLPs, tiny CNNs, audio/time-series models, and deliberately co-designed networks whose channel counts and tile dimensions line up with RSP vector width and DMEM capacity.

The architecture search objective should include **accuracy and memory footprint as well as speed**:

\[
\text{Pareto objectives}
=
\{
\text{task accuracy},
\text{latency},
\text{throughput},
\text{RAM footprint},
\text{ROM/model bytes},
\text{energy}
\}.
\]

A model that is 8% faster but forces an extra tensor materialization that no longer fits the desired memory budget is not actually a superior N64 architecture.

### Validation metrics

Report prediction quality at primitive, kernel and network levels rather than one aggregate number.

| Metric | Definition / purpose | Proposed acceptance target |
|---|---|---|
| Latency error | \(|T_p-T_m|/T_m\) | ≤5–10% for stable primitives; ≤10–15% kernels |
| Full-network latency error | End-to-end measured versus predicted | ≤15–20% initial target |
| Cycle error | Predicted versus measured calibrated cycles | Same tiers as latency |
| Throughput | inferences/s or useful MAC/s | Report measured + predicted |
| RDRAM throughput | bytes/s or bytes/calibrated cycle | ≤10–15% error on held-out transfer sizes |
| RSP utilization | useful vector work / available vector issue opportunities | Trend and absolute prediction |
| DMA fraction | DMA/stall time as share of operator latency | Validate across tile shapes |
| Model ranking | Spearman correlation between predicted and measured architecture rankings | \(\rho \ge 0.9\) proposed |
| Tail variability | p50/p95/p99 latency across repetitions | Detect scheduling/interference effects |
| Energy | joules/inference, baseline corrected | Initial system-level measurement |
| Numerical error | Error versus reference FP model | Application-specific bound |
| Capacity | peak working RAM + model/ROM bytes | Must satisfy chosen N64 configuration |

The ranking metric is particularly important. For co-design, a model can be imperfect in absolute cycles yet still be highly useful if it consistently identifies which architecture is faster. Conversely, a low mean error that misorders candidate architectures is dangerous.

Use confidence intervals from repeated real-console runs. Detect and separately report warm-cache/cold-cache cases rather than averaging them together; direct-mapped 8 KiB D-cache and 16 KiB I-cache behavior can produce qualitatively different regimes. citeturn13view0

### Development timeline

A roughly four-to-six-month first implementation is realistic if gem5 is kept off the MVP critical path.

```mermaid
gantt
    title Proposed N64 ML Modeling Infrastructure
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d

    section Ground truth
    libdragon benchmark harness          :a1, 2026-10-12, 2w
    CPU cache and instruction benchmarks :a2, after a1, 2w
    RSP vector and DMEM benchmarks       :a3, after a1, 3w
    DMA and contention characterization  :a4, after a3, 3w
    External power measurement           :a5, after a2, 3w

    section Analytical model
    N64 roofline schema                  :b1, 2026-10-19, 2w
    Timeloop N64 architecture model      :b2, after b1, 4w
    Accelergy custom action models       :b3, after b2, 3w
    Calibration database and fitter      :b4, after a4, 3w

    section Compiler and co-design
    TVM graph import and canonical IR    :c1, 2026-10-26, 3w
    CPU/RSP partition representation     :c2, after c1, 3w
    RSP tiling and schedule search       :c3, after c2, 4w
    N64 code-generation bridge           :c4, after c2, 5w

    section Validation
    Primitive held-out validation        :d1, after b4, 2w
    ML kernel validation                 :d2, after c4, 3w
    End-to-end model search              :d3, after d2, 3w
    Accuracy and Pareto analysis         :d4, after d3, 2w

    section Optional fidelity
    gem5 R4300i baseline                 :e1, after d1, 5w
    N64 memory and RCP device model      :e2, after e1, 8w
```

The main milestone at the end of the first phase should not be “gem5 boots an N64 image.” It should be **a calibrated predictor that can take two alternative quantized network/operator schedules and correctly rank their real-N64 latency**. Once that works, compiler search, energy modeling and progressively deeper simulation become useful rather than speculative.

The resulting architecture would combine the strongest pieces of existing open-source work without inheriting their wrong assumptions: TVM supplies ML representation and search; Timeloop supplies tensor/memory mapping machinery; Accelergy supplies extensible action accounting; libdragon/Ares supply a fast test loop; real hardware supplies truth; and gem5 remains available when the simple CPU/memory model demonstrably stops being good enough. That is a much lower-risk route to a serious N64 hardware–software co-design platform than trying to turn either a GPU simulator or systolic-array simulator into a console it was never designed to represent. citeturn8view3turn8view2turn8view1turn3search1turn10view0
