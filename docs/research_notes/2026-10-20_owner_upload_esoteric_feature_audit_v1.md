<!-- Owner upload 2026-10-20 ~17:3x PDT (ChatGPT deep-research report), verbatim below. Assessment: 2026-10-20_esoteric_feature_audit_assessment_v1.md -->

# Tensor64 and the N64’s Underused Hardware: An Esoteric-Feature Audit

## Executive summary

Tensor64 is already unusually deep into the Nintendo 64 hardware. It is not merely “C code compiled for MIPS”: the current `main` branch is explicitly a physical-telemetry and hardware/model-co-design project, with real-console measurements treated as authoritative and emulator timing kept separate. The repository contains custom RSP kernels, PI-DMA experimentation, hardware telemetry, cache-coherency handling, RDRAM/RI probes, SummerCart64 recovery/control plumbing, and a standards-based ONNX/Timeloop/Chakra/Perfetto co-design layer. fileciteturn17file0L2-L2 fileciteturn18file0L2-L2

The biggest conclusion is kind of funny, honestly: **the most promising remaining tricks are not the spectacular-looking ones**. RDP abuse and exotic TLB mappings are real possibilities, but the near-term wins are more likely to come from exploiting awkward low-level details around the already-fast RSP/PI path:

1. **Turn the VR4300 D-cache into a software-managed scratchpad for selected transient lines.** `Create Dirty Exclusive_D` can establish a cache line without first fetching its old contents; a full-line overwrite can then be performed with two 64-bit `SD`s. If the data dies locally, `Hit Invalidate_D` can discard it without a writeback. The R4300 explicitly provides these cache operations, while its D-cache has 16-byte lines and a 64-bit internal data path. citeturn5view0turn5view1turn5view2

2. **Keep attacking packed INT4 at the RSP load/accumulator level, not with scalar unpacking.** Tensor64’s current repository already contains a SOL7-family experiment built around the obscure RSP `LUV` packed-load behavior plus `VMUDL`/`VMUDN`/`VMADH`/`VMADN`, `VSAR`, and carry-aware vector addition. That is exactly the right class of experiment: transform the *stored tensor layout* so the RSP’s weird load formats become useful arithmetic primitives. The official RSP documentation defines multidimensional SP DMA and these nonstandard packed/vector instructions. citeturn10search0

3. **Exploit the RSP’s 48-bit accumulator more aggressively.** Its value is not merely “extra precision.” With `VSAR` and `VADDC`/VCO carry propagation, it can keep exact wide dot-product state on the RSP and avoid round-tripping reductions through the CPU. This is particularly attractive for low-bit GEMV, fixed-point epilogues, and tiled accumulation. citeturn10search0

4. **Probe SP DMA `length/count/skip` as a genuine strided tensor primitive.** The SP DMA engine can transfer multiple lines with an inter-line skip, rather than requiring every RDRAM→DMEM movement to be separately programmed. The official RSP guide defines `length`, `count`, and `skip` explicitly. That could reduce command/scalar overhead for KV slices, metadata, tiled matrices, and interleaved scale records. citeturn10search0

5. **Use 64-bit VR4300 instructions selectively, not globally.** The N64 CPU is a **MIPS III** implementation, not MIPS IV. Its 32 general-purpose registers are 64 bits wide and it implements 64-bit integer arithmetic, shifts, load/store, multiply/divide, and associated operations. But the N64-facing external system interface is only 32 bits wide. Consequently, `LD`/`SD` can reduce instruction count substantially for cache-hot copying, clearing, hashing, descriptors, and packed metadata, but they do **not** double RDRAM or PI bandwidth. citeturn4view0turn4view1

6. **Do not use 64-bit multiply/divide merely because they exist.** The documented operation latencies are roughly 5 cycles for `MULT`, 8 for `DMULT`, 37 for `DIV`, and 69 for `DDIV`. Tensor64 should keep 32-bit arithmetic wherever bounds prove it sufficient and use 64-bit arithmetic for overflow avoidance or data movement, not as a presumed faster path. citeturn5view4

7. **Treat VI as an RDRAM consumer that can be scheduled, not immutable background noise.** Tensor64 already has a recent RDRAM-geometry probe that can compare work with VI enabled and disabled. A deliberately headless/high-throughput execution mode, or coarse token-boundary display scheduling, could recover bandwidth for CPU/RSP/RDRAM-heavy phases. This should be measured rather than assumed: the N64 programming documentation makes clear that VI operates by DMA from RDRAM. citeturn10search1

8. **A carefully controlled TLB experiment is worthwhile.** The VR4300 has 32 TLB entries and supports page sizes from 4 KiB through 16 MiB; its D-cache is direct-mapped and virtually indexed/physically tagged. That combination permits deliberate virtual-index placement—effectively cache coloring—for a few exceptionally hot buffers. It is clever, reversible, and potentially useful, but it also creates synonym/coherency hazards. This belongs behind an experimental flag, not in the default runtime. citeturn5view6turn10search2

9. **The RDP is a plausible auxiliary fixed-function tensor engine, but it is a second-tier research bet.** Its color combiner computes programmable expressions of the form `(A-B)*C+D`, twice in two-cycle mode, and has programmable constant registers, textures, and noise sources. That is startlingly close to useful low-precision affine arithmetic. Still, data must be recast as graphics primitives/textures and results written through the pixel pipeline, so setup and RDRAM traffic may erase the arithmetic win. citeturn11view1turn12view1

10. **CIC/IPL/PIF behavior is mainly an engineering-quality feature for Tensor64, not a throughput engine.** The existing warm-relaunch/recovery work is valuable for physical-HIL reliability. Trying to preserve model working state through unusual boot paths is much less attractive: it adds boot/CIC and memory-initialization dependencies to a performance problem whose major costs are elsewhere.

My recommended order is therefore **cache-line scratch protocol → SP strided DMA → RSP accumulator/load-format experiments → 64-bit load/store hot paths → VI scheduling → TLB coloring**, with RDP compute after those. The interesting little twist is that several of these can compose: a CPU can construct descriptors in CDE-created cache lines while PI streams weights, SP DMA gathers a strided tile, and the RSP consumes it with packed loads and wide accumulator arithmetic. That is a much more plausible “N64-native tensor machine” than trying to make any one subsystem do everything.

## Tensor64 repository inventory and present hardware use

Tensor64’s top-level README defines the project as a language-model inference/co-design effort for real Nintendo 64 hardware and states that the current phase is **physical telemetry plus hardware/model co-design**. It also says Falcon-H1 and earlier checkpoints are now reference workloads rather than the optimization target, and explicitly separates Ares guest timing from physical-console evidence. fileciteturn17file0L2-L2

The repository-level instructions additionally redirect N64 hardware research toward the expanded `/Volumes/NVM/n64-research` corpus and its specialized skills, rather than treating older summary documents as the hardware authority. That matters here because several “facts” common in old N64 homebrew discussions—especially around cartridge hardware, timing, and emulation—are exactly the sort of thing Tensor64’s evidence policy is designed not to promote without source or physical confirmation. fileciteturn1file0L2-L2

### Repository structure

The important areas from the current `main` checkout are:

| Area | Key contents | Role in Tensor64 |
|---|---|---|
| `README.md`, `docs/` | Current program status, architecture studies, evidence policy, physical benchmark ladder, research notes | Research/program authority and decision record. fileciteturn17file0L2-L2 |
| `.agents/skills/` | N64 reference research, evidence/provenance procedures | Tells agents which local hardware corpus and evidentiary standards to use. fileciteturn1file0L2-L2 |
| `benchmarks/n64/` | Main N64 ROMs, telemetry, PI calibration, RDRAM probes, crash recovery, SC64 integration, model/operator probes | Physical and emulator-side execution laboratory. The README documents matched CPU/RSP GEMV work and stresses that emulator counters are not physical calibration. fileciteturn17file0L2-L2 |
| `benchmarks/n64/rsp/` | Custom RSP assembly and C wrappers for GEMV, INT4, vector operations, recurrence/Mamba, ternary decode and epilogues | Core custom microcode work. |
| `benchmarks/n64/kernels/` | Model-shaped GEMV, norm/quantization, SwiGLU, RoPE, attention, KV and RSP assembly kernels | Focused operator-level implementation/benchmark layer. |
| `benchmarks/n64/sol5_*`, `sol6_*`, `sol7_gemv/` | Successive low-bit/RSP pipeline experiments | Active search space for more native RSP execution. |
| `benchmarks/n64/rdram_geometry_probe/` | Direct RDRAM/register, access-pattern, SP/PI contention and VI-state experiments | Memory-subsystem characterization. |
| `codesign/tensor64_codesign/` | `calibration`, `roofline`, `scheduler`, `telemetry`, `evidence`, `manifests`, `model_candidate`, `onnx_projection`, `timeloop_adapter`, `chakra_plan`, `perfetto`, held-out validation, etc. | Host-side calibrated hardware/software co-design model. Tensor64 owns N64 topology, contention, legal overlap, scheduling and physical telemetry normalization. fileciteturn18file0L2-L2 |
| `scripts/`, `tests/`, `eval_outputs/` | Physical orchestration, verification, extraction, analysis, regression gates | Evidence collection and reproducibility. |
| `toolchain-cache/` | Cached N64/libdragon toolchain and emulator/test assets | Build/iteration support. |

The co-design boundary is quite disciplined: ONNX owns persisted model semantics; Timeloop owns contraction/mapping artifacts; Chakra represents mapped dependencies/resources; Tensor64 adds physical N64 topology, calibrated costs, contention, overlap and scheduling; Perfetto represents detailed timing; and **physical N64 + SummerCart64 measurements are authoritative**. fileciteturn18file0L2-L2

That architecture is relevant to the esoteric-feature work because a hardware trick should not merely win a microbenchmark. It has to become a new calibrated candidate—layout, kernel, resource contention and schedule—and then survive composed physical tests. Tensor64’s telemetry explicitly forbids assuming component timers add to wall time, because PI, CPU, RSP and SP activity can overlap. fileciteturn18file0L2-L2

### Build system and dependencies

The N64 side uses the native **libdragon** SDK/toolchain and GNU Make, with the N64 build importing libdragon’s `n64.mk`; the project README states native macOS/arm64 libdragon integration is complete. fileciteturn17file0L2-L2 The main N64 Makefile exposes a large family of compile-time experiments—for telemetry, PI research, RSP execution, grouped streaming, RDRAM tuning, SD/engram probes, model decoders and operator probes—rather than forcing experimental hardware behavior into one production binary.

The Python co-design stack is deliberately standards-oriented rather than building a private graph language. Its optional vertical slice uses NumPy, ONNX and JSON Schema, while Tensor64’s own manifest/telemetry validation can remain dependency-light. fileciteturn18file0L2-L2 The current pinned dependency set inspected in `codesign/requirements.txt` is `jsonschema`, `numpy`, `onnx`, and `protobuf`; Chakra protocol definitions are vendored/pinned in the co-design tree.

### Existing use of N64-specific mechanisms

A useful distinction is **already exploited**, **currently under experiment**, and **largely unexploited**.

Tensor64 already makes heavy use of custom RSP microcode, PI DMA and timing-profile experimentation, CPU cache maintenance around DMA, cached/uncached aliases, CP0 Count timing, RSP/PI overlap, raw hardware-register telemetry, crash/recovery state, and SummerCart64 host communication. The repository’s public project record already documents matched RSP/CPU low-bit GEMV paths and the difference between physical and emulator evidence. fileciteturn17file0L2-L2

Current checkout inspection also shows newer experiments using unusually obscure mechanisms: `sol7_gemv/rsp_sol7a_full_matrix.S` uses `LUV`, `VMUDL`, `VMUDN`, `VMADH`, `VMADN`, `VSAR`, `VADDC` and asynchronous RSP DMA; `rdram_geometry_probe/main.c` uses direct 64-bit uncached loads, raw SP DMA, RDRAM register inspection, PI contention and a controlled VI-off phase. Those are best described as **experimental hardware investigations**, not established production wins.

What I did **not** find as a mature Tensor64 runtime mechanism is equally interesting: no broad use of software-managed CDE cache scratch lines, no systematic CPU `LD`/`SD` optimization layer, no deliberate TLB cache coloring, no deployed SP `count/skip` tensor-gather abstraction, no RSP reciprocal/square-root normalization backend, and no RDP-as-tensor-compute backend.

The current datapath therefore looks approximately like this:

```mermaid
flowchart LR
    CART["SummerCart64 / cartridge storage"]
    PI["PI DMA"]
    RAM["RDRAM"]
    DC["VR4300 D-cache"]
    CPU["VR4300 CPU\nMIPS III"]
    SP["SP DMA"]
    DMEM["RSP DMEM\n4 KiB"]
    RSP["RSP scalar +\n8×16-bit vector unit"]
    RDP["RDP\nTMEM + combiner + blender"]
    VI["VI scanout"]

    CART --> PI --> RAM
    RAM <--> DC <--> CPU
    RAM <--> SP <--> DMEM <--> RSP
    RAM <--> RDP
    RDP --> RAM
    RAM --> VI

    CPU -. "commands / synchronization" .-> PI
    CPU -. "RSPQ / microcode commands" .-> RSP
    CPU -. "candidate future use" .-> RDP
```

This division is important: CPU cache, SP DMA, PI DMA, RSP execution, RDP traffic and VI scanout ultimately meet around RDRAM/system resources, so the winning strategy is usually to **reduce unnecessary movement and expose overlap**, not merely maximize one isolated unit. Tensor64’s own co-design semantics already encode that principle. fileciteturn18file0L2-L2

## Hardware baseline from primary documentation

The CPU is an NEC/SGI-derived **VR4300/R4300-class MIPS III processor**. The R4300 specification describes MIPS I/II/III compatibility, 32 64-bit general-purpose registers, 64-bit floating-point registers, byte through doubleword data types, and unaligned doubleword support through `LDL`/`LDR`. It does **not** make the N64 a MIPS IV machine. citeturn4view0turn7search1

Architecturally, this is a pleasantly weird combination:

- The integer register file and major internal CPU datapaths are 64 bits. citeturn4view0turn4view1
- The external system interface is 32 bits, so an uncached 64-bit transfer cannot magically become a single 64-bit RDRAM/system-bus transaction. citeturn4view1
- The D-cache is write-back, direct-mapped, 16-byte-line, virtually indexed and physically tagged; the processor exposes explicit software cache operations. citeturn5view2turn5view0
- External agents cannot snoop or manipulate CPU cache state for coherence; software has to manage CPU↔DMA boundaries. citeturn5view2
- The MMU has 32 TLB entries, supports paired mappings, and offers page sizes of 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB and 16 MiB. citeturn5view6

The RSP is the more interesting numerical engine. Nintendo/SGI’s RSP guide documents the scalar processor plus vector unit, packed vector memory operations, multiply/accumulate families, accumulator extraction/control, and an SP DMA engine whose transfer register includes **length, count and skip**—in other words, a small hardware multidimensional transfer engine, not merely memcpy-to-DMEM. citeturn10search0

The RDP is also more general than a “triangle drawer.” Nintendo documents a programmable color combiner whose fundamental arithmetic is:

\[
\mathrm{out}=(A-B)\times C+D
\]

and states that two such calculations can be chained in two-cycle mode. Inputs can come from textures, constants, previous combined values, shade values, alpha channels, LOD fractions, conversion constants and even the hardware noise source. citeturn11view1turn12view1

That is not hypothetical reverse engineering—the official programming manual expressly describes custom combiner definitions and their `(A-B)*C+D` arithmetic. citeturn11view1

The same manual documents the RDP’s texture/color-conversion path, including programmable conversion constants, while the system architecture gives VI its own RDRAM-reading scanout role. citeturn12view0turn10search1

So, yeah: there are essentially **three compute-ish domains** available to Tensor64—VR4300 scalar integer/FP, RSP SIMD/fixed-point, and RDP fixed-function pixel math—plus three extremely consequential movement domains: CPU cache/RDRAM, SP DMA and PI DMA.

## Esoteric features and their Tensor64 relevance

**VR4300 Create-Dirty cache lines.** The `CACHE` instruction includes a D-cache “Create Dirty Exclusive” operation. Conceptually, instead of missing on a store and fetching the old 16-byte line before modifying it, software explicitly establishes the cache-line tag/state as dirty and then overwrites the line. citeturn5view0turn5view2 For Tensor64, that is attractive anywhere a transient output or descriptor is completely regenerated: activation staging, quantization scratch, small command records, temporary reductions, and zeroed tensor workspace.

The key rule is brutal but simple: **all bytes that might subsequently be read must be written first**. The old line contents are not something the algorithm can depend on. It is therefore a terrible general allocator primitive and a potentially excellent specialized tensor scratch primitive. Because DMA engines do not snoop the CPU cache, such data must still be explicitly written back before PI/SP/RSP consumption. citeturn5view2

The ideal 16-byte initialization sequence is:

```asm
    .set    mips3
    # a0 is 16-byte aligned; old memory contents are irrelevant.
    cache   0x0d, 0(a0)       # Create Dirty Exclusive_D
    sd      zero, 0(a0)
    sd      zero, 8(a0)
```

For transient data that never needs to reach RDRAM, a later hit-invalidate can simply kill the line rather than paying a writeback. This creates, in effect, a tiny explicitly managed **L1 scratchpad protocol** on a CPU whose ordinary D-cache behavior was designed for general-purpose workloads, not tensor streaming. The exact opcode wrapper should be assembler-verified against the project’s VR4300 target before use. citeturn5view0

**Packed RSP loads as tensor-format instructions.** The RSP’s `LPV`/`LUV` family was designed for graphics/audio-style packed data, but a tensor packer can turn those lane-placement semantics into useful decompression. The official RSP guide describes `LUV` as an unsigned packed-vector load and documents the associated vector arithmetic. citeturn10search0

Tensor64’s current SOL7 direction is particularly clever: store pairs of affine INT4 nibbles in byte layouts selected for `LUV`, derive one nibble via `VMUDL`, and algebraically fold the other into activation-side precomputation rather than literally unpacking every four-bit weight. This is exactly how an N64-native model format should be designed: **not “compress weights, then decode them”; instead make the compressed representation itself an RSP operand format.**

The risk is that RSP vector loads have unusual alignment, element and lane semantics, while multiply results interact with the 48-bit accumulator. A tiny exhaustive physical-HIL ROM that checks all 256 packed byte values, every relevant address alignment and selected vector element should precede performance work.

**The RSP 48-bit accumulator as an exact tensor primitive.** RSP multiply/accumulate operations do not merely yield 16-bit vectors. They operate through a substantially wider accumulator, with `VSAR` exposing accumulator slices and vector carry/control state available for multiword work. citeturn10search0 Tensor64 can exploit this to preserve exact dot-product state across several packed subtiles, implement fixed-point scale epilogues in situ, and use `VADDC`/carry propagation rather than accidentally invoking saturating arithmetic.

This matters because low-bit inference frequently wants an arithmetic contract like:

\[
\text{int4/int8 products}
\rightarrow \text{wide exact sum}
\rightarrow \text{one controlled requantization}
\]

not repeated narrowing. Keeping that entire middle portion in the RSP accumulator eliminates both numerical ambiguity and CPU/RSP handoff traffic.

**RSP reciprocal and reciprocal-square-root hardware.** The RSP ISA contains reciprocal and reciprocal-square-root families (`VRCP*` and `VRSQ*`) intended to support graphics mathematics. citeturn10search0 They are not conventional eight-lane IEEE operations; they have peculiar lane and high/low input semantics. That actually makes them rather appealing for operations requiring **one normalization scalar per vector**, such as RMSNorm:

\[
y_i = x_i \cdot \frac{1}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}
\]

A candidate kernel can reduce eight lanes into a wide sum, derive a fixed-point mean, obtain an approximate reciprocal square root, optionally apply one correction step, and scale several vectors without calling CPU `sqrtf`/division. Softmax normalization likewise needs only one reciprocal of the accumulated exponential sum.

The potential win is therefore not “eight rsqrts per cycle”; it is **removing CPU floating-point scalar functions and synchronization from an otherwise RSP-resident stage**. Numerical characterization is mandatory: enumerate representative accumulator magnitudes and compare the exact resulting Q-format error against the model-quality tolerance.

**SP DMA count/skip.** The official RSP guide says DMA `length` gives bytes per line, `count` gives line count, and `skip` specifies the gap between source lines. citeturn10search0 That makes SP DMA a tiny 2-D gather engine.

Suppose a KV representation contains one 64-byte head every 256 bytes:

```text
RDRAM
head0: [64 useful][192 other]
head1: [64 useful][192 other]
head2: [64 useful][192 other]
head3: [64 useful][192 other]
          │
          └── SP DMA: length=64, count=4, skip=192
                         ↓
DMEM: [head0][head1][head2][head3]
```

One register-programming sequence can potentially replace repeated DMA setup/command logic. Other Tensor64 uses include matrix subtiles, scale/zero-point sidebands, MoE records, interleaved K/V structures and strided recurrent state.

The implementation should begin below RSPQ as an isolated raw-SP microbenchmark so wrapper overhead and semantics are visible. The main constraints are DMEM capacity, address/alignment rules, DMA completion ordering and making sure the source layout was not optimized for PI at the expense of SP.

**TLB-controlled cache coloring.** The VR4300’s TLB supports explicit mappings and several page sizes, while its direct-mapped D-cache is virtually indexed and physically tagged. citeturn5view6turn5view2 The standard N64 software model largely lives in direct-mapped KSEG0/KSEG1 space; N64brew likewise documents the machine’s segmented virtual-memory map. citeturn10search2

A deliberately mapped hot arena could choose virtual addresses so two independently hot physical buffers do not hammer the same D-cache indices. With an 8 KiB direct-mapped cache and 4 KiB base pages, the obvious experiment is effectively one virtual “color” bit for selected pages.

Potential Tensor64 target:

```text
ordinary layout
 activation A ─┐
 LUT / scales ──┼──> same D-cache indices -> conflict churn
 descriptor B ──┘

colored TLB aliases
 activation A ─────> index half A
 LUT / scales ─────> index half B
```

This is definitely in “okay, that is delightfully cursed” territory. Risks include synonyms, stale aliases, TLB exceptions, interrupt/runtime assumptions and debugger surprises. A controlled 4–16 KiB conflict benchmark should prove an improvement before model code ever sees it.

**VI blanking and scanout scheduling.** VI continuously obtains framebuffer data from RDRAM as part of display generation; it is not free scenery. citeturn10search1 Tensor64’s latest memory-probe work already makes VI-off comparison possible.

Three operating modes deserve physical measurement: normal interactive scanout; static low-cost framebuffer/low refresh-update mode; and fully blanked headless compute. If blanking materially improves RSP/SP/RDRAM phases, interactive Tensor64 could render only at token or multi-token boundaries rather than compete continuously for memory throughout a decode step.

The obvious side effect is the display. Therefore this is a fantastic **headless benchmark/maximum-throughput mode**, and only conditionally useful for a public interactive demo.

**PI profiles as workload-specific operating points.** Tensor64 already has unusually sophisticated PI timing work, including direct register programming, qualification and watchdog/recovery infrastructure. The right next esoteric extension is not a blindly “faster” global PI setting but a **profile classifier**: large sequential model slab, tiny metadata request and unusual cartridge/SD state do not necessarily have the same safe optimum.

A startup qualification phase can validate checksums at candidate profiles and retain a boot-safe fallback. The runtime then changes profiles only at quiescent PI boundaries. This is already close to Tensor64’s existing philosophy; the main engineering task is to prove that transition overhead and additional state complexity buy enough wall time.

**RDRAM topology-aware allocation.** Tensor64’s recent geometry work directly interrogates memory behavior rather than treating 8 MiB as a featureless byte array. Combining that with co-design opens an unusual possibility: place PI destination rings, RSP inputs/outputs, CPU-hot scratch and VI buffers according to **measured conflict/interference**, not allocator convenience.

That does not require knowing Nintendo’s internal bank arbitration formula perfectly. The co-design model can use empirical equivalence classes: layouts A/B/C, each with measured SP+PI+CPU contention, and choose the one with best composed latency. This is much safer than hard-coding a supposed RDRAM bank equation learned from an emulator.

**RDP combiner abuse.** Nintendo’s color combiner genuinely implements `(A-B)*C+D`, with selectable texture/constant/intermediate inputs; two cycles can perform two such interpolations. citeturn11view1turn12view1 The manual also exposes color-conversion coefficients and texture paths. citeturn12view0

A proof-of-concept could encode an array as an I8/IA8 texture, rasterize a texture rectangle into an offscreen buffer, and use the combiner for a low-precision affine operation or lookup-like transform. Interesting candidates include fixed scale+bias, clamp-ish activation approximations, stochastic/dither experiments, or a quantized table stage.

But the RDP is constrained to pixel-oriented numeric formats and consumes the same memory system Tensor64 cares about. A compute operation that is “free” in the combiner but requires texture upload, command synchronization and framebuffer readback can still be a giant loss. This belongs after the CPU/RSP/DMA experiments.

## The 64-bit MIPS question

The clean architectural answer is: **yes, the N64 CPU has real 64-bit integer instructions; no, it is not MIPS IV; and no, “64-bit” does not imply a 64-bit N64 memory bus.**

The R4300 specification states that its GPRs are 64 bits, that it is compatible through MIPS III, and that it supports doubleword data. The R4300i documentation simultaneously describes a 64-bit execution unit and a 32-bit external system interface. citeturn4view0turn4view1

### Relevant MIPS III operations

For Tensor64, the useful categories are:

| Category | Relevant instructions | Tensor64 relevance |
|---|---|---|
| Doubleword arithmetic | `DADD`, `DADDU`, `DSUB`, `DSUBU`, `DADDI`, `DADDIU` | Wide counters, offsets and exact intermediate arithmetic; little value where int32 is already proven sufficient. |
| Doubleword shifts | `DSLL`, `DSRL`, `DSRA`, variable forms, and `*32` forms | Packed metadata, bit-field extraction and two-word operations in one GPR. |
| Wide multiply/divide | `DMULT`, `DMULTU`, `DDIV`, `DDIVU` | Exact wide scalar math, but relatively expensive. |
| Aligned memory | `LD`, `SD` | **Most promising CPU-side 64-bit feature:** fewer instructions for aligned cache-hot copies/clears and packed records. |
| Unaligned doubleword | `LDL`/`LDR`, `SDL`/`SDR` | Correct unaligned doubleword access; generally not a performance strategy. The architecture explicitly supports these operations. citeturn4view0turn7search1 |
| Atomic doubleword | `LLD`, `SCD` | Potential CPU/interrupt lock-free structures; not a DMA-coherence mechanism. |
| Coprocessor doubleword moves | `DMFC0`/`DMTC0`, `DMFC1`/`DMTC1` class | Low-level control and moving complete FP register values. |
| Double-precision FPU | MIPS III double-precision FP arithmetic | Useful when precision genuinely requires it; generally unattractive for inference throughput. |

The practical hot-path winner here is overwhelmingly **`LD`/`SD`**.

Consider an eight-byte copy. A conventional word loop needs at least:

```asm
    lw      t0, 0(a0)
    lw      t1, 4(a0)
    sw      t0, 0(a1)
    sw      t1, 4(a1)
```

The MIPS III version is:

```asm
    .set    mips3
    ld      t0, 0(a0)
    sd      t0, 0(a1)
```

That cuts the data-movement instruction count in half. The internal register/cache datapath is 64-bit, so cache-resident workloads can genuinely benefit; but once misses or uncached accesses dominate, the 32-bit external interface becomes the limiter. citeturn4view1

For a loop including address increments and a branch, an illustrative instruction-count model is:

| Eight bytes moved | Load/store instructions | Typical loop overhead | Approx. total |
|---|---:|---:|---:|
| Two `LW` + two `SW` | 4 | ~3 | ~7 |
| One `LD` + one `SD` | 2 | ~3 | ~5 |
| Heavily unrolled `LD`/`SD` | 2 per 8 B | amortized | approaches 2 per 8 B |

So the realistic upside is **not 2× wall-clock speed**. It is roughly a 29% reduction in this simple loop’s issued instructions, potentially greater in highly unrolled clear/copy code. My engineering estimate is **0–25% wall-time improvement** on genuinely CPU-issue/cache-hot bulk manipulation, near zero on externally bandwidth-bound RDRAM or PI traffic, and occasionally higher for very small loops where instruction/control overhead dominates. That estimate is an inference from the documented datapaths and instruction count, not a measured Tensor64 result. citeturn4view0turn4view1

`SD` becomes especially attractive when combined with CDE:

```asm
    # Allocate/initialize one 16-byte transient cache line:
    cache   0x0d, 0(a0)
    sd      t0, 0(a0)
    sd      t1, 8(a0)
```

That potentially substitutes **two doubleword stores and no line refill** for four `SW`s plus normal allocation/fill behavior. This is one of the few places where the 64-bit CPU feature and an exotic cache feature reinforce each other rather than merely compete.

### Arithmetic latency argues against indiscriminate widening

The official R4300 timing table gives approximately:

```text
Integer multiply/divide operation latency

MULT     █████                                                    5
DMULT    ████████                                                 8

DIV      █████████████████████████████████████                    37
DDIV     █████████████████████████████████████████████████████████████████████ 69
          cycles →
```

Those are architectural execution latencies, not an end-to-end Tensor64 kernel benchmark. citeturn5view4

For Tensor64 this means:

- A dot product whose worst-case sum provably fits `int32_t` should generally stay 32-bit.
- A 64-bit scalar accumulation is valuable where it eliminates overflow guards or supports an oracle/reference contract, but not because it is inherently faster.
- `DMULT`/`DDIV` should be avoided in inner tensor loops absent a specific precision requirement.
- A 64-bit GPR can still be useful as a **packing container** for eight bytes even without doing 64-bit multiplication.

### Addressing provides almost no Tensor64 benefit

The architecture can represent wider virtual addresses, but the relevant N64 physical system is 32-bit and Tensor64’s practical RDRAM/cartridge working sets are tiny compared with a 4 GiB physical space. The R4300 specification explicitly separates its virtual/TLB capabilities from its 32-bit physical interface. citeturn5view5turn4view1

So 64-bit pointers would mostly:

- increase metadata size,
- consume additional arithmetic where 32-bit offsets suffice,
- and provide no new useful physical memory to Tensor64.

Use 32-bit offsets/physical addresses for model/layout structures unless a specific ABI says otherwise.

### Atomicity is easy to misinterpret

`LLD`/`SCD` can supply 64-bit CPU load-linked/store-conditional semantics, but they do not make a CPU cache line coherent with PI or RSP DMA. The R4300 documentation explicitly notes that external agents cannot inspect/manipulate the CPU cache for coherence, while the external interface is 32 bits wide. citeturn5view2turn4view1

Thus:

**Good candidate:** an ISR/main-thread queue head whose 64-bit value must be updated conditionally.

**Bad candidate:** “atomically publish this 64-bit tensor descriptor to the RSP.” For that, explicit cache writeback, DMA ordering and command synchronization are still required.

## Prioritized implementation roadmap

The table below ranks features by **expected Tensor64 value after accounting for current repository state**, rather than by how weird or historically obscure they are.

| Feature | Subsystem | Description | Potential Benefit for Tensor64 | Implementation Complexity | Risk Level | References |
|---|---|---|---|---|---|---|
| **CDE cache scratch + dirty discard** | CPU / cache | Explicitly create a dirty D-cache line without fetching old contents; fully overwrite it; optionally invalidate dead transient lines without writeback. | **High.** Removes read-for-ownership traffic for ephemeral scratch/descriptor initialization; composes beautifully with two `SD`s per 16-B line. | Low–Medium | Medium: partial-line use or DMA sharing causes correctness bugs. | R4300 cache states/operations. citeturn5view0turn5view2 |
| **SP DMA `count/skip` tensor gather** | RSP / SP DMA | Hardware multi-line transfer with programmable line length, number of lines and inter-line skip. | **High.** Fewer DMA programming/command steps for tiled matrices, KV heads, metadata and scale sidebands. | Medium | Medium: alignment/DMEM geometry and completion semantics. | Official RSP guide. citeturn10search0 |
| **Packed `LUV`/vector-load-native INT4 layout** | RSP | Arrange packed weights so obscure vector-load lane transformations participate directly in decompression/algebra. | **High upside.** Could reduce scalar unpack overhead, currently a major low-bit concern; Tensor64 already has an active SOL7-class implementation direction. | High | Medium–High: exact lane/alignment and accumulator behavior are subtle. | Official RSP packed-load/vector ISA. citeturn10search0 |
| **48-bit RSP accumulator + explicit carry** | RSP | Retain wide dot products across tile operations using MAC accumulator, `VSAR`, VCO/`VADDC` rather than repeated narrow/clamped results. | **High.** More arithmetic stays RSP-resident; exact fixed-point GEMV/epilogue and fewer CPU reduction boundaries. | Medium–High | Medium: overflow and saturating-vs-modular semantics must be proved. | RSP ISA/programming guide. citeturn10search0 |
| **VRCP/VRSQ normalization kernel** | RSP | Use reciprocal/reciprocal-square-root unit for one scalar normalization coefficient per vector/reduction. | **Medium–High.** Possible RSP-resident RMSNorm and softmax normalization, avoiding CPU FP divide/sqrt boundaries. | Medium | Medium–High numerically. | RSP ISA/programming guide. citeturn10search0 |
| **64-bit `LD`/`SD` hot paths** | CPU | Move eight aligned bytes per instruction through 64-bit GPR/cache datapaths. | **Medium.** Lower instruction issue cost for cache-hot copy, zeroing, hashes, tokenizer/descriptor tables and packed metadata; little external-bandwidth gain. | Low | Low | 64-bit GPR/data types; 32-bit external bus. citeturn4view0turn4view1 |
| **VI-off / coarse scanout scheduling** | VI / RDRAM | Blank or reduce active display work around compute-heavy windows; update visual output at coarser boundaries. | **Medium, potentially high in headless mode.** Frees whatever RDRAM service physical measurement attributes to VI. | Low–Medium | Low for headless, medium for interactive UX/timing. | N64 system/VI documentation. citeturn10search1 |
| **TLB cache coloring** | CPU / MMU / cache | Map selected physical pages at virtual indices chosen to avoid direct-mapped D-cache conflicts. | **Medium for pathological hot conflicts**, negligible otherwise. Could protect activation/LUT/descriptor working sets. | High | High: synonyms, exceptions, tooling and coherence. | 32-entry multi-page-size TLB; virtually indexed cache. citeturn5view6turn5view2turn10search2 |
| **Topology-aware RDRAM arena** | RDRAM / RI | Allocate concurrent CPU/SP/PI/VI regions according to measured physical conflict classes rather than contiguous convenience. | **Medium.** Could reduce contention without changing algorithms; naturally fits Tensor64’s calibrated scheduler. | Medium | Medium: console/revision dependence. | Tensor64 physical-data authority model; N64 memory architecture. fileciteturn18file0L2-L2 |
| **Adaptive PI operating profiles** | PI / cartridge | Extend existing timing qualification so transfer classes can use separately validated PI timing tuples. | **Medium.** Builds on machinery Tensor64 already has rather than creating another subsystem. | Medium | High if qualification is weak: hangs/corruption are possible. | Tensor64 telemetry/calibration architecture. fileciteturn18file0L2-L2 |
| **RDP combiner tensor micro-engine** | RDP | Encode data as textures/pixels and use `(A-B)*C+D`, two-cycle chaining, constants and texture paths for low-precision affine/LUT-like work. | **Speculative Medium.** Could offload an elementwise stage while CPU/RSP do other work; setup/RDRAM costs may overwhelm it. | High | Medium–High | Official programmable CC equation and custom modes. citeturn11view1turn12view0turn12view1 |

The top four have an especially useful common property: **they do not require changing the model architecture first.** They optimize movement or exact low-bit arithmetic around the tensor representations Tensor64 is already studying. That makes them unusually clean co-design experiments.

A concrete first implementation wave would be:

**Cache scratch probe.** Add tiny MIPS III assembly helpers—`t64_cache_cde_line`, `t64_cache_discard_line`, and a 64-bit line initializer—behind an experiment flag. Benchmark 16 B through 32 KiB versus ordinary cached `memset`, ordinary stores and uncached stores. Test full-line initialization, writeback-to-RSP handoff and intentionally poisoned old RDRAM contents.

**SP 2-D DMA probe.** Construct strided records matching real Tensor64 layouts and compare `count/skip` against N independent DMA operations with exactly equal useful bytes. Time command setup separately from SP completion and the composed RSP kernel.

**RSP arithmetic conformance ROM.** Before any more ambitious packed kernel, exhaustively validate `LUV` lane interpretation, `VMUDL` extraction, multi-MAC accumulator state, `VSAR`, VCO carry and the chosen `VRCP/VRSQ` sequences against an independent host 64-bit oracle.

**CPU64 probe.** Compile hand-written MIPS III `LD`/`SD` loops and compare them to GCC-generated word loops over L1-hot, cold cached and KSEG1/uncached buffers. Use disassembly as part of the test artifact so a compiler change cannot silently turn the experiment into something else.

No compiler replacement should be necessary for these. The existing MIPS toolchain targets the architecture; the assembly files should use explicit MIPS III ISA directives where needed. RSP features require microcode changes, not a new C compiler. TLB experiments require a low-level CP0/TLB support layer and exception discipline. RDP experimentation requires a separate command/backend path but can initially use existing RDP/libdragon abstractions rather than modifying the compiler.

## Testing strategy, risks, and limitations

Tensor64 already has exactly the right evidence philosophy for this work: **operator microbench → composed workload → physical console**, preserving timing scopes rather than adding components that may overlap. The co-design stack explicitly keeps PI service time, exposed CPU waiting, RSP intervals and wall time distinct. fileciteturn18file0L2-L2

For each candidate, I would use the same four gates.

**Correctness gate.** Poison all source/destination/scratch memory, surround buffers with canaries and compare against an independent host or CPU `int64` oracle. Cache tricks additionally need cached/uncached alias checks. RSP tests need extreme positive/negative operands and values deliberately near accumulator/requantization boundaries.

**Isolation gate.** Measure the primitive with matched bytes, geometry and command segmentation. Never compare “one clever SP gather” to a control that includes unrelated setup work. For 64-bit CPU operations, preserve generated disassembly. For RDP tests, include texture upload, synchronization and output availability in the complete-path number.

**Contention gate.** Repeat promising candidates under at least: CPU-only background, SP/RSP load, PI transfer and normal VI scanout. Then compare with Tensor64’s scheduler/resource model; a primitive that wins alone but destroys PI/RSP overlap is not a Tensor64 win.

**Physical gate.** Ares remains useful for functional ISA testing but not for the performance decision. That distinction is explicitly part of the project’s current policy. fileciteturn17file0L2-L2 Use paired/repeated real-console captures, preserving ROM/kernel/layout/profile IDs, raw timing evidence and checksums.

The most dangerous candidates are TLB aliases, dirty-line discard and PI timing changes because a mistake can produce **plausible but stale data** rather than a clean crash. They should therefore fail closed: alignment and ownership assertions in debug builds, explicit coherency-state transitions, persistent error records and a known-safe recovery profile.

The RDP experiment has the opposite risk: it is likely to be correct but strategically useless. Its go/no-go criterion should be severe. A standalone affine benchmark is not enough; it should survive comparison at the full boundary:

```text
CPU/RSP source
   ↓
format / texture staging
   ↓
RDP command + execution
   ↓
RDRAM output completion
   ↓
consumer can actually use result
```

Only that wall interval matters.

Finally, a few attractive-sounding ideas should be deprioritized unless new evidence changes the machine balance:

- **64-bit addressing** does not solve a Tensor64 capacity problem because the machine’s physical interface remains 32-bit. citeturn4view1
- **`DMULT`/`DDIV` everywhere** is actively unattractive given their documented higher latencies. citeturn5view4
- **`LLD`/`SCD` for DMA synchronization** does not solve cache coherence; DMA agents do not snoop the VR4300 D-cache. citeturn5view2
- **Unaligned `LDL`/`LDR` tricks** are useful for correctness and special pack parsers, not something to design a high-throughput tensor layout around. citeturn4view0turn7search1
- **CIC/IPL state tricks** are much more compelling for HIL recovery, boot attribution and development turnaround than for token throughput.

The one substantive research limitation is that I found source-backed architectural support for all of the ranked mechanisms, but several of the newest Tensor64 experiments—especially the current SOL7 packed-load source and RDRAM-geometry/VI probe—are newer than the repository’s high-level status prose. I therefore treat those as **present experimental implementations, not proven performance results**. That is the conservative interpretation consistent with Tensor64’s own evidence rules. fileciteturn17file0L2-L2

The practical takeaway is pretty crisp: **Tensor64 should spend its next “weird hardware” budget making cache allocation, SP movement and RSP operand formats look like tensor primitives.** The VR4300’s 64-bit instructions are useful mainly as a supporting optimization—especially `LD`/`SD`—while the RDP and TLB are fascinating second-wave experiments. The N64 already gives Tensor64 enough strange machinery; the highest-value move now is making those pieces cooperate without moving or converting the same bytes twice.