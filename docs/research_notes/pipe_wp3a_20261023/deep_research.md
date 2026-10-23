# WP3a deep research: VR4300 CPU softmax scheduling (`asoft`)

**Research date:** 2026-10-23 PDT
**Primary lane:** C — Co-design & Validation
**Evidence labels:** **REPORTED** = a named primary source says this; **ANALYTIC** = arithmetic or source derivation here; **HYPOTHESIS** = a recommendation or causal explanation awaiting a discriminating check. **MEASURED-PHYS** is reserved for the existing console stage measurement.
**Scope:** the successful CPU softmax path in the exact fv3_r1 `attention()` image and its relation to the measured token-3 `asoft` span. This report does not alter decoder code or claim new physical timing.

## Executive findings

- **REPORTED — the captured softmax code preserves an explicit FP operation order.** The source performs a sequential score/max scan, then `sc[t] = e_expf(sc[t] - mxs)` and sequential sum, then normalization and an `lrintf` quantization path. The pinned build flags include `-fno-fast-math -ffp-contract=off`. Source locators: `e2e_core.c:240–263`, `t64_kernels.h:101–119`, captured `Makefile:55,58`, and `inventory.md`.
- **REPORTED — the exact compiler is GCC 16.2.0, and its binary hash matches the fv3_r1 manifest.** The compiler's default target is `-march=vr4300 -mtune=vr4300`; `-O2` enables `-fschedule-insns` and `-fschedule-insns2`. The captured build recipe records `-O2` and the FP flags. The manifest does not include every expanded per-file compile command, so an unrecorded per-file override is not disproved; the captured source/build evidence and matching toolchain strongly support the default target path. Source locators: capture `manifest.json`, `heldout_x5_v6/Makefile:55–58`, the exact compiler binary SHA-256 below, and recorded `-Q` output summarized in the search log.
- **REPORTED — GCC has a VR4300 pipeline description.** GCC 16.2.0 `gcc/config/mips/4300.md` models 2-cycle loads/transfers, FADD 3, FMUL.S 5, FDIV.S 29 and resource reservations. This corrects the prior broad upstream-scan claim that no VR4300 model existed. It is a compiler scheduling model, not a calibrated physical cycle predictor. The file does not encode the manual's operand-dependent FPU shortening, cache service, `lrintf`, `memset`, stage hooks, DMA, or observed token path.
- **ANALYTIC — GCC's model and the vendor manual are not interchangeable.** The NEC/MIPS manual gives `LWC1`/`LDC1` 2/1 depending on immediate load-use, integer dependent use stalls, and says a dependent FPU consumer adds one PClock to the listed operation execution time. GCC's VR4300 table assigns fixed reservations, e.g. load/transfer 2 and FADD 3. The source confirms that these are choices in the scheduler description; it does not prove how this binary's static schedule maps to physical completion time. A small schedule replay against actual emitted instructions is needed before attributing a stall to either model.
- **ANALYTIC — 44.18048 ms is an FPU-latency sum for one stated full-context regular-FP scenario, not a stage-time explanation.** Dividing this number by the **MEASURED-PHYS 82.043 ms** stage span produces **ANALYTIC 53.85%**, but this ratio is not the fraction of measured time explained. It is not a cycle-accurate schedule, lower bound, upper bound, or residual split. Exact token context position, FP branch paths, operation overlap, function-call cost, memory/cache service, `sync_out`, and instrumentation remain unresolved. The project should stop describing that ratio as explained stage time.
- **REPORTED — 2025–2026 work expanded GPU-specific scheduling and softmax implementation techniques, not the VR4300 path.** LLVM's May 2025 MIPS scheduling-model reland is for i6400/i6500; the two CPU names share the i6400 TableGen model. The March 2026 FlashAttention-4 preprint targets Blackwell GPUs and uses CUDA/CuTe, tensor memory, asynchronous MMA, and a partly software-emulated exponential whose reported error is judged against BF16 use. These sources provide a research direction, not a legal exact-FP VR4300 transformation.

## Questions and answers

### Q1. What exact computation and execution domain does this result cover?

**REPORTED — source semantics.** `attention()` runs 8 heads. For each head it scans `n=min(pos+1,E_CTX)` score rows, accumulates exponentials in increasing `t`, normalizes in increasing `t`, then visits all `E_CTX=128` output-code slots and calls `lrintf` only on `t<n`. It finishes with `sync_out`. `t64_expf` clamps below `-86`, caps above `87`, applies `lrintf` range reduction, evaluates a fixed Horner sequence, and constructs a power-of-two scale. Locators: `benchmarks/n64/e2e_decoder_v1/e2e_core.c:240–263`; `benchmarks/n64/kernels/t64_kernels.h:100–119`; `inventory.md` source/FP sections.

**REPORTED — binary and build.** The inventory uses the fv3_r1 ELF/ROM, not a substitute rebuild. ELF SHA-256 `8f292f30fb516eb9de8b916a09cffdb60159645607fd356fb3dfe4f794b12b2f`; ROM SHA-256 `7bbe398a7add1fc35c4b02d46881226b5445a30b27447383d6d54a6b6b8c1b9e`. The exact compiler binary has SHA-256 `4e4484a914ef10bd9ef9bddf86537a337495b71df9fee1e65ffca485b115011c`, matching `manifest.json`; it reports GCC 16.2.0. Locators: capture `manifest.json`; `inventory.md` binary table; `fv3_r1_attention.objdump.txt`.

**ANALYTIC — repeated work.** The manifest and `e_step()` loop establish 5 groups × 2 layers/group × 2 passes/group = 20 attention calls per decoded token, and 160 head calls. At the full-context ceiling, 20 × 8 × 128 = 20,480 active rows. These are build/source products; the measured token-3 `pos`/`n` is **UNKNOWN**. Locators: `inventory.md`, `inventory.json`, public `e2e_core.h:18` and `e2e_core.c:274+`.

### Q2. Which latency claims are supported by the VR4300 primary source?

**REPORTED — documented execution figures.** NEC/MIPS *VR4300, VR4305, VR4310 64-Bit Microprocessor User's Manual*, U10504EJ7V0UMJ1, 7th ed. (Aug. 2000), §7.5.6, pp. 230–233: `LWC1`/`LDC1` have a 2/1 table entry with a one-cycle interlock only when the load result is used in the load-delay slot; `SWC1` is 1; single-precision `ADD.S`/`SUB.S` are 3, `MUL.S` 5, `DIV.S` 29, `C.cond.S` 1 and `CVT.S.W` 5. A dependent FPU consumer adds one PClock. The manual says multiply and add do not overlap. It also describes data-dependent short completion for certain exceptional, zero, infinity, and power-of-two operands; the current token's operands are not exposed by the capture manifest, so these paths remain **UNKNOWN**. Locators: printed pp. 230–233; private extraction provenance in `/Volumes/NVM/n64-research/n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md`. Manual bytes and text stay private because redistribution rights are unresolved.

**REPORTED — integer load delay.** The same manual §3.2.1, printed p. 61, and §4.6.5, p. 109, describe a one-PClock immediate load-use interlock. The inventory marks the observed `LW→BEQZ/BEQZL` boundary pairs accordingly. This is a CPU instruction dependency fact, not a cache-hit guarantee.

**ANALYTIC — limits of the 44.18048 ms calculation.** The arithmetic uses 20,480 active rows and 160 head-scale chains at `ANALYTIC 93.75 MHz`. Its component table is retained in `ideal_cycles.md`; its accounting is a sum of the cited FPU latencies/interlocks for one assumed regular path. It does not reproduce the integer issue schedule, dynamic branch counts, function bodies, or memory system. The arithmetic quotient 44.18048/82.043=53.85% is therefore only a ratio between two differently scoped quantities. The remaining 37.86252 ms is not assigned to any cause. Source locator: `ideal_cycles.md`, updated with this limitation.

### Q3. Is there already a VR4300 compiler scheduler, and should it replace Pipe?

**REPORTED — yes, GCC has one.** In the GCC 16.2.0 release source, `gcc/config/mips/mips-cpus.def` maps `"vr4300"` to `PROCESSOR_R4300`; `mips.md` includes `4300.md`; `4300.md` labels itself a VR4300 pipeline description and provides fixed `define_insn_reservation` entries. The captured compiler's `-Q -O2 --help=target` reports VR4300 as its default `-march` and `-mtune`; `-Q -O2 --help=optimizers` reports both scheduler passes enabled. Locators: source files linked in the source table; exact binary SHA above; verification transcript summarized in source log.

**ANALYTIC — useful comparison, incomplete predictor.** `4300.md` reserves the shared `imuldiv` unit for arithmetic latency and gives loads/transfers a fixed latency of 2. The vendor manual conditions LWC1/LDC1 delay on the immediate next consumer, and its FPU latency may shorten for particular operands. The GCC file also gives FADD 3, FMUL.S 5, FDIV.S 29 without visibly adding the manual's dependent-consumer PClock. Whether the GCC scheduler's latency convention plus its data-dependence rules covers that extra cycle must be checked by replaying specific dependence pairs. Treat the two models as different inputs; do not read the compiler reservation table as a physical bench result.

**HYPOTHESIS — Pipe still has a role.** Reuse GCC's exact emitted instruction stream and its target description as one comparison schedule, then add only those VR4300 mechanisms absent or coarsened in the GCC model. Validate individual causes (load-use, FPU dependency, branch/path, cache, synchronization) against controlled held-out target probes. This is a better first test than writing a second generic scheduler or assuming GCC's model is fully calibrated.

### Q4. Does the FPU scenario explain a known part of the 82.043 ms physical span?

**REPORTED — observed anchor.** The WP0 review records `MEASURED-PHYS 82.043 ms` for CPU `asoft` in fv3_r1 token 3 and says to treat it as a fixed target, not a tuning fit. Locator: `docs/research_notes/2026-10-22_pipe_wp0_v2_review.md:16–20,35`.

**ANALYTIC — not yet attributable.** The 44.18048 ms sum is a useful scale comparison but cannot be credited as 53.85% of observed wall time. Exact context length, exp clamps and branch frequencies, whether specific values trigger manual early completion, all `lrintf` bodies/calls, `memset`, stage hooks, timing reads, `sync_out`, cache state, and instruction issue/operation overlap have not been apportioned. Consequently the actual share attributable to FPU execution is **UNKNOWN**.

**REPORTED — scope discipline.** The reviewed WP0 document specifically rejects speculative “ideal cycles” and residual/headroom assignments and warns that CPU wait spans are not independent RSP execution measurements. Do not subtract nearby stages or waits to close the `asoft` gap. Locator: `2026-10-22_pipe_wp0_v2_review.md:22,28–35`.

### Q5. What changed in 2025–2026 that matters here?

**REPORTED — compiler models.** The inspected GCC VR4300 pipeline-description file in the 16.2.0 release still has the same fixed-load and FPU reservation structure shown in this report. The GitHub path-history query for `gcc/config/mips/4300.md` since 2025-01-01 returned only commits titled “Update copyright years” dated 2025-01-02 and 2026-01-02; comparison of the 2026 commit's raw file with the 16.2.0-tagged raw file showed only the copyright-year line differed. This is not evidence of a new VR4300 pipeline model in 2025–2026.

**REPORTED — LLVM MIPS support did change, for newer cores.** The 2025-05-04 LLVM reland added an `MipsScheduleI6400.td` model and `llvm-mca` checks. Current `Mips.td` maps both i6400 and i6500 to that model. The model declares 2-wide dispatch, three-cycle loads, multiple independent resources and `CompleteModel=0`; it is for MIPS64r6 i6400/i6500, not the N64's VR4300. Locator: LLVM commit `c22bc215ac9496ee5f6e55ba0b0904dc825c6f56`; `MipsScheduleI6400.td`; `Mips.td:312–313`.

**REPORTED — 2025 GPU attention programming models.** The 2025 MLSys FlexAttention paper presents a GPU attention-kernel programming model for flexible score/mask variants and provides H100/A100 artifact instructions. It reduces programming friction for GPU kernels; it does not describe a VR4300 CPU scheduler. Locator: paper §7 and artifact appendix B, pp. 10–15; hardware dependencies at §B.3.2.

**REPORTED — 2026 GPU algorithm/kernel co-design.** The 2026-03-05 FlashAttention-4 arXiv paper targets NVIDIA Blackwell. It describes asynchronous tensor-core/MMA pipelines, tensor memory and a partial software polynomial `2^x` approximation using GPU FMA units; it reports a degree-3 FP32 max relative error of 8.77e-5 versus FP64 and evaluates use after BF16 rounding. It preserves its paper's attention algorithmic objective, but those approximate-precision error results do not establish bitwise binary32 equivalence for this decoder. The N64 build explicitly disables contraction, the VR4300 lacks the paper's Blackwell asynchronous units, and this decoder's exact operation order is a constraint. Locator: paper §§2.2, 3.1.2–3.1.3 and Table 2, especially lines 179–219 in the HTML body.

**REPORTED — 2024 GPU baseline.** FlashAttention-3's NeurIPS 2024 paper introduced Hopper-specific warp specialization, asynchronous TMA/WGMMA overlap and FP8 support. This remains useful evidence that the right schedule depends on target resources, but its producer-consumer asynchronous GPU mechanism is not available in this single-issue CPU path. Locator: paper pp. 1–3 and §3, pp. 3–7.

**ANALYTIC — conclusion on the period.** The review found modern activity in GPU kernel DSLs and GPU-specific schedule models, and a maintained GCC compiler with a VR4300 target model. It found no 2025–2026 evidence that the N64 CPU itself, its manual latencies, or this model's physical timing was newly characterized. That gap still requires target measurements.

## Ranked recommendations

1. **HYPOTHESIS — resolve actual dynamic workload before refining a cycle total.** Bind token-3 `pos`, therefore `n`, and record the per-head clamp/branch decisions plus counts of `lrintf` call sites. Use a digest-linked trace or a privacy-cleared derived count artifact. This can immediately replace the full-context assumption and will shrink the largest path-count uncertainty. No console rerun is needed if the existing private capture already preserves the state.
2. **HYPOTHESIS — make GCC 16.2's VR4300 schedule the baseline comparison.** Confirm the expanded compiler command for this ELF (manifest already pins compiler hash, build recipe and flags); replay the captured emitted assembly with the GCC `4300.md` resource/dependency costs and separately with NEC-manual latencies. Report cycle differences by dependence pair, not just a total. This tests the useful compiler model already present and may identify which extra Pipe features are justified.
3. **HYPOTHESIS — validate one mechanism at a time on physical hardware.** After static schedule predictions are frozen, use small no-library probe loops for integer load-use, LWC1 dependency distance, dependent ADD/MUL/DIV chains, and relevant cache states. Measure against a calibrated clock on the identified console and repeat under a held-out sequence. Keep those mechanism probes distinct from the 82.043-ms integrated stage; no physical run was performed for this report.
4. **HYPOTHESIS — measure opaque call and instrumentation costs separately.** Resolve `lrintf`, `memset`, TICK start/end, stage hook and `sync_out` call bodies/paths. Count dynamic calls from the trace and measure isolated costs only after accounting for cache warm/cold state. Keep all such terms symbolic until measured.
5. **HYPOTHESIS — evaluate a rewrite only after a legal assembly opportunity is found.** First prove dependency and flag legality, compare numerical outputs over boundary and adversarial values, and preserve the `-fno-fast-math -ffp-contract=off` contract. A source-level rewrite without a measured instruction schedule is not yet a performance recommendation.

## What not to do

- **ANALYTIC — do not label 53.85% as “explained”.** It is only 44.18048 ms divided by 82.043 ms; it is not an attribution of wall-time causes.
- **ANALYTIC — do not treat GCC's reservation counts, LLVM's i6400 model, the R4000 manual, Ares, host timing, or the 2024/2025/2026 GPU papers as physical VR4300 timing evidence.** Each source models a different target or evidence layer.
- **HYPOTHESIS — do not import FlashAttention-4 polynomial `exp2`, conditional rescaling, FMA, tensor memory or asynchronous kernel scheduling into this code by analogy.** Its numerical contract and hardware resources differ. The current decoder's `lrintf`, FP32 rounding and clamp/order behavior are observable contract points.
- **HYPOTHESIS — do not reassociate the running sum or Horner recurrence, swap the reduction order, enable fast-math/FMA, or replace rounding with truncation while claiming exact behavior.** The current task authorizes no decoder transformation.
- **ANALYTIC — do not assign the arithmetic difference to cache stalls, PI/DMA, `sync_out`, hooks, or CPU contention.** Those effects remain **UNKNOWN** in this stage.
- **REPORTED — do not revive the prior WP0 numerical ranking or fit to the single anchor.** The WP0 review explicitly rejected speculative cycle constants and residual attribution.

## Open questions

- **UNKNOWN:** What was token 3's exact softmax context position `pos` and `n` in fv3_r1?
- **UNKNOWN:** How many rows used the `t64_expf` lower clamp, upper clamp, or ordinary polynomial path? Were any individual FPU operands zero, infinite, power-of-two, or otherwise eligible for manual early completion?
- **UNKNOWN:** What exact `lrintf` implementation was linked, how many times did each `jalr` site execute, and what was its wall-cycle cost including caller/callee dependencies?
- **UNKNOWN:** What is the expanded per-file compile command, including any environment-provided `N64_CFLAGS` override? The compiler binary hash, default target report, and manifest flags are pinned, but the capture manifest preserves the `make` invocation rather than every expanded compiler command.
- **UNKNOWN:** Which of GCC's VR4300 scheduler reservations become actual bubbles or issue constraints on this generated loop, and where does its fixed `load=2` / FPU table diverge from manual-dependent latency behavior?
- **UNKNOWN:** What cache warm/cold conditions, `sync_out` action, data-cache service, timing hook, and tick-read costs contributed to the measured stage bracket?
- **UNKNOWN:** Do any CPU/RDRAM/PI/queue effects occur during this exact CPU stage? No stage-specific attribution was measured.
- **UNKNOWN:** Does an exact-FP-preserving reordering reduce the physical `asoft` wall span after accounting for actual token-3 inputs and cache effects? No candidate rewrite or physical A/B test was made.

## Source table

All claims below are explicitly scoped to the locator shown. Vendor manuals and searchable extracts with unresolved rights stay in the private corpus. Code implementation sources establish what the code/model says, not what the physical console did.

| ID | Primary source and revision | Locator used | Evidence role and limit |
|---|---|---|---|
| P1 | NEC/MIPS, *VR4300, VR4305, VR4310 64-Bit Microprocessor User's Manual*, U10504EJ7V0UMJ1, 7th ed. (2000), private exact PDF SHA-256 `b7c1900f1707a4b238ebd82af1669e9628e4df4875ceabfa012a9d95b4716b75` | §3.2.1 p. 61; §4.6.5 p. 109; §7.5.6 pp. 230–233 | Vendor-family design **REPORTED**; not console-specific physical timing. Provenance: [`VR430X_SOURCE_NOTES.md`](/Volumes/NVM/n64-research/n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md). |
| P2 | Tensor64 staged `e2e_core.c` and public [`e2e_core.c`](../../../benchmarks/n64/e2e_decoder_v1/e2e_core.c) | `attention()` 240–263; `e_step()` 274+ | Source-derived control/data semantics **REPORTED**; no timing claim. |
| P3 | Tensor64 [`t64_kernels.h`](../../../benchmarks/n64/kernels/t64_kernels.h) | `t64_expf()` 100–119 | Exponential source path and order **REPORTED**. |
| P4 | fv3_r1 capture `manifest.json` | `toolchain`, `build_command`, `build_flags`, `source_hashes`, ELF/ROM hashes | Exact asset identities and recorded build settings **REPORTED**; expanded compile command is not stored. |
| P5 | GCC 16.2.0, [`4300.md`](https://github.com/gcc-mirror/gcc/blob/releases/gcc-16.2.0/gcc/config/mips/4300.md) | all `r4300_*` reservations | Compiler scheduling model **REPORTED**, not calibrated physical timing. |
| P6 | GCC 16.2.0, [`mips-cpus.def`](https://github.com/gcc-mirror/gcc/blob/releases/gcc-16.2.0/gcc/config/mips/mips-cpus.def) | `vr4300` processor mapping | Target-name/processor mapping **REPORTED**. |
| P7 | GCC 16.2.0, [`mips.md`](https://github.com/gcc-mirror/gcc/blob/releases/gcc-16.2.0/gcc/config/mips/mips.md) | processor enum, pipeline includes | Backend mapping to target pipeline files **REPORTED**. |
| P8 | GCC 16.2.0, [`generic.md`](https://github.com/gcc-mirror/gcc/blob/releases/gcc-16.2.0/gcc/config/mips/generic.md) | fallback reservations | Generic fallback distinction **REPORTED**. |
| P9 | GCC 16.2.0, [`mips.cc`](https://github.com/gcc-mirror/gcc/blob/releases/gcc-16.2.0/gcc/config/mips/mips.cc) | processor cost table, memory/branch cost fields | Cost-model code **REPORTED**; not an execution-time measurement. |
| P10 | GCC internals, [Scheduling](https://gcc.gnu.org/onlinedocs/gccint/Scheduling.html) | scheduler cost/reorder hooks | Official scheduler interface **REPORTED**. |
| P11 | GCC internals, [Processor pipeline description](https://gcc.gnu.org/onlinedocs/gcc-9.5.0/gccint/Processor-pipeline-description.html) | DFA hazard recognizer and reservations | Scheduler-model semantics **REPORTED**; 9.5 documentation is not the capture's compiler source. |
| P12 | GCC, [Optimize Options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html) | `-O2`, scheduling options | Official optimizer-option reference **REPORTED**. |
| P13 | LLVM, [`TargetSchedule.td`](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/Target/TargetSchedule.td) | `SchedMachineModel`, latency/resources | TableGen schedule-model interface **REPORTED**. |
| P14 | LLVM MIPS, [`MipsScheduleGeneric.td`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/Mips/MipsScheduleGeneric.td) | generic MIPS model | Generic MIPS target distinction **REPORTED**; not VR4300 model. |
| P15 | LLVM MIPS, [`MipsInstrInfo.td`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/Mips/MipsInstrInfo.td) | instruction definitions | Opcode/model association context **REPORTED**. |
| P16 | LLVM MIPS, [`MipsSubtarget.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/Mips/MipsSubtarget.cpp) | subtarget selection | Target selection implementation **REPORTED**. |
| P17 | LLVM MIPS, [`Mips.td`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/Mips/Mips.td) | i6400/i6500 model binding, lines 312–313 | Newer MIPS model mapping **REPORTED**. |
| P18 | LLVM, [`MachineScheduler.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/MachineScheduler.cpp) | machine scheduler implementation | General scheduler implementation **REPORTED**. |
| P19 | LLVM, [`MCSchedule.h`](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/MC/MCSchedule.h) | scheduler machine-model structures | Model consumption interface **REPORTED**. |
| P20 | LLVM, [`llvm-mca` command guide](https://github.com/llvm/llvm-project/blob/main/llvm/docs/CommandGuide/llvm-mca.md) | instruction latency/scheduling-model description | Tool's stated model dependence **REPORTED**; not physical validation. |
| P21 | LLVM commit [`c22bc215`](https://github.com/llvm/llvm-project/commit/c22bc215ac9496ee5f6e55ba0b0904dc825c6f56) | May 2025 model reland diff | Primary change history for i6400/i6500; not VR4300. |
| P22 | LLVM MIPS, [`MipsScheduleI6400.td`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/Mips/MipsScheduleI6400.td) | issue width, load latency, resources, `CompleteModel` | Exact newer-core model **REPORTED**. |
| P23 | WG14, [C11 draft N1570](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1570.pdf) | §7.12.9.4, pp. 251–252; §7.12.2.2 | `lrintf` and FP contraction semantics **REPORTED**; a committee draft, not a target libm timing source. |
| P24 | MIPS, *R4000 Microprocessor User's Manual*, 2nd ed. (archival PDF) | Ch. 3 §3.1 p. 44; Ch. 6 pp. 185–187 | Earlier related-processor architecture context **REPORTED**; explicitly not used as VR4300 latency authority. |
| P25 | Shah et al., [FlashAttention-3](https://papers.neurips.cc/paper_files/paper/2024/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf), NeurIPS 2024 | §§1–3, pp. 1–7 | Primary GPU algorithm paper; hardware-specific transfer limit stated. |
| P26 | PyTorch et al., [FlexAttention (MLSys 2025)](https://proceedings.mlsys.org/paper_files/paper/2025/file/61a9278dfef5f871b5e472389f8d6fa1-Paper-Conference.pdf) | §7, p. 10; artifact appendix B, pp. 14–15 | Primary GPU programming-model paper; H100/A100 artifact scope. |
| P27 | Zadouri et al., [FlashAttention-4 (arXiv:2603.05451)](https://arxiv.org/html/2603.05451) | §§2.2, 3.1.2–3.1.3; Table 2 | Primary 2026 preprint body; Blackwell/BF16-specific reported results. |
| P28 | PyTorch, [`attention.cu`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/attention.cu) | backend dispatch and FlashAttention calls | Current upstream implementation code **REPORTED**; CUDA path only. |
| P29 | PyTorch, [`attention.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/attention.cpp) | SDPA dispatch / transform path | Current upstream attention orchestration **REPORTED**. |
| P30 | PyTorch, [`SoftMax.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/SoftMax.cpp) | CPU softmax dispatch | Current upstream CPU softmax implementation **REPORTED**; not this N64 kernel. |
| P31 | Dao-AILab, [FlashAttention-4 CuTe README](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/README.md) | target hardware and package instructions | Official implementation scope **REPORTED**; README is supporting repo evidence, not sole paper evidence. |
| P32 | Dao-AILab, [FlashAttention-4 pyproject](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/pyproject.toml) | package dependencies | Official implementation dependencies **REPORTED**; CUDA/CuTe dependency evidence. |
| P33 | Tensor64 captured [`attention` disassembly](fv3_r1_attention.objdump.txt) | all 44 in-scope basic blocks | Exact binary instruction evidence; hash in `inventory.md`. |
| P34 | Tensor64 `heldout_x5_v6/Makefile` | CFLAGS and N64 make include | Build recipe and exact-FP flags **REPORTED**. |

## Search log: primary sources actually opened

The entries below are **distinct source files/documents**, not 25 search-result snippets. Full paper bodies were opened for the papers; official source files/docs were opened in their upstream pages or fetched from the tagged/raw upstream URL with `curl` and inspected at the stated locator. Local sources were opened from the exact capture/repository file. The web tool's attempt to open some GitHub history/raw pages returned cache-miss/internal errors; those specific sources were fetched with `curl`, as recorded. Access date for all entries: **2026-10-23 PDT**.

| # | Distinct primary source opened | Body/locator inspected | Open method |
|---:|---|---|---|
| 1 | NEC/MIPS VR4300 manual, U10504EJ7V0UMJ1 | §3.2.1 p. 61; §7.5.6 pp. 230–233 | Private searchable extraction; exact source record and PDF hash checked |
| 2 | Tensor64 `e2e_decoder_v1/e2e_core.c` | `attention()` 240–263; `e_step()` loop | Local source file |
| 3 | Tensor64 `kernels/t64_kernels.h` | `t64_expf()` 100–119 | Local source file |
| 4 | fv3_r1 `manifest.json` | `toolchain`, `build_command`, `build_flags`, hashes | Exact capture manifest |
| 5 | fv3_r1 `attention` objdump | `0x8001d37c..0x8001d444`, `0x8001d5ac..0x8001d8bc` | Exact capture-derived objdump |
| 6 | GCC 16.2.0 `4300.md` | all `r4300_*` reservations | Raw tagged file fetched with `curl`; printed full table |
| 7 | GCC 16.2.0 `generic.md` | generic load/FPU reservations and fallback comment | Raw tagged file via `curl`; inspected top 100 lines |
| 8 | GCC 16.2.0 `mips-cpus.def` | `vr4300 → PROCESSOR_R4300` | Raw tagged file via `curl`; matching lines inspected |
| 9 | GCC 16.2.0 `mips.md` | processor enum and inclusion of `4300.md` | Raw upstream file via `curl`; pipeline section/`include` list inspected |
| 10 | GCC 16.2.0 `mips.cc` | processor costs, branch/memory cost structure | Raw tagged file via `curl`; matching sections inspected |
| 11 | GCC 16.2.0 `mips.h` | target declarations/macros | Official gcc-mirror source page opened |
| 12 | GCC 16.2.0 `config.gcc` | MIPS target configuration cases | Official gcc-mirror source page opened |
| 13 | GCC Internals “Scheduling” | `TARGET_SCHED_ADJUST_COST`, reorder hooks | Official GCC documentation body opened |
| 14 | GCC Internals “Processor pipeline description” | DFA scheduler, reservations | Official GCC documentation body opened |
| 15 | GCC “Optimize Options” | `-O2` scheduling options | Official GCC documentation body opened |
| 16 | GCC `mips-cpus.def` at upstream master | VR4300 CPU mapping, lines 649–662 | Official gcc-mirror source body opened; cross-checked with release file |
| 17 | GCC `mips.md` at upstream master | processor enum/pipeline include section | Official gcc-mirror source page opened; matching source section inspected via raw fallback |
| 18 | LLVM `TargetSchedule.td` | `SchedMachineModel`, resources and latency classes | Official llvm-project source page opened |
| 19 | LLVM MIPS `MipsScheduleGeneric.td` | generic model contents | Official llvm-project source page opened |
| 20 | LLVM MIPS `MipsInstrInfo.td` | instruction definitions | Official llvm-project source page opened |
| 21 | LLVM MIPS `MipsSubtarget.cpp` | subtarget selection | Official llvm-project source page opened |
| 22 | LLVM MIPS `Mips.td` | processor models and current i6400/i6500 selection | Official llvm-project source page opened; current raw file line 312–313 rechecked |
| 23 | LLVM `MachineScheduler.cpp` | scheduler implementation | Official llvm-project source page opened |
| 24 | LLVM `MCSchedule.h` | machine scheduling data types | Official llvm-project source result opened; source body inspected |
| 25 | LLVM `llvm-mca.md` | dependence latency comes from schedule model | Official llvm-project command-guide source opened |
| 26 | LLVM `MipsScheduleI6400.td` | issue width, load latency, resource classes | Official raw source fetched with `curl`; full leading model and resource definitions inspected |
| 27 | LLVM commit `c22bc215ac9496ee5f6e55ba0b0904dc825c6f56` | 2025 i6400/i6500 model reland files and test | Official GitHub API commit body/files fetched with `curl` |
| 28 | GCC `4300.md` path-history API | all path commits since 2025-01-01 | Official GitHub API listing fetched with `curl`; returned 2025/2026 copyright-update commit titles |
| 29 | GCC 2026 commit raw `4300.md` | compared against GCC 16.2.0 release raw file | Official raw source fetched with `curl`; diff showed copyright-year-only delta |
| 30 | WG14 C11 draft N1570 | §7.12.9.4 `lrint`/`lrintf`; §7.12.2.2 FP contraction | Official WG14 PDF body opened |
| 31 | MIPS R4000 User's Manual, 2nd ed. | pipeline Ch. 3 and FPU Ch. 6 | Full manual PDF body opened; treated only as related-CPU context |
| 32 | FlashAttention-3, NeurIPS 2024 | paper body §§1–3, measured H100 setup | Full proceedings PDF body opened |
| 33 | FlexAttention, MLSys 2025 | paper body §7 and artifact appendix | Full proceedings PDF body opened |
| 34 | FlashAttention-4, arXiv:2603.05451v1 | paper body §§2.2 and 3.1.2–3.1.3, Table 2 | Full arXiv HTML body opened; OpenReview PDF was blocked by browser challenge, so arXiv HTML was used |
| 35 | PyTorch `attention.cu` | CUDA backend includes and FlashAttention dispatch | Official pytorch source page opened with code body |
| 36 | PyTorch `attention.cpp` | SDPA/attention orchestration | Official pytorch source page opened with code body |
| 37 | PyTorch `SoftMax.cpp` | CPU softmax dispatch | Official pytorch source page opened with code body |
| 38 | Dao-AILab FlashAttention-4 `README.md` | supported GPU architecture and installation | Official implementation README opened |
| 39 | Dao-AILab FlashAttention-4 `pyproject.toml` | CuTe/CUDA package dependencies | Official implementation metadata opened |
| 40 | Tensor64 `heldout_x5_v6/Makefile` | CFLAGS, optimizer level and FP flags | Local target Makefile opened |

## Search method and limits

- Search proceeded from the task's exact capture and manual to GCC/LLVM machine descriptions, then to primary contemporary attention papers and official implementation files. Search-result snippets were used only to locate primary files; reported claims above were checked in the actual document body or source file.
- A multi-page web `open` call once failed with an internal server error; single-page retries succeeded. GitHub history/release-raw pages sometimes returned cache-miss or browser errors; the specified GCC/LLVM source/history was then fetched from GitHub's official raw/API endpoints using `curl` and inspected. The OpenReview PDF route for FA4 presented a browser verification challenge; the primary arXiv HTML paper body was accessible and used instead.
- **Not searched as physical evidence:** no console, GPU, SSH, or new simulator run was used. The 82.043-ms value is the existing **MEASURED-PHYS** anchor, while compiler/manual/paper claims remain **REPORTED**, derived arithmetic is **ANALYTIC**, and future actions are **HYPOTHESIS**.
