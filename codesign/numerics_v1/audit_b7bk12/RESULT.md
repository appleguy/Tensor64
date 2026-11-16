Incomplete: pass 313; per-op silicon parity, complete dynamic mapping, continuous memory peaks, and Tick service pricing remain open.

# b-7bk.12 — N64 numerics and data-placement audit

Evidence snapshot: {{d}}. This synthesis reuses the lane source ledger and pass 235 evidence, with additional primary-source checks summarized in passes 304–313; it does not claim saturation. Earlier URLs, source facts, limitations and query rounds remain in the lane corpus `/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/r-b-7bk12-numerics/SOURCES.md`. Supplementary evidence notes E1–E86 are available in [ADDITIONAL_SOURCES.md](ADDITIONAL_SOURCES.md). Lane evidence IDs below refer to the lane ledger; paths are under `/Volumes/NVM/AI_Coding_Projects/Tensor64` unless noted.

Research-lane findings from `r-b-7bk12-numerics` (pass 344) are adopted, rejected
or kept open, with evidence classes separated, in
[RESEARCH_INTEGRATION.md](RESEARCH_INTEGRATION.md).

## What the evidence establishes

| Claim | Primary evidence / fact | Implication | Counterevidence / limitation |
|---|---|---|---|
| N64 RSP arithmetic is not a generic float/vector engine. | Nintendo/SGI RSP Programmer's Guide (S391; [PDF](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf)): eight 16-bit lanes, 48-bit accumulators; 4-KiB IMEM and DMEM; external data moved by DMA. Nintendo Programming Manual (S395, S398; [PDF](https://ultra64.ca/files/documentation/nintendo/Nintendo_64_Programming_Manual_NU6-06-0030-001G_HQ.pdf)) warns fixed-point matrix products can overflow intermediate values. | Supported model is scalar CPU FP plus RSP fixed-point/vector work, with explicit bounds and transfer considerations. | Manuals establish architecture, not exact silicon edge behavior, Tensor64 output parity, or timings. A VMACF accumulator-rounding disagreement in emulator/spec material remains unresolved (S371–S373); an open-source EverDrive USB recorder can return operation results, accumulator slices and flags for all 16 element settings, but no captured physical corpus is published (E75). |
| Selected G5L2 source and physical receipt support mixed CPU/RSP execution, but not a complete runtime operation census. | Manifest-matched callback/staged assembly source (S365–S371), selected-main registration/dispatch (E9), transfer semantics (E10–E11), exact ELF call sites (E13), and E62 B1/B2 physical runs with exact manifest ROM/ELF hashes and 128 outputs matching the pinned T75 host ID/logit-CRC oracle. Source maps scaled-I4 GEMV and attention K/V to RSP vector paths, with CPU float epilogues/conversion; E37 maps CPU float attention/SwiGLU and overlapping RSP expert work, plus FP32 router assets. | A physical-run receipt is bound to the manifest-matched ROM/ELF inputs and matching guest build ID, disproving the prior claim that no exact-G5L2 run receipt exists; there is no independent console ROM readback. Named CPU/RSP paths remain source/intended maps: the receipt lacks callback/instruction counts and cannot establish every active path, frequency, or object-source lineage (trace gate remains disabled in E16–E18). Need per-kernel counters/trace and closed generated-source/object provenance for the complete active map. |
| Fixed-point range safety is conditionally supported for packaged G5L2 assets; tested end-to-end output matches its pinned host oracle. | Exact ROM-embedded assets and all 420 matrices/26,400 row-groups: source-domain weights [-8,7], activations clamped [-8191,8191], formula maximum 281,057,791 < INT32_MAX, zero over-limit groups (S392–S396). Exact ELF disassembly confirms clamp instructions/stores and call relocation (Pass 238); E62 B1/B2 exact-ROM physical runs report 255/255 guards and 128/128 ID/logit-CRC matches. | The successful sample materially strengthens tested-path parity and guard execution, but not every operation edge, assembly-versus-bound formula, runtime-loaded asset lineage, FCR31 state, reciprocal/VMULF/VMACF per-op silicon behavior, or all-row/workload range proof. Earlier SOL5/SOL6 failure reports remain different builds (S380–S387). Need exact-target raw per-op edge vectors and broader independent reference-quality evidence. |
| Static overlay fit is established for two preserved overlays; sampled runtime fit is now observed on the exact G5L2 ROM in two physical runs. | Preserved maps and exact ELF/ROM payload bytes (S349, S354–S357; E7–E8) show scaled-I4 text/data 0x0f00/0x0f90 and attention-KV 0x0920/0x0d30 fit individual 4-KiB IMEM/DMEM. E43–E47 give the 4,136,064-B ring, 1,143,596-B `.sbss`+`.bss`, and 7,323,296-B ELF LOAD + explicit requests. E62 exact-ROM B1/B2 both pass guards and report sampled RDRAM high-water 7,579,648 B. | E62 high-water is 17,832 B below the manifest strict threshold and 777,580 B below the declared limit; it is successful sampled fit for this run/profile, not continuous occupancy or proof of every scenario. E58–E59 show sampling once/token and the metric reserves stack/image gap rather than measuring actual stack use; transient peaks, stack high-water, allocator fragmentation, overlay/DMA/coherency trace, linker-script provenance, and exact wrapper invocation provenance remain open. |
| Tick/CP-SAT is not a complete or valid service-price certificate. | Current Lever 8 v2 report remains `certified=false`: 69,775 priced, 22,062 catalog-unpriced (19,910 measured-source/conditional candidates, 2,152 unsupported residue), and nine graph omissions (E73; E61; S400/E24). Six physical captures support only 320 conditional CPU-bracket events and report no exclusive CPU or RSP/SP-DMA utilization (E73). E61 provides a separate physical G3 K/V inclusive RSP DPC_CLOCK receipt; E62 provides exact-G5L2 whole-run 128-token timings, neither identifies exclusive service prices. | Counts include 503 submit, 200 syncpoint, 160 flush, 182 SP input-DMA sums, 326 writebacks, 154 invalidates; resource totals CPU 1,888, RSP 80, SP DMA 182, PI 2. Inclusive command-envelope reprice assumes serial subtraction and adds zero exclusive prices; the whole-token residual must not be used to fill gaps. Need exact-image boundary timestamps for CPU submit/flush/sync, RSP compute, DMA and cache events, crosswalked to graph rows (S397–S399, E61–E62). |
| Exact-G5L2 physical execution and sample parity now have a verified local receipt; per-op silicon parity and service costs remain open. | E62 B1/B2 host inputs match selected G5L2 manifest ROM and ELF hashes, guest build ID matches, and raw SRAM payload CRCs validate; each run reports physical=true, 128/128 T75 output match, and 255/255 guard checks. No independent console ROM readback exists. E61 separately records 32 physical G3 inclusive K/V command-clock stamps. | Exact T75 agreement is limited to one fixed 128-record host oracle; the external diagnostic report has no per-op vectors/raw capture and applies to a distinct ROM; a source-inspectable EverDrive recorder can capture result/accumulator/flag outputs, and its author reports hardware verification, but public logs, corpus and exact coverage are absent (E75); there are no Tensor64 per-op RSP arithmetic vectors, runtime FCR31 receipt, exhaustive workload quality evidence, or exclusive service prices. Generic extractor logs reject this schema, but captured SRAM/CRC/payload and specialized runner output are present; runner scripts themselves are not hash-pinned in inputs (E62). |
| Legend of Elya is a useful adjacent CPU/RSP numeric and placement example, not Tensor64 or silicon-price evidence. | Its current public repo maps float32 CPU inference, ROM-resident compressed weights, RDRAM KV/scratch, and an RSP int16-activation/VMADH block-sum kernel with CPU float16-scale epilogue and RSP DMA (E79). | It demonstrates one concrete candidate decomposition: fixed-point dot-product core plus CPU floating-point scaling, with explicit ROM/RDRAM/DMEM traffic. | The published shipped-ternary/RSP timings and parity are ares-only; the author explicitly says the current RSP overlay has not been run on silicon and notes an overlay cache-coherency warning. A separate earlier physical-video claim is for a smaller Q8 scalar build; prior ~60 tok/s claim was withdrawn as a broken counter. No Tensor64 parity or price transfers (E79). |
| DNN64 is an adjacent design reference, not current proof of Tensor64 execution, quality, or price. | Its author describes an emulator-only WeeNet run when real N64 hardware was unavailable, Q16.16 CPU-oriented early design, cartridge-backed weights and activation-memory planning (author posts E25); the original Part 1 confirms the author lacked N64 hardware access at that stage (E77). Part 4 presents RSPL/RSP sample code. | Useful as a design comparison for weight paging, activation lifetimes and RSP development approach; does not validate Tensor64's mappings or costs. | Current author-linked DNN64 repo returns 404; documented Software Heritage exact-origin lookups return NotFound and exact origin search is empty (E32). The author profile/institutional talk page expose no source archive or hardware-result artifact (E29). These are bounded negative checks, not proof of global source absence. 64GPT is independently inspectable source. Its README and some milestone summaries claim EverDrive/real-console execution, while its M6 milestone remains a “ready to execute” plan, M6.1 timings are explicitly Ares, and M9/M14 detail repeatedly labels Ares boots “real hardware”/“actual console engine”; machine-local screenshots are not public receipts (E27–E28, E30, E33, E57). Thus author-reported physical use exists but the specific console/RSP validations are internally inconsistent and no public raw, build-bound console capture substantiates them. The host test is a C callback rather than assembly. Undocumented console runs cannot be excluded; no Tensor64 parity or transferable price follows. No Tensor64 parity or transferable price follows. The author’s current OSS page lists DNN64 under 2025, but the linked repo still returns 404 and adds no later hardware claim (E34); a current GitHub account API check finds no public DNN64/N64 repo among 92 listed repositories, while separate RSPL/RSP example repositories are present (E56). This bounds public discoverability, not private/deleted mirrors or source supplied directly by the author. The last DNN64 technical post in the author index remains Part 4 dated 2024-07-01. Do not attribute hardware verification or transferable timings without later primary evidence. |

## Pass 236 — resolve the quantizer-source hash discrepancy

A fresh local provenance check found the preserved G5L2 staging copy of `source/benchmarks/n64/kernels/norm_quant.c` hashes to `b7ee2eb…`, not the manifest-declared `25af417…` (manifest S396). This initially made the claimed activation clamp uncertain. The declared SHA-256 does match the repository blob at commit `3025cf28096bc1e6f7478f6456d8846ccc287fbc` (`git show <commit>:benchmarks/n64/kernels/norm_quant.c`), whose source explicitly divides by 8191 and clamps each quantized lane to [-8191,8191]. The manifest also lists the matching GEMV/header hashes. This materially recovers source-content provenance and supports the input-domain assumption for packaged-byte range arithmetic. It does **not** prove that the hashed source was the actual compiler input, that its object is in the exact ROM, or that startup invokes a bound guard; the current preserved source copy itself differs. Next evidence needed: reproducible manifest-to-build-input/object lineage (or signed build record) and exact-ROM runtime guard/operation receipt.

## Pass 237 — corroborate the compiled quantizer path

Inspected the preserved build files rather than relying only on the manifest: `build/obj/e2e_core.d` lists staged `kernels/norm_quant.c` and `gemv_i4.c`; `build/obj/e2e_core.o` defines `t64_quantize_act`, `t64_norm_quant`, and both GEMV functions. The preserved staged quantizer differs from historical manifest-hash source at commit `3025cf2` by the single `aligned(4096)` function attribute; arithmetic/clamp body is otherwise unchanged. The dependency source mtime precedes the object, and the ELF SHA (`039c7c10…`) and ROM SHA (`d5bffebf…`) both match manifest fields. This materially supports that the preserved exact-build output contains the quantizer/GEMV code path and that the 8191 clamp was in the listed input lineage. Limit: `.d` is not a compiler invocation or signed provenance record and is not itself hash-bound by manifest; object symbol presence does not prove runtime call or guard execution. Numeric-domain premise is now strongly corroborated at static build-artifact level, not physical/runtime level.

## Pass 238 — verify the activation clamp in selected compiled code

The preserved `main.o` relocation table contains a call from its Engram path to `t64_quantize_act` and a subsequent call to `.text.rsp_gemv`; manifest `selected_main` SHA matches the preserved `main.c`. The exact link map places `t64_quantize_act` in the ELF, and ELF/ROM hashes match the manifest. Disassembly of the preserved `e2e_core.o` quantizer contains signed comparisons at -8191 and 8192, replacement values at -8191/8191, and `sh` stores into the int16 activation buffer. This materially confirms that the selected static build path includes the documented activation clamp before RSP GEMV dispatch, strengthening S394's numeric-bound premises beyond source-text inspection. It does not prove the Engram path executes on a run, exact hardware arithmetic/output parity, or the separate GEMV high-word guard asserted in assembly comments. Evidence is local preserved build output (`build/obj/{main.o,e2e_core.o,e2e_decoder_v1.map,e2e_decoder_v1.elf}`, manifest `selected_main`, `elf_sha256`, `rom_sha256`); no hardware or model was run.

## Pass 239 — tighten the manifest-selected Engram-to-RSP path

The manifest's `selected_main` hash matches the preserved `main.c`, and build flags select `X5V6_ENGRAM_REAL=1`. That source sets `m->is_streamed=true`, binds `stream_prepare_layer` as the backend callback, and the real Engram helper quantizes activations before calling `rsp_gemv`. In preserved `main.o`, both `t64_quantize_act` and `.text.rsp_gemv` relocations occur in `.text.stream_prepare_layer`; the exact ELF link map includes `obj/main.o`, and ELF/ROM hashes match manifest. Thus the quantize→RSP-GEMV static path is stronger than mere source presence: selected-main identity and object/link-map evidence support it in this ROM. Limit: runtime callback frequency and output remain unobserved. The preserved `e2e_core.c` SHA `356680d0…` differs from manifest pre-transform hash `9899b670…`; lane evidence S277 reproducibly reconstructs the separate transformed-core hash `3fdc1440…` from pinned base and current transforms, strengthening intended-source provenance. Because the generator is not manifest-pinned and generated bytes are not preserved at that hash / attested to `e2e_core.o`, do not claim exact binary dispatch semantics. E6 documents this reconciliation.

## Pass 240 — reconcile transformed-core provenance without overstating closure

Rechecked E6 against prior source-ledger S277: the two manifest core hashes denote different stages (pre-transform `9899b670…`; transformed `3fdc1440…`), and the latter was reproducibly regenerated from pinned base plus build transforms. This increases support that the source-level callback chain was intended for the build, but does not prove generated bytes are the bytes compiled into `e2e_core.o`: the generator is not hash-pinned in the manifest, preserved `.d` points to a staged path whose current contents differ, and object/source attestation is missing. No new search/source or semantic conclusion was added; exact linked runtime selection remains unresolved.

## Pass 241 — partial operation → unit → numeric format → placement crosswalk

This table is deliberately limited to named paths evidenced in source/objects. It is not a complete dynamic model census.

| Operation/path | Unit and representation | Data placement supported by evidence | What remains unproven |
|---|---|---|---|
| Selected-main Engram activation quantization | VR4300 CPU scalar FP32 input/scale and rounding; output signed int16 activation codes clamped to [-8191,8191]. Compiled quantizer disassembly shows comparisons/replacements at bounds and 16-bit stores (E1–E5). | CPU buffer in main memory; selected-main object calls quantizer before `rsp_gemv` relocation (pass 239 local object/relocation inspection). | Run-time call count and physical FCR31/rounding/output parity. |
| Scaled-I4 GEMV, full 64-column tiles | RSP vector unit: packed signed INT4 weights [-8,7] × signed int16 activations, positive Q0.15 tile scales; source contract yields signed int32 Q6 values via VMULF/VMACF/VMADH partial-product reconstruction (S365, S371, S392, S396). CPU handles residual columns and float32 scale epilogue per callback source (S365). | Packed models/scales and activation input are main-memory assets/buffers; RSP overlay image is embedded in RDRAM then loaded to 4-KiB IMEM/DMEM. Exact individual linker regions: text/data 0x0f00/0x0f90 bytes (scaled-I4), with only 0x100/0x70 B remaining (S349, S354–S357). | Full active model path/invocation counts; all-row rounding and overflow proof in silicon; runtime occupancy, transfer count, DMEM shared-core cost, DMA timing. |
| Attention key/value dot callback | RSP vector unit: int8 K × int16 query codes for K dot; int8 V × int16 quantized weights for V dot; signed int32 dot output, with staged byte expansion/partial products and carry-aware reconstruction (S365, S371). | Inputs/outputs staged in main memory with explicit RSP DMA; attention overlay is embedded in RDRAM and individually links text/data 0x0920/0x0d30 bytes into 4-KiB IMEM/DMEM regions (S349, S354, S371). | Exact callback execution, live memory high-water/cache coherency, physical parity and exclusive compute/DMA cost. |
| CPU routing, softmax, float epilogues and SwiGLU | CPU FP32 paths coexist with RSP fixed-point dots; exact scope varies by callback/build configuration. Adjacent/current source evidence also shows FP32 router code and CPU float epilogues; do not classify whole model as integer/RSP-only (S319–S320, S365; selected router binding and placement S316). | Router weights are a manifest-listed ROM asset copied by PI-DMA into aligned heap/RDRAM and used as FP32 pointer; not RSP DMEM. Overlay images likewise occupy RDRAM before RSP transfer (S316, S349). | Exact selected runtime reachability and trained-workload call counts; actual heap high-water/fit and CPU/RSP contention. |

The RSP is a constrained local-memory processor (8×16-bit lanes, 48-bit lane accumulators, 4-KiB each IMEM/DMEM, external transfers by DMA); these architectural facts bound interpretation, not performance (S366–S368, S391). Static link fit is not proof of simultaneous residency or dynamic fit. No measured service costs are inferred.

## Coverage and saturation status

| Topic | Source categories inspected | Saturation state / decisive remaining evidence |
|---|---|---|
| Numeric semantics and range | Nintendo/SGI/NEC primary manuals; selected assembly and manifest-bound ELF; emulator/test implementations; exact-ROM physical G5L2 T75 output receipt (E62) | Not saturated: B1/B2 match one pinned 128-row CPU ID/logit-CRC oracle, but per-op VMULF/VMACF/reciprocal edge vectors, runtime FCR31 mode and general all-kernel silicon parity remain open. |
| Operation-to-unit map | Selected source/object relocations, exact ELF/ROM hashes, CPU/RSP callbacks, and exact-ROM whole-run physical receipt (E62) | Not saturated: physical workload execution is established for this profile, but no callback/kernel counters close the full active path, invocation counts or CPU/RSP ownership; transformed source-to-object lineage remains partial. |
| Data placement and fit | Nintendo/SGI cache/DMA/local-store manuals; ROM/asset hashes, ELF/BSS, linker maps, heap allocations and exact-ROM physical B1/B2 high-water/guard receipts (E62) | Not saturated: sampled G5L2 peak 7,579,648 B on both runs, below strict threshold by only 17,832 B; metric is once/token and not continuous occupancy or actual stack high-water (E55, E58–E59). Overlay/DMA/coherency timing, unobserved transient peaks, linker-script and wrapper provenance remain open. |
| Tick/CP-SAT prices | Current catalog/certificate, graph omissions, physical DMA/command captures, whole-run exact-G5L2 timings, SGI/Nintendo profiling and DMA semantics | Not saturated: certificate remains false; 2,152 unsupported events/nine omissions and no exact-ROM exclusive compute/SP-DMA/cache/sync service boundaries. |
| Workload quality and alternatives | Exact manifest disclaimers and synthetic test paths; adjacent DNN64/64GPT/RSPL; exact-ROM B1/B2 physical T75-vs-host-oracle output (E62) | Not saturated: targeted output parity is established for the 128-row fixture, but broad trained-export equivalence, independent held-out/full-context quality and general silicon parity remain unestablished; adjacent evidence does not transfer. |

Saturation is therefore not claimed. These categories are source-covered but not evidence-closed; additional discovery is still required, and no pair of consecutive global no-conclusion-change passes has been established. Source totals or completed pass numbers do not substitute for that stopping rule.

## Decision-critical unresolved items and next evidence

1. **Dynamic execution and full operation map:** E62 disproves the earlier absence of an exact-ROM run receipt: two physical B arms match the selected ROM/ELF, complete 128 output records, and pass guards. Yet receipt has no per-callback/instruction counts; source trace gate is disabled (E16–E18), so complete path reachability, active-op census, call frequencies and CPU/RSP ownership remain unresolved. Need exact-build per-kernel counters or an instruction-level trace and closed transformed-source/object provenance.
2. **Numerical parity:** E62 establishes one exact-G5L2 physical 128-row T75 output match against a pinned host expected-token/logit-CRC file, not general silicon parity. VMULF/VMACF, reciprocal and accumulator edge semantics, runtime FCR31/RM, and broader output/range behavior remain unverified. Need identified-console per-op inputs/results/accumulator/flags and a runtime FCR31 capture.
3. **Range guard:** B1/B2 exact-ROM receipts now establish 255 reported heap/stack guard checks per run passed, and the sampled high-water stayed below the manifest limit (E62). Packaged signed-int32 formula bounds remain conditionally supported; assembly/formula equivalence, instantaneous peaks, actual stack high-water and per-op physical boundary cases remain open. Need per-op exact-ROM vectors and an instrumented high-resolution stack/memory peak receipt.
4. **Placement at runtime:** E62 supersedes the prior “no exact-G5L2 runtime fit” gap: exact manifest ROM/ELF B1/B2 physical runs each report `rdram_highwater_bytes=7,579,648`, `heap_peak_used_bytes=6,030,888`, 255/255 `heap=ok,stack=ok` checks. The sampled metric is 17,832 B below the 7,597,480-B strict threshold and 777,580 B below the 8,357,228-B declared limit. Since sampling is once/token and reserves a fixed stack/image interval instead of measuring stack high-water (E58–E59), these runs establish successful sampled fit only for this one 128-record profile, not continuous occupancy or all scenarios. Static allocation totals, manifest heuristic discrepancy, unpinned wrapper/linker provenance, transient peaks and overlay/DMA/coherency event ownership remain unresolved. Next evidence: exact-build link/wrapper provenance and fine-grained runtime occupancy/stack/transfer receipt for worst-case scenarios.
5. **Tick costs:** certification is false with unpriced rows/omissions; inclusive timings cannot be decomposed into exclusive compute/DMA from current evidence. Need reproducible exact-ROM physical measurements with explicit boundaries, contention, repetitions and graph crosswalk.
6. **Workload quality and alternatives:** E62 establishes exact guest-versus-pinned-host T75 token IDs/logit CRCs for 128 physical records using the exact G5L2 ROM/ELF; the selected manifest still says trained-export numerical equivalence was not established. This one fixed fixture is not an independent trained-reference or broad/full-context quality evaluation. Need independently sourced quality/reference comparisons over held-out contexts and trajectories bound to the guest build; adjacent projects/timings are not transferable.

## Pass 242 — inspect preserved RSP ELF artifacts

Read-only section extraction and byte comparison establish that standalone scaled-I4 and attention-KV RSP ELF text+data payloads exactly equal their embedded overlay object sections and bytes at named RDRAM ranges in the manifest-hash-matched main ELF (E7). This establishes exact static payload identity and placement in that ELF, not runtime transfer/loading, callback execution, physical output, or cost. No new web search or external source was opened.

## Pass 243 — verify payload bytes in current ROM image

Read-only exact-byte search locates each of those payloads once in the current manifest-hash-matched ROM image, at offsets recorded in E8. This establishes static ROM-image inclusion, but not runtime PI/DMA copying, overlay selection, RSP IMEM/DMEM residency/execution, physical output, or timing. No new web search or external source was opened.

## Pass 244 — trace selected-main overlay dispatch

The manifest-selected main.c source statically registers both overlays and contains the scaled-I4 and attention K/V rspq_write call sites (E9), connecting the exact payloads present in ROM/ELF to intended queue dispatch. This does not prove path execution or output; runtime evidence remains missing. No new web search or external source was opened.

## Pass 245 — inspect exact overlay transition microcode

The two exact RSP ELF payloads include matching rspq_load_overlay code that saves the prior overlay and issues DMAIn operations to DMEM and IMEM destinations (E10). This confirms intended transfer machinery in the ROM payload, but not runtime switches, request frequency, or successful hardware execution. No device access or benchmark was performed.

## Pass 246 — connect queue dispatch to conditional overlay transfer

The two exact payloads have byte-identical queue dispatcher code that compares requested/current overlay IDs and conditionally branches to the state-save/DMA loader (E11, complementing E10). This links the selected source command path to intended transfer behavior, but not to a runtime command or hardware event. No execution was performed.

## Pass 247 — confirm selected-main flush/wait/result sequencing

Manifest-selected source paths flush queued scaled-I4 and attention K/V commands, wait on the queue, then invalidate output buffers and unpack results (E12). This strengthens the static operation-to-transfer-to-consumption path but does not prove any run traversed it. No execution was performed.

## Pass 248 — verify submit/wait/readback in hash-matched main ELF

Disassembly of the manifest-hash-matched current main ELF contains scaled-I4 and attention K/V functions that call queue flush, wait helper, and output cache invalidation (E13). This elevates submit/wait/readback from source-intended to exact-static-ELF evidence, while actual path selection/execution remains unobserved.

## Pass 249 — distinguish fixture provenance from execution evidence

A nearby emulator-fixture receipt records source/builder/toolchain metadata but no run identity or operation trace, and its off/on ROM hashes differ from current G5L2 (E14); it does not fill the current-ROM execution gap and is not evidence that no other receipt exists.

## Pass 250 — scope exact-build runtime-artifact inventory

A filename-bounded scan of the exact current G5L2 build directory found no obvious run/capture artifact by names matching log, trace, receipt, result, capture, or run (E15). This narrows the local receipt gap but cannot rule out differently named or external logs. No new evidence changes the runtime/parity/cost verdict.

## Pass 251 — recheck exact-build artifact inventory including ignored paths

Repeating the scoped exact-build filename scan with hidden/ignored paths included still found only the three source headers documented in E15, not a run receipt. This is a verified scoped negative check and adds no new source or change to the gap assessment; it does not cover differently named files or other directories.

## Pass 252 — assess whether current-build trace markers are active

The selected-main trace helper is gated by x5t_on, whose inspected references only assign zero; the manifest and case-log trace=1 fields do not prove captured events (E16). This weakens the prospect that the current build itself can furnish operation traces; no runtime trace was found.

## Pass 253 — verify trace-enable writes in exact main ELF

Disassembly of the manifest-hash-matched main ELF finds only two writes to x5t_on, both zero, and no nonzero store to that gate (E17). This upgrades the trace-disabled finding from source inspection to exact-image static evidence; no event receipt/runtime proof is produced.

## Coverage and stopping status

## Pass 254 — distinguish aggregate profiling from operation-level receipts

Inspected the manifest-selected `main.c` profiling accumulators, completion logger, and preserved link map. Profiling is enabled for the latter 128 positions, but the success logger emits aggregate token/stage/PI/busy summaries; per-operation timing and wait arrays are accumulated but not emitted by this completion path (E18). Even an ordinary matching completion log would not substantiate per-operation time or wait attribution. This sharpens the instrumentation gap, but does not prove whether the ROM was run or another external extraction path exists. No device run was performed.

Covered source/topic categories: Nintendo/SGI/NEC architecture and programming manuals; selected Tensor64 source, ELF, overlay maps and embedded assets; Tick/CP-SAT generators and certification artifacts; compiler/toolchain source and disassembly; emulator/test ROMs and hardware-recorder source; adjacent RSP implementations and reported physical tests; local capture manifests/raw bundles and ROM-hash comparisons. See pass log and query rounds in lane `CURSOR.md` and `SOURCES.md`.

## Pass 255 — widen local benchmark-output inventory

Expanded the filename/content search from the exact G5L2 build folder to the full lever2 tree. Matching files were build/Tick logs and predictions, manifests, headers, and run procedure/script; scanned log/text/CSV/JSON content had no G3 sustained completion or profile-total records (E19). This is a bounded local negative check, not proof that no external or differently named receipt exists. It narrows the local artifact gap but does not change the runtime, parity, or pricing verdict.

## Pass 256 — scope adjacent lever5 physical evidence

Inspected lever5's own RESULT, RUNBOOK and guarded ABBA runner. The report explicitly says a clean manifest-backed physical ABBA is still pending; Ares instruction tests, Tick scenarios, and host-side T75 replay are not console results. The diagnostic ROM pair lacks builder-produced manifests and the runbook expressly prohibits its hardware use (E20). This confirms that adjacent physical methodology cannot fill the current G5L2 execution/parity gap or furnish transferable RSP service pricing. No hardware interaction occurred.

## Pass 257 — corroborate RSP local-store link regions

The preserved manifest's `n64.mk` hash matches the installed N64 makefile, whose RSP rule invokes the linker with `rsp.ld`; that script defines 4-KiB IMEM/DMEM windows and `0xA4001000`/`0xA4000000` runtime addresses, consistent with the preserved overlay map (E21). This strengthens static placement interpretation: linker-fit is into RSP-local windows, not general RDRAM. It does not attest runtime overlay load/residency or link-script revision, since `rsp.ld` itself is not separately hash-pinned in the manifest.

## Pass 258 — tighten provenance wording for overlay-fit claim

Rechecked the synthesis against the manifest and local linker evidence: `n64.mk` is hash-matched, but `rsp.ld` is not separately pinned. Revised the table to describe the maps as preserved artifacts associated with the manifest-matched ELF, not independently hash-matched linker maps; added E21 only as corroboration of address interpretation and named the missing historical linker/toolchain receipt. No underlying overlay-size or runtime conclusion changed.

## Pass 259 — inspect compiled runtime-guard path

The exact main ELF disassembly contains the inlined heap/stack guard initialization and per-token check paths, canary writes, and failure handlers (E22). This upgrades guard evidence from selected-source presence to compiled implementation in the current image; it still does not show successful guard execution or measured high-water on hardware. The numeric-bound premise remains conditional on runtime and arithmetic-equivalence evidence.

## Pass 260 — search archived web-run artifacts for exact runtime receipts

Searched archived web-run files for the exact current ROM hash and G3 completion/profile markers; found no matching receipt (E23). This expands the receipt search beyond the Tensor64 lever2 build tree, but remains bounded to content-indexable files and does not rule out external, binary-only, or differently encoded captures. No new runtime evidence; current-image execution remains unresolved.

## Pass 261 — expose concrete Tick unpriced categories

Inspected the current certification JSON's operation/resource breakdown and graph-omission list. This identifies the major missing categories and totals (E24), including queue submission/synchronization, cache maintenance, and SP input DMA. It makes the physical measurement request concrete: exclusive boundary timestamps and a graph crosswalk for these named categories, not a single fitted end-to-end residual. The certificate remains false and no new physical price is established.

## Pass 269 — verify DNN64 with documented Software Heritage origin API

Applied the documented SWH exact-origin and origin-search endpoints. Both canonical GitHub origin forms returned valid JSON NotFound and exact origin search returned an empty list (E32), improving on previous failed/indeterminate archive queries. This narrows the archive gap for those URL forms but cannot establish universal irretrievability or exclude another archive. No new Tensor64 runtime/parity/cost evidence; one conclusion-stable pass on core numerical/runtime claims, global stopping rule unmet.

## Pass 268 — inspect current G5L2 quality/provenance disclaimers

Read current G5L2 manifest and selected Engram/MoE guest headers. The manifest explicitly limits trained-export validation to structure and says numerical equivalence is not established; selected test headers describe Engram hashing as a stand-in and MoE traffic/weights as synthetic with no quality claim (E31). This strengthens the unresolved workload-quality and model-equivalence statement with exact build-local evidence, not a new quality result. No execution performed; one consecutive pass without a conclusion-changing source, and global topic saturation remains unmet.

## Pass 267 — reconcile 64GPT's broad physical-hardware claim

A re-open of current 64GPT primary docs found conflicting provenance: README/M9/M14 summaries claim real-console/EverDrive execution, but M6 remains an uncompleted hardware plan and detailed M6.1/M9/M14 bodies describe Ares runs while also calling them “real hardware” or “actual console engine.” E57 supersedes E30’s overconfident emulator-only resolution. Evidence supports only that the author reports physical execution somewhere in the project history; it does not independently substantiate the specific RSP parity/performance claims or their platform. No Tensor64-specific conclusion changes.

## Pass 266 — extend DNN64 source-archive provenance search

Opened the author's current GitHub profile and the University of Glasgow seminar listing. The profile page exposes no DNN64 repo among examined public/pinned N64 projects; the institutional entry documents the talk/project but links no source or hardware result (E29). This is another scoped negative check, not proof that code was never public or cannot exist in other archives. No conclusions about Tensor64 runtime, silicon parity, or cost change; this is one consecutive pass without a conclusion-changing source, and the global stopping rule remains unmet.

## Pass 265 — verify adjacent RSP implementation versus host-test scope

Inspected current 64GPT kernel selector, H=320 body, spike report and host test source. The kernel source describes signed int8×int16 dot arithmetic, int32 accumulation and tiled DMA, but the published spike labels its full-kernel Ares result as emulator evidence. The host test's callback is C reference arithmetic, not the assembly kernel (E28). This closes some code-provenance uncertainty for that adjacent project while leaving actual RSP hardware output and physical cost open; no Tensor64 result transfers.

## Pass 264 — reconcile current 64GPT physical-hardware claims

A new 64GPT search found a substantial live code/release repository, changing the prior “no 64GPT user/hardware artifact” coverage. Read its README, M6.1, M14, and hardware checklist. Though README/M14 use hardware-verification language, M6.1 labels measured timing as Ares and says hardware run is M6; the checklist records those physical proof items as unchecked and says post-M5 hardware run had not occurred. M14 says Ares explicitly and screenshots are machine-local. Thus inspectable source and Ares cross-check evidence are stronger than previously recorded, but the RSP path's physical-console proof is not established by the public artifacts inspected (E27). This is a material provenance clarification for adjacent evidence, not transferable Tensor64 validation or price.

## Pass 263 — inspect accessible DNN64-adjacent RSPL implementation examples

A further search found the DNN64 author's still-accessible `Wheest/rspl_examples` repository even though the linked DNN64 repository itself returned 404. The README provides concrete RSPL examples and warns about int16 overflow assumptions, int32 accumulation/reconstruction, int8 lane expansion, limited-DMEM partitioning, and accumulator-interfering instruction order (E26). This improves adjacent numeric/data-placement context only; no Tensor64 mapping, physical run, or parity conclusion changes. No other source was opened from that search. Topics remain unsaturated.

## Pass 262 — recover and scope DNN64 primary evidence

Opened the project author's DNN64 Parts 1–4, author project/post indexes, and linked source location; the author states the initial evaluation was emulator-only, while later posts document memory/RSPL design but no console result in the accessible series (E25). The linked GitHub repository returns 404, and three exact Software Heritage origin URL variants returned `NotFoundExc`; a text search API request timed out, so source irretrievability is not globally established. This adds primary design context and concretely bounds its current evidentiary value; DNN64 timings still do not transfer to Tensor64.

Not saturated: each topic still has a concrete decision-critical evidence gap above. Passes 242–243 established exact payload inclusion in ELF/ROM (E7–E8), pass 244 added selected-source queue call sites (E9), and passes 245–246 verified embedded overlay-transfer machinery and conditional queue dispatch (E10–E11), pass 247 confirmed source-level flush/wait/readback (E12), pass 248 verified those call sites in the manifest-hash-matched main ELF (E13), and pass 249 scoped a nearby build-only fixture receipt with ROM hashes distinct from current G5L2 (E14). Passes 250–251 found no obvious run receipt in the exact build directory (E15); pass 252 found the trace gate disabled in source (E16), and pass 253 confirmed only zero stores to that gate in the exact main ELF (E17). Pass 254 showed per-operation counters are not emitted by the selected completion path (E18); pass 255 expanded the negative receipt inventory to the full lever2 tree without benchmark completion records (E19); pass 256 confirmed neighboring lever5's manifest-backed physical ABBA remains pending and its unmanifested diagnostic pair is explicitly barred from hardware use (E20); pass 257 corroborated overlay link-region interpretation while preserving the missing historical linker-script hash (E21); pass 258 tightened the claim so the map is not overstated as independently hash-matched; pass 259 confirmed compiled guard code but no successful runtime receipt (E22); pass 260 searched archived web-runs for current ROM identity or runtime markers without a match (E23); pass 261 enumerated specific unsupported Tick categories without changing the certification verdict (E24); pass 262 scoped DNN64 as emulator-era design evidence with no accessible source/hardware artifact located (E25); pass 263 found author-maintained adjacent RSPL examples but no new Tensor64 runtime or silicon evidence (E26); pass 264 found a substantial 64GPT source repo but reconciled its hardware claim to Ares-only evidence in opened milestones (E27); pass 265 inspected kernel and host-test code, establishing adjacent implementation intent but not assembly execution (E28); pass 266 found no DNN64 source archive or hardware artifact in the author's current public profile/institutional event record (E29), a bounded negative check with no conclusion change; pass 267 reconciled 64GPT README hardware phrasing to detailed Ares run attribution (E30), confirming the adjacent proof is emulator-based in available records; pass 268 inspected exact G5L2 disclaimers stating structural export validation only, no numeric equivalence, and synthetic test paths (E31), with no new quality conclusion; pass 269 used documented Software Heritage lookup endpoints and confirmed no exact-origin record for canonical DNN64 GitHub URLs (E32), a bounded result. These tighten evidence boundaries but do not provide current G5L2 runtime evidence. Runtime selection, silicon parity, physical fit/cost, and workload quality remain unresolved; the topic stopping rule is not met. No final web rounds, integration write, hardware/model execution, benchmark, production change, account action, or owner-level decision is claimed. The task's no-external-side-effect constraint is preserved; keep this result `Incomplete` until the native stopping rule is met.


## Pass 270 — test later 64GPT physical-run claims against detailed milestones

A targeted search led to current 64GPT README and opened M10/M14 milestone records. Newer README language claims real-console use, but the detailed M10/M14 evidence describes Ares runs and local-only screenshots; this corrects the earlier overly categorical inference that the project evidence was emulator-only while still leaving physical execution unsubstantiated. E33 preserves the provenance conflict. No new Tensor64 runtime, silicon-parity, or price evidence; the core audit remains incomplete and unsaturated.


## Pass 271 — check later DNN64 status and hardware claims

The author's current OSS page lists DNN64 under 2025 and links the same unavailable GitHub origin. A targeted search for 2025/2026 hardware claims found no later technical or physical-run evidence; the page itself makes no such claim (E34). This adds recency/status context but does not resolve the archive or hardware gap. Tensor64 numerical/runtime/Tick gaps remain; topics remain unsaturated.


## Pass 272 — enumerate selected decoder operator sequence from preserved core

Read preserved G5L2 `e2e_core.c` layer loop and helpers. E35 records the static transformer/operator sequence and mixed float/int representations, sharpening the “partial map” scope. Most matrix paths still pass through pluggable GEMV callbacks; source presence is not dynamic dispatch or object-input proof. No runtime/parity/price conclusion closed; all topics remain unsaturated.


## Pass 273 — trace configured callbacks to queue/DMA/cache boundaries

Inspected selected-main backend initializer and `rsp_gemv`/`rsp_key`/`rsp_val`. E36 confirms the configured callback bindings, command submission/flush/wait, cache maintenance, output unpack, CPU residual tail and checked value-half recombination. This sharpens the source-intended unit/data-transfer map; the build/runtime and physical gaps remain. Topics remain unsaturated.


## Pass 274 — resolve selected helper paths into numeric units and buffers

Read helper include order and tile/attention/FFN implementations. E37 establishes source-intended unit/format split for attention, shared and expert FFN, and selected tile epilogue; the local source also defines the G3_FFN_TILE branch. Statically described asynchronous submission is not a measured overlap, and source buffers/overlay placement do not prove runtime residency or cost. Topics remain unsaturated.


## Pass 275 — bind data structures to stream-ring placement and reuse

Inspected `e_state`, `map_stream_layer`, `stream_prepare_layer`, and `run_case` allocation. E38 clarifies static placement/lifetime intent: packed model weights are mapped as pointers into aligned RDRAM ring slots; FP32 norms/step embeddings and persistent quantized KV banks live in main-memory state. It does not prove actual high-water, ring-slot lifetime under physical scheduling, or coherency. Data placement remains unsaturated.


## Pass 276 — verify static decoder-state size in manifest-matched ELF

Inspected target ELF symbol table with installed `mips64-elf-nm`; manifest ELF hash matches, and `state` is an 868,320-byte BSS symbol at cached RDRAM address 0x80064e60 (E39). This quantifies static decoder-state storage, not full runtime high-water or heap/ring occupancy. Data placement/runtime topics remain unsaturated.


## Pass 277 — establish FCR31 reset uncertainty from CPU vendor manual

The NEC VR4300 manual states cold reset leaves all internal states other than an enumerated set undefined, and identifies FCR31.RM encodings (E40). This rules out treating cold reset itself as evidence for RN; checked G5L2 startup FS setup preserves RM, and exact historical IPL3/runtime FCR31 evidence remains needed. Numeric-environment gap is more specific; no Tensor64 output or silicon measurement obtained.

## Pass 278 — fingerprint and inspect exact historical IPL3 image

Downloaded the upstream r8 production IPL3 and matched its MD5 exactly to the changelog fingerprint; aligned instruction scan finds no COP1 control-register write (E41). Thus historical IPL3 does not itself establish FCR31.RM; actual incoming/runtime RM remains unknown. This narrows the startup gap but does not close parity or Tick pricing. Topic saturation remains unmet; no consecutive no-change passes.

## Pass 279 — bound Nintendo's documented boot sequence

Nintendo's programming manual documents PIF→boot code→game entry and recommends `osInitialize`, but specifies no FCR31.RM (E42). Alongside E41, neither IPL3 nor the general boot-flow document proves the rounding mode at target FP operations; distinguish the separately recommended libultra path from the selected libdragon startup. No new result closes runtime, silicon-parity, placement high-water, or Tick-price gaps; no two consecutive no-conclusion-change passes or global saturation.

## Pass 280 — derive exact streamed-ring allocation

For the manifest-hash-matched ROM and all five embedded core assets, source parser + asset-header sizes produce the selected three-slot allocation of exactly 4,136,064 bytes, matching manifest `ring_bytes` (E43). This establishes requested allocation size, not runtime heap high-water or successful allocation; total live memory and placement remain unverified. Other decision-critical runtime, parity, and Tick-price gaps persist; global saturation and two no-change passes remain unmet.

## Pass 281 — measure static ELF memory sections

The manifest-matched ELF has 1,143,596 bytes total `.sbss`+`.bss`, including but exceeding the 868,320-byte `state` symbol; its load segment ends at 0x80169d98 (E44). Alongside the exact 4,136,064-byte ring allocation request, this improves static memory accounting but does not prove runtime residency or full high-water. Runtime, silicon-parity and Tick-pricing gaps remain; saturation and two stable global passes unmet.

## Pass 282 — compare exact image/ring with RDRAM estimator

The exact loaded ELF segments plus ring request total 5,618,592 bytes (E45); later complete explicit-allocation tally supersedes that partial subtotal (E46). The manifest estimated bytes and strict threshold are distinct; see correction E47. Data-placement saturation and runtime evidence remain open.

## Pass 283 — reconcile explicit heap requests to strict RDRAM estimate

Enumerating simultaneously live selected-case `memalign` requests from the hash-matched main and asset sizes gives 5,840,768 B; with 1,482,528 B exact ELF LOAD bytes, known requested/mapped components total 7,323,296 B, 503,040 B above manifest `rdram_estimated_bytes=6,820,256` and 274,184 B below the `rdram_strict_bytes=7,597,480` threshold (E46–E47). The estimate is explicitly unverified and the threshold is not an occupancy estimate; allocator metadata, stack, live libraries, runtime peaks and success remain unproved.


## Pass 284 — correct manifest estimate versus threshold distinction

The manifest has a 6,820,256-B unverified estimate, a separate 7,597,480-B strict threshold, and an 8,357,228-B limit. Correcting Passes 282–283: source-requested buffers + exact ELF LOAD bytes total 7,323,296 B, 503,040 B above the estimate but 274,184 B below the threshold (E47). The exact manifest-pinned builder blob is recovered in E49, correcting E48’s filename-bounded conclusion. E50 reconciles the base formula plus context-256 delta and G3-wrapper factor/router allocation increment exactly to the recorded value; the wrapper itself is not hash-pinned in the manifest. No measured fit follows.

## Pass 285 — bound historical estimator provenance

SHA-256 of all 99 tracked Git-history versions of the assumed `build_g3_stream_decoder_v1.py` path failed to match the manifest digest (E48). E49 corrects this filename-bounded conclusion: the exact matching builder blob exists at historical `scripts/build_heldout_x5_v6.py`. E50 identifies the context-256 setting and G3 wrapper's factor/router increment, which reconcile the formula exactly; the wrapper itself is not separately hash-pinned. The static allocation comparison remains as in E47.


## Estimator-provenance correction

E48 searched all revisions of `build_g3_stream_decoder_v1.py`, an assumed filename; it did not locate the exact manifest-pinned blob under its historical name. E49 recovers the matching base source as `scripts/build_heldout_x5_v6.py`; E50 identifies the staging wrapper that adds G3 head/router sizes and changes the estimate description, reconciling the recorded value when context is 256. The wrapper is not separately hash-pinned, and the estimate remains a heuristic contradicted by the larger explicit-allocation-plus-ELF tally.

## Pass 286 — bind high-water telemetry to the exact library and image

A five-query primary-source sweep plus local hash/disassembly checks found that the manifest-selected `libdragon.a` hash matches the staged SDK archive; its `sys_get_heap_stats` reads `mallinfo.uordblks` and `__heap_total_size` (E58). Exact manifest-hash-matched G5L2 ELF disassembly establishes the heap boundary and fixed 64-KiB stack reserve; at the build-required 8 MiB this yields 6,774,376 B nominal heap, with 933,608 B remaining after selected-case explicit requests (E59). This resolves the source/metric formula more tightly than E55: adjacent synthetic high-water values are sampled heap-budget figures that include fixed nonheap reservation, not continuous actual RDRAM occupancy. Exact target runtime fit, stack high-water and allocator events remain open. The pass also re-opened 64GPT's current primary milestone records; conflicting physical/emulator wording corrected in E57. No saturation: numerical silicon parity, dynamic mapping, exact placement/runtime, exclusive Tick prices and trained workload quality remain open.

## Pass 287 — tighten CPU FP denormal and RSP rounding evidence

The VR4300 primary manual makes FCR31.RM a decision-critical component of denormal flushing: FS enables flush behavior, but RP/RM can produce signed minimum-normal results rather than zero (E60). The RSP guide's multiply pseudocode distinguishes rounded VMUL* from unrounded VMAC* accumulation; an emulator system-test-derived implementation corroborates this but is not physical silicon evidence. This narrows the numeric-environment and VMACF ambiguity; target runtime RM and raw physical per-op vectors remain unverified. No new search round, saturation claim, hardware access, or measurement.


## Pass 288 — audit latest physical RSP capture against Tick certification

The current raw candidate file hashes to the source hash embedded in Tick’s certification summary; it records 16 K plus 16 V physical DPC_CLOCK stamps with zero lost samples, plus a successful 128-token T75/255-guard G3 run (E61). The ROM hash differs from selected G5L2. Current certification uses the capture only in assumed-serial inclusive command envelopes, adds zero exclusive prices, and remains false with 2,152 unsupported events/nine omissions. This corrects the scope of prior physical-receipt wording but does not establish G5L2 costs or parity. No hardware was accessed.

## Pass 289 — recover exact-G5L2 physical outputs and memory guards

A bounded read-only inventory of 273 private working `inputs.json` records found two previously missed receipts whose ROM and ELF hashes match the selected G5L2 manifest exactly. Raw B1/B2 SRAM envelopes validate CRC and contain 128 telemetry rows each; both results report physical execution, zero expected-token/CRC mismatches, 255/255 heap/stack guard checks, and sampled 7,579,648-B high-water (E62). This establishes reported physical-run success for a manifest-matched G5L2 image and one T75 output match to the pinned CPU oracle, correcting prior “no exact G5L2 receipt/run” claims; no console ROM readback is available. The measured sample is below configured thresholds but is once-per-token, not a continuous occupancy census; kernel-level operation counts, per-op silicon vectors, runtime FCR31, broad quality and exclusive Tick costs remain unresolved.


## Pass 290 — resolve DNN64 exact-origin archive lookup

Opened the official Software Heritage API/client documentation and retried exact-origin GETs with documented unencoded path form. The live origin, visits, and latest-visit endpoints all returned the same explicit `NotFoundExc` for `https://github.com/Wheest/dnn64` (E63), resolving the earlier no-readable-response gap. This bounds the archive finding to that exact origin at lookup time; aliases and alternate archives remain possible, and the reason for absence is unknown. No semantic candidate or implementation evidence was recovered, so this is conclusion-confirming rather than saturation: DNN64 source remains unavailable for direct mapping/provenance comparison.


## Pass 291 — bound DNN64 by Software Heritage author-origin search

The official SWH origin-search API returned 41 origins for the author namespace, including unrelated repositories and two RSP projects, but no DNN64 origin (E64); exact canonical, `.git`, and lowercase-owner lookups returned NotFound in E63/E64. This corroborates that the DNN64 implementation source is not discoverable through this live archive's queried author origins, while leaving alternate accounts/origins and archive mirrors possible. The standalone DNN64 query timed out and is indeterminate. No implementation was recovered, so this does not resolve the mapping/provenance comparison.


## Pass 292 — correct pagination and narrow DNN64 archive lookup

Re-audited the live SWH origin-search response schema and found pagination links: prior Pass 291's 41-result `Wheest` page was not a complete author-origin set; further retrieval was rate-limited. Corrected E64 to retract completeness. A direct case-insensitive `Wheest/dnn64` URL-substring search returned an empty array (E65), while exact origin variants return 404 (E63); broad `dnn64` search returned 127 rows across three pages then HTTP 429, so it is incomplete and too broad to establish absence. Current supported claim is bounded: SWH has no registered exact canonical origin and the exact owner/repository substring query returned no result at lookup time. Alternate origins/copies remain unresolved.


## Pass 293 — recheck DNN64 canonical GitHub source and author inventory

Current read-only GitHub REST calls again returned 404 for `Wheest/dnn64`; all four pages of the author's public repository inventory (92 repos) contained no repository named `dnn64` (E66). This confirms bounded current public unavailability independently of SWH, but does not resolve whether the project source is private, renamed, deleted, or mirrored. The author's 2025 OSS listing is not itself evidence of a source repo or later implementation state. DNN64 remains non-transferable as direct implementation evidence without source recovery.


## Pass 294 — audit latest first-party DNN64 status and physical-run claims

A targeted five-query current-web sweep found no later DNN64 console run receipt or primary statement of a real-device result. Opened Perry Gibson's current posts index and OSS page, Part 1, and RSPL example repository (E67): index dates DNN64 Parts 1–4 in Feb–Jul 2024; Part 1 explicitly labels its sample emulator execution and says real hardware was unavailable then. The author still lists DNN64 in 2025, but the canonical repo remains unavailable (E66), and RSPL example code is not a physical receipt. This bounds available first-party evidence, without excluding unindexed/private later activity. No new physical validation evidence changes the DNN64 transferability conclusion; exact current Tensor64 parity, callback map, memory and Tick evidence remain open.


## Pass 295 — inspect exact physical-run verification stages

Source/log cross-check clarifies that the secondary `verify_rom_sha256` field hashes the SD-bank verifier ROM, not a target ROM readback (E68). B1 has a physical bank-chain/extent/hash receipt and a separate target upload log. The current source orders bank verification before target upload, but the historical runner script is not hash-pinned, so its exact sequence cannot be attested from source alone. Target identity remains host SHA/preflight plus upload log and guest build ID, not console ROM readback. No external device access or rerun.


## Pass 296 — inspect current RSP per-op test-ROM mechanics

Current upstream `nemu64-test` VMULF/VMACF sources assemble instructions, initialize DMEM, launch the RSP by SP PC/status MMIO, read back results/accumulator slices, and compare against literal expected vectors (E69). This is technically suitable physical-silicon stimulus, but its README directs users to emulator runs and provides no physical vector provenance (E72). A separate current first-party diagnostic-ROM author reports a broad RSP chip test passed on one physical NTSC console, but no per-op vectors or output capture are published while several v0.1.6 behaviors still await console validation (E74). Its expected arrays are source constants, not published silicon-capture outputs; no physical device/run log is documented, and no device was accessed. This sharpens the next evidence requirement to a hash-bound ROM plus raw console output for per-op edge cases; existing Tensor64 G5L2 end-to-end match does not substitute for those vectors.


## Pass 297 — examine current physical-timing reports in the RSP test harness

An open PR in `nemu64-test` reports its CPU/cache/RDP timing tests stabilized on PAL and NTSC real consoles, with some expected timing values adjusted to match real-hardware observations (E70). This is first-person maintainer/contributor reporting, not a raw run receipt; the PR is unmerged, contains no identified console or captured output, and does not cover Tensor64-specific RSP callback or service costs. An open issue also identifies a test that measures a TLB miss instead of its intended address-error exception (E70), so test coverage must be validated case-by-case. The findings modestly increase confidence that the test ROM's timing suite has some physical use, but do not close per-op RSP silicon vectors, exact Tick prices, or Tensor64 parity.


## Pass 298 — inspect proposed cache-timing stimulus and boundary

Open `nemu64-test` PR #26 supplies a proposed CPU CACHE timing regression harness: 12 selected base-operation cases, setup outside the measured section, two-run repeatability check, and hard-coded expected cycle counts (E71). The PR describes emulator-cycle validation, not a published physical-console measurement. It improves understanding of a possible test protocol but does not produce Tensor64 cache/DMA/sync Tick prices, inclusive-to-exclusive decomposition, or RSP op costs. Numerical parity, dynamic operation mapping, transient memory peak, and Tick certification gaps remain unchanged; this pass does not establish saturation or a no-change pass.


## Pass 299 — qualify the RSP test corpus as stimulus, not silicon oracle

The deprecated `n64-systemtest` upstream README explicitly directs users to run the ROM in an emulator; it does not document physical execution or say its VMULF/VMACF constants were captured from silicon (E72). This narrows the evidence claim: the corpus can be used as hardware stimulus, while its expected vectors remain unproven as physical oracle. It does not negate the separate contributor report of real-console timing adjustment in `nemu64-test` PR #27, which is not an RSP vector receipt. Need raw per-op console outputs and provenance bound to the exact test ROM; no device was accessed. Topic conclusions remain unsaturated; one pass is not a no-change pair.


## Pass 300 — reconcile current Lever 8 v2 certification totals

Read the current v2 summary and its linked report rather than relying only on the earlier certificate reference (E73). The report preserves `certified=false`, 69,775 priced, 22,062 catalog-unpriced, 2,152 unsupported events, and nine omissions; importantly, six physical captures contribute 320 conditional CPU-bracket events but explicitly provide no exclusive CPU or RSP/SP-DMA utilization. The diagnostic priced-only replay (794.083 ms) and conditional serial replay (1,759.556 ms) both exceed the 777.092-ms reference by different amounts and carry explicit warnings, so neither can impute missing exclusive prices. This confirms Tick evidence is richer than a simple “no physical capture” account but remains non-certifying; compute/RSP/SP-DMA/cache/sync exact-boundary prices and graph completeness remain open.


## Pass 301 — locate independent physical RSP diagnostic report

A current independent N64 repair diagnostic suite publishes a release README with a first-party report that its v0.1.0 broad RSP chip test passed on one NTSC console (E74). This materially narrows the physical-validation gap: some RSP diagnostic did pass on hardware. It does not provide per-instruction outputs, test vectors, exact test-ROM hash for that historical session, accumulator/flags, console ID, or proof that the RSP test in the current v0.1.6 ROM is identical to the tested v0.1.0 code; the README says some v0.1.6 behaviors still await console validation. Thus it cannot validate Tensor64 VMULF/VMACF/reciprocal parity or fill Tick costs. Require historical hash-bound raw per-op console receipt for silicon vectors. No device was accessed.


## Pass 302 — inspect the reported physical RSP oracle mechanism

The emulator author's public repo reports EverDrive USB RSP hardware verification, and the linked recorder's first-party C/assembly implements host-driven instruction/operand injection with returned vector results, accumulator slices and flags across 16 element settings (E75). This upgrades the available physical-validation route from “suitable ROM stimulus” to a source-inspectable instrument for per-op observations. However, no public input/output corpus, identified-console run receipt, immutable tool/ROM binding, or instruction coverage is published; the related public test suite itself marks detailed RSP/VU tests TODO. This does not close Tensor64 silicon parity, but sharpens next evidence to a captured, build/ROM-bound recorder corpus for the exact G5L2 ops and edge cases. No device was accessed.


## Pass 303 — audit state isolation in physical recorder

The EverDrive recorder returns raw output state across all element values, but source shows the 16 executions are sequential and does not reset the accumulator between slots (E76). Therefore it is a useful physical oracle mechanism only with instruction-state-aware interpretation; naive independent-vector comparisons can be invalid for accumulating operations. This adds a concrete test-protocol requirement—reset or model accumulator/flags between cases—without changing the underlying need for hardware captures. No device was accessed; broader conclusions remain unsaturated.


## Pass 304 — recheck DNN64 hardware-provenance boundary

Opened the original author’s Part 1 directly: on 2024-03-12 the author says he did not yet have access to real N64 hardware and planned initial emulator development (E77). The live author index currently shows the DNN64 technical series ending with Part 4 on 2024-07-01; neither fact establishes the later state or contradicts any later reported console activity. This independently grounds the initial-emulator-only period while leaving the public source/archive, later hardware evidence, Tensor64 transferability, and all other unsaturated topics open. No new saturation claim.


## Pass 305 — verify the DNN64 result image and current source pointer

The author’s original post directly identifies the epsilon-pass screenshot as an emulator run and says physical N64 testing was still needed; the current OSS page continues to list DNN64 and links the exact `Wheest/dnn64` URL, which presently returns 404 (E78). This tightens the evidence boundary around the visible inference result and the public-source locator; it does not prove later hardware never ran or that no mirror/private source exists. The DNN64 archive gap remains unresolved with concrete next evidence: author-provided source/archive pointer or a retrievable authoritative snapshot plus a hash-bound hardware run artifact. All topic statuses remain unsaturated.


## Pass 306 — decision-gap and coverage audit (synthesis of existing evidence)

The evidence supports selected architectural semantics, selected static G5L2 operation/format/placement paths, exact-build sample physical execution, sampled (not continuous) memory high-water, and a non-certifying current Tick model. It does not support owner-level adoption or cost claims. Primary manuals, manifest-selected source/ELF, preserved linker/maps/assets, physical G3/G5L2 receipts, emulator/diagnostic/test repositories, adjacent N64 inference implementations, and the current Tick/CP-SAT artifact have been covered. Recent passes 304–305 added primary DNN64 evidence and changed the boundary of the available-result claim; they are not two consecutive no-change passes, and the global saturation rule remains unmet.

Decision-critical gaps and the next evidence that would resolve them:

| Topic | Current evidence boundary | Next required evidence |
|---|---|---|
| Exact RSP numeric/silicon parity | Manuals and emulator/test expected values describe or test semantics; reported physical broad tests and an instrument exist, but no public isolated per-op receipt covers Tensor64 edge cases. | Isolated, state-initialized physical vectors for the exact G5L2 VMULF/VMACF/VMUD*/VMAD*/reciprocal instructions, including accumulator/flags, with console, firmware/ROM, input and raw-output hashes; resolve FCR31/RM/FS and compiler/stepping context. |
| Active operation map and provenance | Source, relocation and exact ELF establish intended/static paths and binary presence, not every run's execution/frequency; generated transformed source/object lineage is incomplete. | Hash-bound build invocation/generated inputs and exact-image trace/counters for representative workload scenarios, crosswalked to callbacks/opcodes. |
| Numeric safety and workload quality | Packaged-asset range arithmetic, selected clamp disassembly, and 128-record oracle parity support bounded tested cases, not all parameter/workload/trajectory behavior. | Independently reproducible all-asset validator tied to loaded ROM bytes, adversarial long-context/trajectory evaluation, and exact physical outputs against an independently generated full-precision/reference oracle. |
| Data placement and fit | Static overlay maps and two sampled physical highs establish individual fit and successful samples, not continuous/transient occupancy or all scenarios. | Exact-run continuous RDRAM/stack/allocator high-water plus overlay, DMA, cache-coherency/interleaving trace under representative and worst-case workload; bind linker script and launch wrapper. |
| Tick service costs/certification | Current report is uncertified, has unsupported events/omissions, and physical receipts supply only conditional/inclusive/whole-run timing. | Same-image per-event boundary instrumentation for CPU submit/flush/sync, RSP compute, SP-DMA and cache services; exact event-to-graph-row crosswalk and complete graph/catalog reconciliation. |
| Adjacent candidates | 64GPT hardware claims are maintainer-reported and artifact provenance incomplete; DNN64's displayed result is emulator-only and the author's current source link returns 404; Wayback exact-URL checks found no captures for five queried repository/README URLs, while a nested-path prefix query timed out. No universal archive absence is established. Neither candidate yields transferable Tensor64 costs. | Independent build-bound hardware/user artifacts for 64GPT; author-supplied DNN64 source/archive or readable authoritative archive origin and later hardware receipt. |

The DNN64 Software Heritage check is now a bounded primary API result, not a timeout: documented case-insensitive substring searches for `Wheest/dnn64` and `github.com/Wheest/dnn64` returned empty lists, and exact origin lookup returned 404 (E84). Broad `Wheest/` search returned other author repositories, including live RSPL examples (E83), showing the query did not fail wholesale. This remains a scoped negative only, not universal archive absence. The adjacent RSPL examples document accumulator-order hazards, byte-lane conversions, DMA/local-state placement and dynamic scratch partitioning, but no captured console receipt and no DNN64 code (E83). Author pointer/alternate mirror and physical run provenance remain missing. Each topic remains unsaturated; do not mark Done.


## Pass 307 — extend adjacent implementation evidence with exact non-transfer boundary

A current open-source N64 transformer repository provides a concrete CPU/RSP split and memory map: float32 CPU, ROM weight storage, RDRAM KV/scratch, and RSP int16 activation plus VMADH/48-bit accumulation with CPU float16 scaling and RSP DMA (E79). The repository explicitly limits shipped-model/RSP performance and parity to ares; its earlier physical-video claim is a separate Q8 scalar build, and it documents withdrawing a broken ~60 tok/s counter. This materially improves comparison evidence but does not close any Tensor64 dynamic, silicon, or Tick claim and does not validate the independent 64GPT claims. Source category expanded; all decision topics remain unsaturated.


## Pass 308 — bound the independent RSP-oracle evidence

RustyN64 reports its emulator's RSP-category `n64-systemtest` gate passing and documents concrete per-op findings, but labels the result as emulator execution of an oracle ROM; the upstream test README likewise directs users to run the ROM in an emulator (E80). This corroborates that a second implementation can reproduce the public suite and captures specific expected-vector-derived behavior, but does not demonstrate that those expected vectors were captured on physical silicon. No per-op raw N64 capture or current Tensor64 parity/cost claim follows. This pass clarifies source provenance, not an advance toward silicon saturation; all decision topics remain unsaturated.


## Pass 309 — distinguish physical test-ROM availability from per-op receipt

A second primary repository, Peter Lemon's bare-metal N64 project, includes an RSPTest tree and its maintainer reports testing on a real N64 through 64drive, while allowing emulator use as well (E81; related catalog entry S80). This adds another feasible physical testing path, not case-level hardware output provenance: no per-op vector receipt, ROM/run hash, console identity, or capture was present on the opened page. Clone failure was transient and was not treated as a negative result. Per-op silicon parity remains unresolved; the candidate still needs an identified physical run and vector-level captured output. Other decision topics remain open and unsaturated.


## Pass 310 — bound DNN64 source-archive checks without overclaiming absence

The author's current open-source page still points to the DNN64 GitHub URL, but that link returns 404. Internet Archive availability checks returned no captures for the exact repository URL, slash variant, HTTP variant, README blob URL, or raw README URL; the exact CDX lookup was also empty (E82). This establishes a bounded archive search result, not universal absence. The wider prefix query timed out; next evidence is a successful bounded/paginated CDX prefix result or a direct author-provided source/archive pointer. The DNN64 code-dependent comparison stays unresolved, as do all unrelated decision topics.


## Pass 311 — current author RSPL examples and scoped DNN64 SWH lookup

A five-query sweep found the author's live `rspl_examples` repository, with primary source code that illustrates int8/int16 RSP arithmetic, output packing, DMA between RDRAM and RSP-local state, accumulator-order hazards, and partitioned/dynamic scratch data placement (E83). A scalar host comparison and `rspq_wait` are present in the driver, but no captured result proves this ran on physical hardware. This adjacent work improves the map of practical RSP numeric and placement hazards but does not provide DNN64 source or transfer costs/parity to Tensor64. Official Software Heritage API documentation defines the search as case-insensitive URL-substring search; exact DNN64 substring searches returned no origin and exact origin lookup returned 404, while the broad author query returned other RSP origins (E84). The result bounds the archive search without claiming global absence. Pass 312 independently checked the adjacent shift-order issue against transpiler source and the SGI guide: vector `>>` lowers to VMUDM/VMUDL (and 32-bit multiply-family sequences), which modifies accumulator state before a subsequent `+*`; this validates the static mechanism without a hardware result. Version limitation: the inspected JS source is commit `ba644a3`, but the repository README identifies its C++ port as actively worked on, and that tree was not present in the fetched checkout; production-version code-generation parity remains open. All decision-critical topics remain unsaturated; no saturation, M1/M2, integration or owner decision is claimed.


## Pass 312 — verify the adjacent RSPL accumulator hazard at source and ISA levels

The RSPL example's claim that an intervening shift can corrupt an accumulate sequence is supported by the transpiler's inspected vector lowering: signed `vec16 >>` uses VMUDM and logical shift uses VMUDL, both multiply-family instructions; the SGI manual specifies the multiply-family accumulator behavior, and RSPL documents `+*` as the special operator that preserves accumulated state. This substantiates the static mechanism, not the example's physical output, exact silicon parity, or Tensor64 costs. The observed source tree is JS commit `ba644a3`; current active C++ transpiler correspondence remains unresolved because the checked checkout did not contain that tree. This adds a concrete implementation-level numeric hazard and a version-provenance gap. All topics remain unsaturated.


## Pass 313 — inspect exact RSPL assembly and resolve no VSAR evidence conflict

The checked-in example assembly directly shows `ComputeWrong` performing a VMUDM byte-unpack after VMUDH and before VMADH; `ComputeCorrect` moves those unpack multiplications before the VMUDH/VMADH pair. This confirms the intended instruction-order correction at source level, but not output from physical hardware. The result surfaced a primary-source conflict: SGI's guide says VSAR writes the accumulator from `vs`, while the Cxd4 source and N64brew RSP reference treat VSAR as a read-only accumulator extraction. The SGI guide's general rule also says other VU instructions do not change the accumulator. Until physical targeted evidence or an authoritative erratum resolves this internal/manual-vs-implementation discrepancy, corrected sequence hardware behavior remains unresolved. No output capture/console receipt appears in the example driver. All topics remain unsaturated.
