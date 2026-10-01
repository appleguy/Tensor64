# Tensor64 research log

## 2026-09-30 — project initialization

### State

- Initialized the private `appleguy/Tensor64` repository.
- Preserved the original project brief at `docs/PROJECT_BRIEF.md`.
- The workspace is an M2 Ultra Mac Pro (arm64); Ares is installed natively.
- At the initial project checkpoint, the native MIPS GCC toolchain was complete but SDK integration and ROM benchmarks were pending. The later first-native-ROM entry below records their completion. An x86-emulated container attempt failed inconsistently and was stopped; it will not be used for benchmark results.
- Model configs and HF revision metadata have been snapshotted for the public candidates. Several Meta/Google model repositories gate the raw config or weights even though their model cards and API metadata are public.
- No architecture or inference runtime has been selected.

### Initial hypotheses to test

1. Vocabulary and output projection may dominate the useful active-weight cost of a very small dense model.
2. Hybrid recurrent/convolutional blocks may lower persistent state and weight traffic, but RSP suitability must be measured rather than assumed.
3. Cartridge capacity alone does not establish an MoE advantage; expert fetch latency, routing, staging, and reuse determine whether sparse capacity is useful.
4. Matched miniature descendants are required before attributing language-quality differences to architecture.

### Next evidence

- Source-derived config and component accounting for the named current models.
- N64 CPU/RSP/emulator/storage capabilities and reproducible benchmark route.
- Prior-art audit of Legend of Elya and Colibri.
- A shared comparison protocol for any local checkpoint evaluations.

## 2026-09-30 — first architecture and hardware synthesis

See [the Phase 0 first report](PHASE0_FIRST_REPORT.md) for the evidence table and assumptions. Main update: SummerCart64 SD-sector commands can stage model pages at a selected cartridge address, so its 64 MiB SDRAM is a bank/window capacity rather than a hard limit on total checkpoint bytes. The per-token active weight traffic and real cartridge-to-RDRAM rate remain the limiting quantities to measure.

Current experimental shortlist is LFM2-style convolution + sparse attention and a deep/thin GQA Transformer, trained as matched small descendants with a deliberately smaller tokenizer. The released Granite Mamba2 and Qwen3.5 DeltaNet checkpoints demonstrate that hybrid state is not automatically small: their published-size recurrent state is too large for N64 RDRAM. A miniature sparse model remains a required control, not a presumed winner.

The prior-art audit found useful emulator results in Legend of Elya and weight-ownership/prefetch contracts in Colibri. Those findings influence the benchmark plan but do not select Tensor64's model architecture. All Elya timing values are Ares emulator results, not physical N64 measurements.

## 2026-09-30 — emulator timing fidelity

The live CEN64 `master`/`HEAD` still resolves to `e0641c8452a3ae8edcd2bf4e46794bb4eaafc076` (checked 2026-09-30). CEN64 calls itself cycle-accurate and models VR4300 cycles, making it a candidate for scoped CPU/core timing experiments. Its PI timing is explicitly heuristic (`bytes_to_copy / 2 + 100`, “Assume ~2 bytes/clock?”), and PI DMA data is copied wholesale on completion rather than incrementally. The inspected RI/RDRAM paths are direct reads/writes; that inspection does not establish a realistic arbitration/contended-bandwidth model. See [CEN64 PI](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/pi/controller.c), [RI](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/ri/controller.c), and [VR4300](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/pipeline.c) source.

Use Ares as the practical libdragon functional emulator and for reproducible guest-side CP0/VI comparisons. Ares is recommended by libdragon for homebrew hardware compatibility and focuses on accuracy/preservation, but is not documented as cycle-accurate. Thus Ares timing is emulator evidence. CEN64 can be investigated for selected CPU/core timing cross-checks; neither emulator supports a validated end-to-end performance prediction of Tensor64 plus the SC64 SD→cart→PI→RDRAM path. Representative costs, especially DMA, contention, and streaming, need physical N64+SC64 calibration before performance rankings are treated as predictive.

The conclusion was reviewed by GPT-6.1 Sol against this source summary. It agreed with the boundary and advised phrasing the RI/RDRAM finding as “does not establish realistic arbitration” rather than asserting arbitration is wholly absent.

## 2026-09-30 — first native ROM benchmark capture

The native libdragon integration produced a bootable ROM and completed an Ares v148 run on macOS/arm64. ROM SHA-256: `9f15ac39af456a5feeafa916ac367263bf670a3381b86d9f7a195bab76fe00ec`. The raw guest log and reproducible summary are in [`benchmarks/n64/results/`](../benchmarks/n64/results/); `summarize_results.py` derives medians from the `T64BENCH` records.

Guest-counter observations (46.875 MHz as reported by libdragon):

- Scalar VR4300 C signed-INT8 dot: approximately 0.985 million MAC/s for each 65,536-MAC sample, with five N shapes and distinct operand slices. This is a compiler/code-shape Ares baseline, not an optimized GEMV or physical N64 rate.
- CPU FP32 vs RSP Q16.16 4×4 transform proxy: median 423,620 vs 71,454 guest ticks for 32,768 MACs (5.93× interval ratio). It is not a matched quantized comparison: arithmetic formats differ, the timed RSP interval begins after input DMA, and sanity/correctness covers one input.
- RSPQ transfer commands with wait: roughly 1.5k ticks for 32–512 bytes; dispatch and synchronization dominate these tiny requests. Do not treat these as standalone raw-DMA latency or scale them linearly to a tiled kernel.
- PI ROM→RDRAM: 5.19 MB/s at 4 KiB, increasing to approximately 5.26 MB/s for 64 KiB–1 MiB. One distinct offset exists for a full 1 MiB read. This is Ares guest timing of an ordinary ROM path and does not measure SC64 or hardware contention.

GPT-6.1 Sol reviewed this evidence distillation and agrees that neither model architecture nor RSP-vs-CPU execution should be selected from these data. It ranked a matched tiled INT8 GEMV as the highest-value next measurement. Its requested controls now appear in [`PHASE0_DECISION_MEMO.md`](PHASE0_DECISION_MEMO.md): exact int32 output/accumulation semantics and full-vector oracle checks; scalar and optimized CPU paths with disassembly; cache coherency and ownership accounting; sustained multi-matrix schedules; an actual DMEM workspace budget; and projection-, FFN-, and vocabulary-head shapes. The evidence could choose provisional kernels/tiles, but could not rank architecture quality, predict hardware speed, or settle INT4 and PI streaming.

The executable model-cost calculator now accounts for untied embedding lookup as a single row, attention MACs using query width, LFM2/Granite convolution history, KV append, and explicitly named modeled state traffic. Source-model matrix totals match the published unique counts within 0.04%. A hypothetical scaled descendant grid remains illustrative; it is not a trained quality ranking or throughput prediction. Details and limitations are in [`MODEL_COST_CALCULATOR.md`](research/MODEL_COST_CALCULATOR.md).

### Next evidence

1. Matched tiled CPU/RSP INT8 GEMV across candidate input/output shapes, with correctness/checksum and full-path plus component guest-counter intervals.
2. The same ROM on physical N64, followed by SummerCart64 SD staging and cartridge PI measurements if hardware is available.
3. Matched training miniatures for deep/thin GQA and convolution + periodic GQA. Keep tiny sparse routing as a separate control.
4. Revisit scale, runtime, and architecture only after hardware and model evidence support a decision.

## 2026-09-30 — matched tiled INT8 GEMV capture

The ROM now compares CPU and RSP GEMV for 64×64, 384×128, 512×128, 128×512, 256×256, and 8,192×256 shapes. It uses five signed input patterns per shape, including all −128 weights with activations −128 and +127. An independent int64 oracle compares every output value; all 30 records report zero mismatches across CPU INT8, scalar/unrolled INT16, cached-alias CPU, and RSP paths.

The RSP runs all output tiles in one RSPQ command, loading the activation once and using 2 KiB weight tiles. Its full invocation interval includes activation ownership invalidation/preparation, dispatch, activation and weight DMA, tiled compute, output DMA, and wait. The fixture matrix is stored as INT8 but widened in full to INT16 outside the timed interval. Therefore the capture answers a dense GEMV executor question under Ares, not packed low-bit throughput.

Final raw log: [`ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log). Derived report: [`ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md). ROM SHA-256: `9977f140aeda4d51d2a005b47fed8270b885dfdb445f447e6f840b8a8e81b2f4`. The clean capture reports 8 MiB RDRAM with an Expansion Pak and no Ares cache-coherency or memory-size warnings. The ROM checks for the Expansion Pak and skips the 8K head when only 4 MiB is available; a full 4 MiB run has not yet been captured.

Ares five-sample medians put the uncached INT8 CPU path at 2.67×–4.61× the full RSP invocation ticks across the six shapes. This is an emulator-only observation and supports only a provisional dense-GEMV RSP assignment in the Ares prototype. It does not rank architecture quality or predict console throughput. Cached-alias CPU values were recorded with ownership invalidations but remain emulator-specific; they do not select a physical cache policy.

During bring-up, the first multi-tile command hung because its DMA helper's `jal` replaced the RSPQ return address. The kernel now saves/restores `ra` around helper calls and all output tiles run within one RSPQ command. Subsequent Ares cache warnings were traced to switching buffers from cached-alias reads back to uncached writes; invalidating aliases before those writes and at the initial ownership boundary removed them. The 8K head demonstrates the Expansion Pak memory requirement, not a 4 MiB fit.

The built RSP ELF gives an exact DMEM data image: `_data_start=0xa4000000`; shared RSPQ data through `_ovl_data_start=0xa4000200` is 512 B; the overlay header is 32 B; `GEMV_STATE` is 0xc40=3,136 B, containing a 2 KiB weight tile, 1 KiB activation, and 64-byte output; saved-state end is `0xa4000e60`. Total `.data` is 3,680 B of the 4,096-byte DMEM, leaving 416 B. This confirms the current tile is already included in the 0xc40 reservation. A packed path cannot add a separate packed tile next to the current buffers without redesigning/streaming its scratch.

GPT-6.1 Sol reviewed the distilled measurements and this ELF map. It recommends loading the packed logical tile into existing weight scratch and unpacking one eight-weight vector directly into INT16 lanes, preserving activation/output buffers and initial tile dimensions. For the scale study, begin with per-row scaling, then group length 64, then 32. Apply group scales to each group's partial sum before combining; hold nibble encoding, activation precision, fixed-point scale representation, rounding, and overflow semantics constant across the grid. The implementation should compare quantized arithmetic to an independent integer oracle, and compare numerical error to the floating-point block separately. The shortlist remains deep/thin GQA versus short-convolution + periodic GQA, with a tiny sparse storage control; no architecture or runtime is selected.

### Next evidence

1. Specify and benchmark packed signed INT4 with an explicit scale-group grid, CPU and RSP paths, and full-path ownership/dispatch costs.
2. Add the complete width-128 SwiGLU FFN block, including gate/up/down projections, scales, activation, intermediate movement, and output consumption.
3. Reconcile packed resident layout and complete-block temporaries with 4 MiB and 8 MiB RDRAM budgets.
4. Run the same ROM on physical N64+Expansion Pak+SummerCart64 if hardware is available; measure CPU/RSP, PI, SD staging, and useful overlap separately.
5. Train/evaluate matched miniature dense GQA and short-convolution + periodic GQA after kernel costs are sufficiently characterized.

## 2026-09-30 — initial packed INT4 scalar-decoder capture (historical)

The first packed INT4 implementation is complete and captured under native macOS/arm64 Ares v148. It uses signed two's-complement nibbles from −8 through 7, lower/even input columns in the low nibble, signed INT8 activations widened to INT16, and non-saturating int32 accumulation. The CPU unpacks scalar nibbles; the RSP currently extracts packed fields in GPRs and writes eight lanes through MTC2 before each vector dot. The packed kernel reuses the existing 2 KiB DMEM weight scratch; its data image remains 3,680 of 4,096 bytes, leaving 416 bytes.

The 4 MiB run reports `rdram_bytes=4194304`, Expansion Pak absent, a completion marker, and zero cache/memory warnings. All 30 CPU/RSP shape-pattern results match the independent int64 oracle. The 8K×256 output head contains 1,048,576 packed bytes and completed as 32 commands of 256 rows. This establishes that the benchmark head working set fits the Ares 4 MiB map, not whole-model residency or physical-hardware performance. ROM SHA-256: `5d38d74806fab9151d50f9f90fce54fa4259c1fc462799d12aeccb522829cea3`. See the [4 MiB raw capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.log) and [derived report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.md).

Five-sample medians for the packed RSP invocation versus the same-run widened-INT8 RSP invocation are 25,321 vs 11,793 ticks for 64×64 projection (2.15×), 264,956 vs 95,999 for QKV (2.76×), 352,738 vs 127,233 for FFN expansion (2.77×), 330,832 vs 106,768 for FFN contraction (3.10×), and 337,767 vs 113,202 for 256×256 projection (2.98×). Packed RSP tiles transfer 512 bytes versus 2 KiB for the widened-INT8 tiles. That is one quarter of the current RSP tile payload and half the bytes of compact INT8 source weights. The current scalar decoder is the leading suspected cause of the slowdown, but decode cost has not yet been isolated. The CPU packed path is about 1.8× slower than CPU INT8. Per-row/group scales, activation requantization, SwiGLU, and complete-block timing remain unmeasured.

The 8K INT4 head's total is 10,775,551 guest ticks (229.878 ms) over 32 commands. A full-head INT8 ratio is intentionally not reported: the earlier INT8 head uses one command, while the packed head is segmented to respect the RSP wait bound. A fair head comparison requires an equivalently segmented INT8 capture.

GPT-6.1 Sol reviewed this result distillation and recommends one bounded vector-based nibble-decoder experiment before implementing the full block. Hold tile dimensions, activation format, accumulation, and dispatch fixed; measure both data-resident decode+dot and complete invocation. Check all nibble values, mixed-sign/cancellation patterns, boundary columns, DMEM use, and peak RDRAM. Use in-place backward expansion only once as fallback if vector register unpacking proves awkward, then proceed to scales and the complete FFN instead of open-ended tuning.

### Next evidence

1. Implement and measure the bounded vector-decoder experiment on projection, FFN expansion/contraction, and an equivalently segmented head comparison.
2. Add per-row scales, then group64 and group32 with the integer arithmetic contract held fixed; separately measure numerical error against an unquantized miniature.
3. Build the full width-128 SwiGLU block with scale epilogues, activation, product, requantization, intermediate movement, down projection, and output consumption.
4. Run on physical N64+Expansion Pak+SummerCart64 if the hardware is available; do not translate emulator counters to console speed.

## 2026-09-30 — packed INT4 decoder gate closed (initial matched-shape capture)

The bounded decoder comparison is complete. The retained RSP candidate still extracts each raw four-bit value through GPR operations and eight `mtc2` lane writes, then sign-extends in vector registers using `VOR`, `VLT`, and `VMRG`. Raw nibble `x` maps to signed `x` for `x<8` and `x-16` otherwise; the implementation uses `x | 0xfff0` for the negative branch. VCO is cleared at command entry. The packed tile remains in the existing weight scratch. Vector multiply pseudo-ops such as `vsll8`/`vsra8` were rejected because the macro expansions use multiply instructions that overwrite the accumulator. Backward in-place expansion was correct but slower in Ares. No further decoder tuning is planned at this gate.

Initial clean capture used to close the decoder gate: [raw Ares v148 log](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-vor-select-final-8m-2026-09-30.log), [derived medians and provenance](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-vor-select-final-8m-2026-09-30.md). Native macOS/arm64, libdragon `e356bf3`, GCC 16.2.0, 8 MiB RDRAM with Expansion Pak. ROM SHA-256: `4b2b8ab4afe270e7da02191dc95f5fc8855c8edc6fab531326694433007562dc`; log SHA-256: `ca4b3ec100c3a765aa9035f05d8e53c87c4f53225409ef8aecd78c4c7e7df2f3`. The completion marker is present; no cache/memory warnings; all 30 shape/pattern correctness records show zero mismatches against the int64 oracle. This capture's INT4 head has 32 commands; its INT8 head has one command, so the head ratio below is not comparable and is superseded by the corrected capture recorded next.

Five-sample medians for the five common-shape packed INT4 RSP invocations versus same-run widened-INT8 RSP invocations in this capture are 25,021 vs 11,794 ticks (64×64, 2.12×), 260,891 vs 96,020 (384×128, 2.72×), 347,361 vs 127,233 (512×128, 2.73×), 324,856 vs 106,795 (128×512, 3.04×), and 331,985 vs 113,202 (256×256, 2.93×). The 10,591,764 vs 3,542,645 tick head values are preserved as timings but should not be ratioed: INT4 uses 32 commands while INT8 uses one in this capture. For those five common shapes, INT4 moves half the INT8 source-weight bytes but takes 2.12–3.04× as many Ares guest ticks. These are emulator counters, not physical N64 timings.

On separate 4 MiB captures, the VOR/VLT/VMRG candidate had 1.4–1.8% lower medians on shared shapes than the initial scalar decoder. Treat that small difference as suggestive only, not a paired same-run result or a silicon speedup. The final data image is 3,712/4,096 bytes, leaving 384 bytes; it adds 32 bytes of vector constants to the earlier 3,680-byte layout. This is a hard workspace constraint, not 384 bytes assumed available for scales.

GPT-6.1 Sol first reviewed the focused result distillation and recommended closing the decoder search, retaining this correct candidate provisionally, and keeping widened INT8 as the performance control. A subsequent GPT-6.1 Sol Medium review recommends FP32 per-row weight scales in RDRAM plus a CPU COP1 epilogue as the first reference gate, with fixed-point/RSP epilogue only if measured CPU cost justifies it. This isolates the scale/activation contract before the intermediate format is selected. Use round-to-nearest, ties-to-even; for all-zero weight rows choose `s_w=1` and all-zero quantized weights so the contribution is zero and output is bias. Check integer dots against int64 exactly; separately compare FP32 conversion, `dot*s_w*s_x`, and bias to a higher-precision reference. The tested K≤512 dot bounds remain below the 2^24 precision limit for int32-to-FP32 conversion.

For a possible fixed-point RSP follow-up, Sol proposes one existing row tile and shared int16 output scale `s_y`, a positive signed-int16 multiplier `m/2^r`, full int32 dot multiplication via signed-high/unsigned-low 16-bit limbs, explicit ties-to-even for negative values, and saturation only after rounding. Reject scale/bias encodings that could overflow; report encoding error separately from quantization error. Eight rows of multipliers, shifts, and 64-bit bias containers consume 96 B before alignment, within the 384 B theoretical remainder only if linked DMEM and scratch lifetimes confirm it. Compare identical consumed outputs and include metadata transfer/coherency in timing. The SGI [RSP Programmer's Guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf) specifies signed 16×16 vector products and a 48-bit accumulator; the NEC [VR4300 User Manual](https://hack64.net/docs/VR43XX.pdf) describes its COP1 FPU sharing execution hardware with integer operations. These capabilities guide the experiment but do not predict Ares or silicon timing.

The microblock still needs explicit intermediate activation format, SiLU approximation, gate multiplication, and down-projection requantization. Compare each stage to an independent integer reference, and compare complete-block error separately against floating point. Time complete output consumption with handoffs, coherency, intermediate movement, and synchronization; include peak RDRAM and updated DMEM. The Sol recommendation does not select quantization quality, architecture, or physical performance.

### Next evidence

1. Implement the FP32 per-row reference and CPU COP1 epilogue with explicit scale, ties-to-even, all-zero-row, activation-scale, and bias semantics; retain INT8 as the matched performance control.
2. Check the int32 dot exactly, then measure FP32 dequantization and output consumption separately from complete-block quantization error.
3. Build the width-128 SwiGLU block after choosing its activation, SiLU, multiply, and requantization contract; track timing, DMEM, and peak RDRAM.
4. Consider fixed-point/RSP epilogue or group64/group32 only if per-row measurements justify their added complexity.
5. Run physical N64+Expansion Pak+SummerCart64 calibration if available; otherwise keep results explicitly marked Ares.
6. Use complete-block costs and matched miniature model evidence to refine the shortlist, still without choosing architecture/runtime prematurely.

## 2026-09-30 — corrected matched-head capture and GPT-6.1 Sol Medium review

The initial nominal final capture above had unequal head command schedules. The corrected native macOS/arm64 Ares v148 capture rebuilds and runs both 8K×256 heads as 32 commands of 256 rows. It reports 30 INT4 shape/pattern correctness records with zero mismatches, a completion marker, zero Ares warnings, and 8 MiB RDRAM with Expansion Pak. ROM SHA-256: `d2ecf44b2568063a983d7f17fc58a6428de130702afcdd7e11f3e0d67f25585f`; log SHA-256: `5ff507dd2529655880c1a71ce8d2692ee18e052e7009704790bf355992e073a3`. See the [corrected raw capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log) and [derived report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.md).

Corrected five-sample medians are 24,997 vs 12,005 ticks for projection64 (2.08×), 260,887 vs 96,292 for QKV (2.71×), 347,316 vs 127,473 for FFN expansion (2.72×), 324,834 vs 107,010 for FFN contraction (3.04×), 331,996 vs 113,442 for projection256 (2.93×), and 10,591,890 vs 3,569,797 for the matched 8K head (2.97×). Across all six shapes, packed INT4 remains 2.08–3.04× slower under Ares than the widened-INT8 control. GPT-6.1 Sol Medium reviewed the correction and found that it does not change the gate: close decoder tuning, retain the validated candidate provisionally, keep INT8 as the performance control, and proceed to per-row scaling and the complete block. This remains emulator evidence only.

The updated scale review confirms per-row FP32 scales in RDRAM plus a CPU COP1 epilogue as the first reference. Use symmetric weights with `s_w=max(abs(row))/7`, round-to-nearest ties-to-even, and clamp quantized weights to −7…7 while retaining −8 in raw-kernel fixtures. Specify activation quantization/range and all-zero behavior; define the FP32 operation order and compiler contraction policy. Include activation prep, ownership transition, scales/bias, epilogue, and consumption of every output in end-to-end timing. A focused expansion/contraction pair should report exact int64 dot correctness separately from FP32 arithmetic and quantization error. The review also found the RSP GEMV command constructors accepted row counts not divisible by their tile size; both INT4 and INT8 constructors now reject such shapes. Before adding more fixtures, preserve those tile contracts or explicitly pad and trim.

No immediate step needs Astra. A higher-reasoning review would be useful if measured CPU epilogue cost justifies fixed-point/RSP fusion, especially to independently prove limb multiplication, bounds, negative ties-to-even, saturation, and DMEM lifetimes. Astra may also help when the architecture choice must reconcile conflicting matched-quality, memory, emulator, and physical hardware results; it cannot substitute for those measurements.

## 2026-09-30 — FP32 per-row scale GEMV reference

Implemented the first scaled quantized-linear reference on the two width-128 FFN shapes. INT4 uses symmetric per-row s_w=max_abs/7, clamps to [-7,7], and rounds nearest with ties to even; all-zero rows use s_w=1 and zero quantized weights. INT8 uses per-row max_abs/127 and the same RNE rule. The synthetic common activation scale is 1/128 with inputs chosen exactly on that grid, so this isolates weight quantization; production activation calibration remains open. The CPU epilogue executes (float(dot)*s_w)*s_x+bias, stores FP32 output, and hashes every output within the timed interval.

The first [Ares v148 report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-scaled-row-rne-check-8m-2026-09-30.md), [raw log](../benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-rne-check-2026-09-30.log), and [preserved ROM](../benchmarks/n64/results/tensor64-bench-scaled-row-rne-check-8m-2026-09-30.z64) are native macOS/arm64 and use 8 MiB RDRAM with Expansion Pak. ROM SHA-256: 1405af9d9cf9981cf20f4b0517fd5faf42af6f981deffcd7e6b8e4eec397626c; log SHA-256: eb116a80674149d014275ed77926020c2480c8d24120efd31436374cad181ebb. The run completed with zero Ares warnings and 10 shape/sample correctness records. That first timing combined the FP32 epilogue with the FNV output scan; the component-separated recapture below supersedes it for epilogue interpretation.

In that first timing schema, the 512×128 expansion medians were 923,131 ticks CPU packed INT4, 387,365 RSP INT4, and 165,183 RSP INT8 (2.35× RSP ratio); its combined FP32 epilogue and output-consumption interval was 30,384 ticks (0.648 ms). For 128×512 contraction, the medians were 918,827, 359,228, and 141,157 ticks (2.54× ratio); the combined interval was 5,943 ticks (0.127 ms). These values are retained as the initial run record. Because the interval included output hashing, use the component-separated recapture below for epilogue-cost decisions.

CPU INT4, RSP INT4, and RSP INT8 dots match their independent int64 references with zero mismatches; CPU/RSP INT4 output checksums match for all samples. Eight explicit positive/negative ties-to-even cases pass. FP32 arithmetic error rounds to 0.000000–0.000001 output units at six decimal places. Maximum synthetic weight-quantization error is 2.630859 / 1.626953 output units for INT4 and 0.146561 / 0.114927 for INT8 on expansion/contraction. These deterministic fixture errors are not model-quality evidence. The INT4 fixture includes 5 / 2 all-zero rows in the two shapes; ties are exercised in the weight quantizer. INT4 resident weights/scales use 32,768/2,048 B for expansion and 32,768/512 B for contraction. The INT8 control's 65,536-B source weights expand to 131,072 B for the current RSP path, in addition to FP32 row scales.

### Component-separated timing recapture

The revised [report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-scaled-row-components-8m-2026-09-30.md), [raw log](../benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-components-2026-09-30.log), and [ROM](../benchmarks/n64/results/tensor64-bench-scaled-row-components-8m-2026-09-30.z64) use native macOS/arm64 Ares v148, 8 MiB RDRAM, and Expansion Pak. ROM SHA-256: `ac69daef443ae615b4ef6e1f9868c51ddd12b5a6e2525ee0b01a5c5d56b05c62`; log SHA-256: `b8184035ae42269a4104f7de50145773437992983631cd5ec856693aa261e136`. The capture has a DONE marker, zero warnings, zero integer mismatches, matching CPU/RSP INT4 output checksums, and zero mismatches over eight signed ties-to-even cases.

RSP INT4/RSP INT8 complete-path medians are 390,775/168,579 ticks for 512×128 expansion (2.32×) and 359,445/141,730 for 128×512 contraction (2.54×). Timed INT4 scale/bias epilogue loops are 20,669 and 3,388 ticks; FNV output scans are 12,784 and 2,688; cache-alias invalidation calls are 608 and 204. The epilogue loop includes dot, scale, and bias loads, conversion, arithmetic, and output stores. The dot arrays use `malloc_uncached`; RSP writes them and the CPU consumes them through uncached aliases. Consequently, the measured invalidations of their cached aliases are not evidence of necessary deployed handoff work. Removing the epilogue loops at zero replacement cost would imply at most 1.056×/1.010× isolated-path speedups, before any replacement overhead, not a measured full-block gain.

The synthetic row scales are powers of two and activations lie on the 1/128 grid. Thus the observed small FP32 error is fixture-specific and should not be generalized to arbitrary learned scales. Keep FP32 epilogues in the first complete-block reference; judge fixed-point/RSP fusion only from net cost in that block. GPT-6.1 Sol Medium agrees; no Astra review is warranted now. It would become useful for a fixed-point limb/bounds proof or final synthesis if model quality, memory, and physical hardware data conflict.

The GPT-6.1 Sol Medium reviews agree the scale reference is the right next baseline and the corrected head capture does not change the decoder gate. One review caught that both INT8 and INT4 RSP command constructors accepted unsupported row counts that could be truncated or underflowed by the RSP tile loop; both now reject counts not divisible by the K-dependent tile size. This protects later partial-shape fixtures.

### Next evidence

1. Define and implement the full width-128 SwiGLU block, including activation storage, SiLU approximation, gate product, down-projection scales/requantization, and complete output consumption.
2. Compare matched complete-block INT4/INT8 timings with handoffs, coherency, staging, resident weight formats, actual peak RDRAM, and final DMEM layout.
3. Re-evaluate group64/group32 or fixed-point RSP epilogue only if full-block or matched-miniature evidence justifies them.
4. Keep architecture selection open until matched miniatures and physical N64+SC64 data can distinguish the candidates. GPT-6.1 Sol Medium is the review tier now; Astra/higher reasoning could help at fixed-point limb/bounds proof or at final synthesis if measured quality, memory, and hardware results conflict.

## 2026-09-30 — complete width-128 SwiGLU reference captured

Rebuilt the native macOS/arm64 libdragon benchmark ROM after tightening the recorded FP32 operation order to `sigmoid_f32=1/(1+expf(-gate))`, `silu_f32=gate*sigmoid_f32`, and `product_f32=silu_f32*up_f32`. The same ROM was run in Ares v148 with 8 MiB RDRAM + Expansion Pak and with 4 MiB base RDRAM. Both logs have a DONE marker, zero Ares warnings, 10 gate/up/down correctness records with zero int64-oracle mismatches, and zero mismatches in eight explicit signed ties-to-even cases. The ROM SHA-256 is `961b9393b1e1eb8e4365d14cf7b45c40e0640ef6deee111209aaec26f5344d84`; the 8 MiB log SHA-256 is `a47cbb4e205d38ae18ac455d3f538481abd0635bb5d6ae9a6ce0b08ba0a5c0e4`; the 4 MiB log SHA-256 is `8c19b550a6df1594e703e49aefd2de27030ba838062e82ef188cdd4d2f633f50`. See the [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.md), [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.md), and the preserved [ROM](../benchmarks/n64/results/tensor64-bench-swiglu-width128-semantics-final-8m-2026-09-30.z64).

Five-sample medians for the complete width-128 → hidden-512 → width-128 block are 1,217,017 ticks (25.963 ms) for RSP INT4 and 558,846 ticks (11.922 ms) for widened-INT8 RSP at 8 MiB, a 2.18× ratio. At 4 MiB they are 1,217,038 and 558,730 ticks, also 2.18×. This interval includes input preparation, three RSP submissions and waits, three CPU FP32 epilogues, SiLU/product, intermediate max and INT8 requantization, and final output consumption. One-time weight generation/packing and command construction are reported separately. The fixture runs in Ares at 4 MiB, but this is not evidence that a deployed model fits physical base RDRAM.

The three scale/bias FP32 epilogue loops account for 4.31% of the 8 MiB INT4 path and 9.65% of the widened-INT8 path. Their zero-cost removal ceilings are 1.045× and 1.107×. SiLU/product plus max/requantization costs another 10.90%/23.92%; removing it and the epilogues at zero cost would cap speedups at 1.179×/1.505×. These measured boundaries do not predict accelerator gains. Keep the CPU FP32 path as the numerical reference and do not build fixed-point fusion absent representative quality evidence and a meaningful net cost target.

The fixture caveats are material: source weights are integer steps divided by 127 then multiplied by a row peak, which makes INT8 reconstruction nearly exact by construction; the five inputs are related grid-aligned cases plus a zero-input case; biases yield nonzero hidden state on that last input; no intermediate ties, clipping, or zero vectors occurred. The report keeps dot exactness, FP32 arithmetic, stagewise synthetic quantization, and total output comparisons distinct. It also separates one-format payload estimates from the benchmark's simultaneous allocation of both formats and working buffers.

### Next evidence

1. Use trained miniature weights and recorded activation traces; run repeated INT4 and INT8 comparisons on identical inputs.
2. Add explicit intermediate tie, clipping, zero-vector, and range-boundary fixtures, and measure resident one-format memory plus true peak RDRAM.
3. Profile projection/unpack costs. Consider groupwise scales or fixed-point only if representative quality and measured full-boundary costs justify them.
4. Run the same ROM on physical N64+Expansion Pak+SummerCart64 if available; keep Ares results distinct.
5. Keep the architecture/runtime shortlist open until matched-miniature quality and physical calibration support a choice.

## 2026-09-30 — matched miniature comparison completed

Prepared the pinned Salesforce WikiText-103 raw dataset on native macOS/arm64, trained a train-only 8K byte-level BPE, and verified exact decode and UTF-8 byte totals across train/validation/test. Trained dense GQA and short-convolution/periodic-GQA miniatures for three fresh paired seeds (42, 43, 44), 4,883 steps and 10,000,384 presented tokens per run. All pairs used the same saved PCG64 token-start schedule within seed. Test was evaluated only after all final checkpoints and validation histories existed.

Hybrid wins each validation pair by 0.04759–0.08470 nats/token; the mean paired gain is 0.06960 nats/token (sample SD 0.01950). On test, each pair also favors hybrid by 0.05320–0.08693 nats/token, mean 0.07159 (sample SD 0.01707). The hybrid has 3.47% more total parameters, 7.57% more non-embedding parameters, and 22.74% more mixer parameters; its context-128 FP16 KV+conv state estimate is 67,584 B versus 196,608 B dense. GPT-6.1 Sol Medium recommends advancing this configuration provisionally for quantization and N64 feasibility, retaining dense as a control. Three pairs on one short-context WikiText setup do not establish a general architecture claim or physical feasibility.

Full per-seed losses, schedule and checkpoint hashes, data/tokenizer provenance, and source revisions are in the [matched-miniature results report](PHASE0_MINIATURE_RESULTS.md) and [machine-readable record](research/miniature-results-2026-09-30.json). Next: quantify INT4/INT8 retention on the same checkpoints, compare one-format memory and matched deployment costs, feed representative activations into RSP fixtures, then seek physical N64+SummerCart64 calibration. Keep architecture/runtime selection open until these gates are addressed.

## 2026-09-30 — fixed per-row INT8/INT4 retention completed

Ran the frozen weight-only quantizer on all six final checkpoints, validation first and held-out test second with no test tuning. It quantizes rank-2 tensors per output row, leaves RMSNorm vectors and FP32 row scales unquantized, uses symmetric `[-127,127]` INT8 or `[-7,7]` INT4, max-absolute scaling, and ties-to-even. Evaluation dequantizes weights and uses FP32 MLX compute; these are retention and payload estimates, not integer inference or N64 costs. The [miniature results report](PHASE0_MINIATURE_RESULTS.md) contains summary tables; [machine-readable quantization results](research/miniature-quantization-results-2026-09-30.json) records all six seeds on both splits and raw quantization accounting.

On test, dense mean NLL is 4.525411 FP32, 4.525463 INT8, and 4.565427 INT4; hybrid is 4.453822, 4.453914, and 4.495156. Same-checkpoint INT4 adds about 0.0400 nats/token to dense and 0.0413 to hybrid; INT8 adds under 0.0001 mean nats/token. The paired dense-minus-hybrid mean test gap is +0.071589 FP32, +0.071549 INT8, and +0.070272 INT4, with every seed pair retaining the hybrid lead. The hybrid INT4 payload estimate is 1,068,544 B versus 1,030,656 B dense; INT8 is 2,068,480 B versus 1,997,312 B. Estimates include per-row byte alignment, FP32 scales, and FP32 norm vectors but omit runtime and state memory.

GPT-6.1 Sol Medium reviewed the distillation and recommends advancing the hybrid provisionally to packed-weight N64 feasibility while retaining dense as control. The quantized quality result does not remove the unequal-parameter, three-seed, single-corpus limitations, nor does it establish total memory or execution cost. Sol found no need for Astra at this gate; the next decision needs implementation and hardware evidence.

### Next evidence

1. Feed representative miniature activation traces through packed INT4/INT8 fixtures; check exact integer dots and compare complete block output to the ordered FP32 reference.
2. Measure one-format resident memory and complete-block cost including scale handling, intermediate movement, scratch, code, and intended staging.
3. Calibrate on physical N64+Expansion Pak+SummerCart64 if available; retain Ares as screening evidence only and keep architecture/runtime selection open.

## 2026-09-30 — generated qualitative samples and narrowed the first integration path

Generated matched 100-token, top-k samples from the existing seed-42 full-budget dense and hybrid checkpoints using 3-, 8-, and 16-word prompts. They encode to 4, 13, and 18 tokens with the miniature BPE, so prompt plus output fits within its 128-token context. The outputs are mostly incoherent WikiText-style fragments with repetition and corpus markup; they demonstrate that validation/test NLL is not the same as useful assistant behavior. Full examples and checkpoint/tokenizer hashes are in the [sample report](PHASE0_GENERATED_SAMPLES.md). Added reproducible sample generation to the training workflow: each new run records samples at initialization, every 1,000 steps, and the final step, with fixed prompts and logged decoding settings. These are host MLX samples and not N64 runtime evidence.

The user set an approximate target of one token per 10 seconds, wants faster/smaller and slower/larger options eventually, and asked to focus on one path first. GPT-6.1 Sol Medium reviewed the distilled experiment and hardware evidence. It recommends using the short-convolution + periodic-GQA seed-42 checkpoint as a **provisional integration path**, not a final architecture, with INT8 as the initial runtime/reference format if memory fits. The current synthetic INT4 complete block is 2.18× slower than widened INT8 in Ares; only the host model has been evaluated for trained-weight quantization quality. No whole decoder, target model memory, or physical N64 throughput has yet been measured. Astra is not needed for this gate.

The next end-to-end milestone is an N64 application in Ares that accepts the 3-, 8-, and 16-word prompts and produces 100 tokens, recording per-token ticks, peak memory, output, and comparison with the host quantized reference. At the user's approximate 10-seconds-per-token target, 100 generated tokens imply about 16 minutes 40 seconds, plus prompt prefill. Use that as a working budget, not a validated claim. Once the path runs, decide whether to spend the next effort on model training, vocabulary/model sizing, or runtime optimization before introducing multiple size tiers.

## 2026-10-01 — cartridge storage and network paths for KV state

Current libdragon documentation exposes direct read/write filesystem access using the `sd:/` path on both SummerCart64 and EverDrive-64 X7 (`DEBUG_FEATURE_FILE_SD`). SummerCart64 also has documented 64 MiB SDRAM, writable from the N64 side when `ROM_WRITE_ENABLE` is set, plus SD access through the cartridge protocol. The SC64 documentation quotes ~23.8 MiB/s peak for SD/USB and specifies that N64 and PC cannot access the SD interface simultaneously. These are capability/specification facts, not measured Tensor64 latency or safe whole-model memory layout. Sources: [libdragon debug/filesystem API](https://libdragon.dev/ref/debug_8h.html), [SC64 features](https://summercart64.dev/features.html), [SC64 ROM-write configuration](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/04_config_options.md), and [SC64 USB/SD protocol](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/03_usb_interface.md).

At context 118 the miniature's shape-derived FP16 KV footprints are 62,464 B for the hybrid and 181,248 B for dense GQA. Ideal full-cache SD reads at the SC64's quoted peak would take ~2.5 ms and ~7.3 ms respectively, before the N64 command path, copies, filesystem overhead, or actual card latency. This keeps RDRAM as the simplest active-KV candidate if the complete application fits; SC64 SDRAM is a plausible volatile spill/window; SD is a candidate for bulk model files or coarse state transfers. Full attention revisits prior KV each token, so an external cache needs replay of the real per-layer read schedule, not an append-only write test.

The N64 has no built-in Ethernet or Wi-Fi. Homebrew project [n64net](https://github.com/rgloria/n64net) demonstrates TCP sockets over SC64 USB with a computer running a network bridge. It reports ~18.7 KiB/s measured on a ModRetro M64, and explicitly requires a host; those throughput numbers are not original-N64 measurements. The historical 64DD Randnet modem was 28.8 kbit/s dial-up, too slow to serve as a practical model-state link. No network route changes the local-inference storage plan.

GPT-6.1 Sol Medium reviewed the evidence distillation and recommended keeping the active KV cache in RDRAM when it fits, considering SC64 SDRAM only as a measured spill/window, using SD for bulk or coarse transfers, and treating tethered USB as development/remote access. It called out unresolved usable-space, latency, DMA, and ROM-coexistence constraints. Astra is not needed for this bounded storage question; a small physical access-pattern benchmark is the missing evidence.

## 2026-10-01 — sparse expert accounting added to the cost calculator

The calculator now has a MobileMoE-S source-card profile because its repository config is gated. It stores all 60 routed FFNs for total-size accounting, counts the selected top four FFNs per layer for active work and weight reads, includes the shared FFN and tied vocabulary output, and leaves router weights FP32 per the paper's QAT recipe. The matrix formula yields 1,263,341,568 total and 272,437,248 active parameters; the checkpoint reports 1,263,374,256 stored parameters and the card rounds active parameters to 272M. At the default INT4/group-32/two-byte scale assumption and context 128, modeled storage is 713.8 MB total, active weight reads are 156.4 MB/token, and the FP16 KV cache is 2.5 MiB. The first-report values 632 MB total / 136 MB active are ideal 4-bit payloads with scale metadata omitted.

The 10-second/token project target would require 15.6 MB/s just for those modeled active weights if each is fetched externally once per token with no weight cache. This is a conditional screening threshold, not a promise that SC64 SD/USB can deliver it; compute, reads, and synchronization share the token budget and may or may not overlap. Always-active matrices account for 116.601 MB/token, including a 55.407 MB output table; selected expert FFNs add 39.813 MB/token. The calculator's MAC proxy is 276.37M/token including context-128 attention, or 27.64M MAC/s over the same ten-second budget before other compute. Its MoE QAT byte estimate also aligns with the official card's ~0.71 GB packaged file size and the pinned safetensors dtype counts. The published model is only a source-scale architecture reference. The calculator does not model routing dispatch, expert-page ordering, a hot-expert cache, DMA overlap, activation traffic, or physical transfer timing. Keep the N64 MoE candidate drastically smaller and compare it to dense only through a matched miniature plus access-pattern measurements. The formula and limitations are documented in [`MODEL_COST_CALCULATOR.md`](research/MODEL_COST_CALCULATOR.md).

### Next evidence

1. Continue the provisional hybrid's complete N64 integration path before broadening the model search.
2. If tiny MoE remains on the shortlist, add a capacity-matched trained miniature and test routed expert access against contiguous dense-layer prefetch.
3. Use physical SC64 or an explicitly bounded emulator model for transfer claims; neither the source model nor Ares ROM reads validate the 15.6 MB/s threshold.

## 2026-10-01 — Qwen3.5 text-path cost decomposition corrected

Added the pinned Qwen3.5-0.8B-Base text config to the calculator using the official Transformers implementation for its Gated DeltaNet projections and gated full-attention dimensions. The text-only matrix estimate is 752,336,896 parameters against 752,393,024 published text parameters (the full snapshot also contains a vision tower and MTP head). At context 128, the mathematical minimum state is 18 MiB FP32 recurrent state, 0.63 MiB BF16 convolution history, and 1.50 MiB BF16 KV. The current Transformers cache allocates a kernel-sized 0.84 MiB convolution buffer, for 20.34 MiB total state versus the 20.13 MiB minimum; its state-update cost is used where the implementation buffer size is known. At default INT4/group-32/two-byte scales, full source-shape weights are 423.38 MB and modeled traffic is 464.49 MB/token; this remains a size/cost screen, not an N64 speed estimate.

The formula exposes an attribution correction to the first report: full gated attention is ≈44.0M matrices, including the output projection; Gated DeltaNet projections plus depthwise convolution are ≈189.8M. An earlier split placed the 12.6M full-attention output projection under the DeltaNet total. The overall text-stack estimate was already close, but the component breakdown is now corrected in [`PHASE0_FIRST_REPORT.md`](PHASE0_FIRST_REPORT.md). These source-sized weights and recurrent state remain infeasible as a direct N64 deployment target; only a separately trained and measured smaller descendant is relevant.

Sol Medium's review confirmed the parameter and state formulas, and noted the distinction between the `kernel_size - 1` mathematical history and the Transformers cache buffer allocated at `kernel_size`. The difference is 0.21 MiB for this source shape and does not change the architecture screen. The calculator now reports both values and uses the implementation buffer in Qwen3.5 state-update traffic. This does not model all Gated DeltaNet arithmetic or validate a target-side kernel.

## 2026-10-01 — model-trace cache fix and interrupted clean rerun

The pre-fix model-trace ROM passed `malloc_uncached` destinations into libdragon `dfs_read`. The 8 MiB Ares report showed 257 unusual cache-operation warnings; libdragon issue [#814](https://github.com/DragonMinded/libdragon/issues/814) documents this uncached-destination pattern as unsafe. The benchmark now reads into cached scratch buffers and copies packed INT4 bytes into uncached RSP storage, with the copy interval reported separately. The ROM rebuilt. The first clean 4 MiB attempt did not emit a flushed log before Ares reached roughly 13 GiB and macOS displayed an out-of-memory warning; I stopped it and discarded its empty log. A second attempt used a line-buffered pseudo-terminal and stayed near 245 MiB RSS, but Ares was configured to pause when defocused and the Mac was locked, so it never emitted a benchmark start record. I stopped that paused run and discarded its empty log. The pre-fix captures are retained only as diagnostics and are not used for cost or precision conclusions. Next: after the Mac is unlocked, keep Ares focused during the run, record the full clean 4 MiB capture with zero warnings and exact dots, then capture the 8 MiB configuration. Investigate the earlier high-memory run separately before repeating that condition.
