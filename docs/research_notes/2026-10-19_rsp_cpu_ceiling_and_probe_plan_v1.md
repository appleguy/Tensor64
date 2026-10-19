# RSP/CPU compute ceiling, RDRAM bandwidth, and W1 probe plan

**Date:** 2026-10-19 · **Lane:** H — Hardware & Execution · **Status:** Evidence review and frozen probe predictions; no ROM implemented and no console/SC64/serial used.
**Question:** Where does the promoted INT4 path spend its RSP issue budget, what is already known about SP-DMA/RDRAM and the CPU, and which three physical probes most change the W1 architecture frontier?

## Decision and evidence rules

The current linked INT4 `ScaledGemv_Batch` path reaches **120.662 MMAC/s** on the physical N64. The ideal eight-lane RSP issue roof is **500 MMAC/s**, so the measured wall throughput is 24.1% of that roof. A source-count ledger accounts for about 0.438 equivalent RSP issue cycles/MAC before waiting and command overhead; the measured rate is 0.518 equivalent RSP clock cycles/MAC. About 0.080 cycles/MAC remains unresolved. This is a useful accounting target, not a claim that all instructions serialize or that the missing cycles are active RSP bubbles.

The W0 statement that “RDRAM bandwidth was never measured” is too broad: earlier physical cost-primitives runs did sweep SP DMA from RDRAM into DMEM. Those runs provide an API-to-observed-drain curve, but not an isolated RDRAM bus rate. Physical CPU cached-stream, CPU GEMV, and a simultaneous PI + SP-DMA + CPU RDRAM case are still missing. The three ROM designs below target those gaps and the larger architectural question of weight-unpack reuse.

Labels are **MEASURED-PHYS**, **ARES** (emulator), **ANALYTIC**, or **CLAIMED**. CPU Count intervals include guest software boundaries; emulator timing is not physical calibration. Predicted intervals in §5 are frozen engineering ranges for the proposed tests, not posterior confidence intervals. Use the checked primary-source locators in §4 and never promote a bus or manual peak statement to measured sustained bandwidth.

## 1. Existing result inventory

| Quantity/result | Value and label | Artifact/provenance | Still valid? |
|---|---|---|---|
| Promoted SOL5 INT4 body/head GEMV | 120.662 / 121.866 MMAC/s; 439.815 ms/token; **MEASURED-PHYS** | [`2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`](2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md); accepted capture and strict summaries are identified there. Kernel promotion `40a786b`; current `rsp_scaled_i4.S` is the promoted Batch implementation. | Yes for that ROM, contract, and console. It is not an active-RSP-cycle trace or a new kernel comparison. Current source uses Batch's preloaded unpack schedule. |
| Compute-only RSP calibration | slope 0.31 CP0 Count ticks/MAC + 402-tick intercept; **MEASURED-PHYS** | `benchmarks/n64/results/physical-sc64/20261007-205711--0700-u05-calib-58ee165-20261007-205640/telemetry.txt`; accepted 15-row normalization in [`CODESIGN_EXECUTION_CURSOR.md`](../CODESIGN_EXECUTION_CURSOR.md:53). | Yes for the calibrated 16-bit dot feature range (2,048–4,096 MAC). Not an INT4-unpack calibration. CP0 Count is 46.875 MHz; RSP clock is 62.5 MHz. |
| Rev4 SP DMA RDRAM→DMEM size sweep, activation and weight sources | At 2,048 B: about 65.4–65.8 MB/s; at 1,024 B: about 36.3–38.5 MB/s; at 32 B: about 1.3 MB/s; **MEASURED-PHYS** | Built as rev4 `cost_primitives*` SP-in captures. Complete repeated capture `benchmarks/n64/results/physical-sc64/20261006-093351--0700-cost-primitives-schema17-rev4-sp-in-count-spacing-repeat-e7a7abb/telemetry.txt`; SP-out capture is `.../20261006-094133--0700-cost-primitives-schema17-rev4-sp-out-be0ca10/telemetry.txt`. Both input profiles swept 32–2,048 B and RDRAM address mod16 0/8. | Hardware result remains evidence for that console, but software is old rev4 (`e7a7abb`) and the interval includes issue, queue/API, polling detection, and observed completion. It is not isolated bus occupancy. The malformed 0804a11 attempt is rejected; its raw-counter bound check failed. |
| SP DMA DMEM→RDRAM group-dot store | About 67.7 MB/s at 2,048 B; **MEASURED-PHYS** | Same rev4 SP-out capture above. | Different transfer direction and old harness. Do not use as SP DMA input or general RDRAM rate. |
| Physical CPU activation conversion | About 7 MB/s for 3,104 B read/write feature; **MEASURED-PHYS** | ROM `benchmarks/n64/cost_primitives_rev4_cpu_rsp.z64`; capture `benchmarks/n64/results/physical-sc64/20261006-094505--0700-cost-primitives-schema17-rev4-cpu-rsp-ad861d6/telemetry.txt`; `bench.c` event `CPU_ACTIVATION_QUANTIZATION`. | Valid for the measured conversion routine, not a cached sequential read or GEMV. |
| Physical CPU affine epilogue | About 12.2 MB/s on the 52,256 B large feature; **MEASURED-PHYS** | Same cpu-rsp capture; `bench.c` `CPU_AFFINE_EPILOGUE`, which reads dots/metadata/sums, computes FP32 affine outputs, and writes outputs. | Valid for that mixed operation only; not memcpy or cache-line-fill bandwidth. |
| Physical CPU wait/invalidate | `CPU_RSP_WAIT_AND_INVALIDATE` combines a drained `rspq_wait()` with cache invalidation; **MEASURED-PHYS** | Same cpu-rsp capture; code label is `drained_rsp_wait_plus_invalidate`. | Not usable as CPU memory bandwidth or an independent invalidate cost. |
| Rev4 RSP compute ROM and failed run | `cost_primitives_rev4_rsp_compute.z64` later attempt hung/partial; **MEASURED-PHYS failure**, excluded from calibration | `benchmarks/n64/results/physical-sc64/20261006-210955--0700-cost-primitives-schema17-rev4-rsp-compute-6b88059/` | Preserve as failure; use accepted U05 compute-only calibration instead. |
| PI DMA and PWD profile | PWD=5: 14.763 MB/s; PWD=7 historical captures about 11.7–11.98 MB/s; **MEASURED-PHYS** | Rev4 `cost_primitives*` PI_SMALL and PI_LARGE scoped runs are documented in [`ACTIVE_CODESIGN_EXECUTION_PLAN.md`](../ACTIVE_CODESIGN_EXECUTION_PLAN.md:31); newer PWD5 capture in [`2026-10-14_trained_G3_PI_PWD5_physical_v1.md`](2026-10-14_trained_G3_PI_PWD5_physical_v1.md); PWD7 report in [`2026-10-10_looped_recurrent_transformers.md`](2026-10-10_looped_recurrent_transformers.md). | Cartridge PI→RDRAM transfer results, not RDRAM→DMEM or RDRAM peak. Keep PWD profiles separate. |
| Pairwise PI + SP DMA; CPU + PI; CPU + SP | PI/SP overlap 99.35%, PI slowdown ×1.0001, SP ×1.0427. CPU/PI overlap 98.91%, CPU ×1.00004, PI ×1.00244. Uncached CPU stream/SP DMA has max 5% overlap and serializes. **MEASURED-PHYS** | [`CODESIGN_EXECUTION_CURSOR.md`](../CODESIGN_EXECUTION_CURSOR.md:56) (U08/U08b accepted capture details). | Pairwise cases only. No measured triple PI + SP DMA + CPU RDRAM stream, and no cached CPU line-fill rate. |
| CPU INT8 GEMV and packed INT4 GEMV | Ares 8K×256 INT8 CPU: 0.337 s uncached, 0.376 s cached-alias (about 6.2 and 5.6 MMAC/s); packed INT4 CPU: 0.605 s for 2.097M MAC (about 3.47 MMAC/s). **ARES** | [`combined matched-head report`](../../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.md). | Correct emulator comparisons and int64-oracle checks; do not convert to physical CPU throughput. INT8 RSP widened weights and INT4 RSP decoder are emulator code paths, not current promoted physical kernel. |
| Ternary RSP decode | Ares K=40 functional probe: five-trit 64 B vs 2-bit 80 B; 128-compute-repeat medians 708,466 vs 555,998 Ares ticks. No physical timing. **ARES** | `benchmarks/n64/build_ternary_probe/ternary_rsp_probe.z64` build recipe/results summarized in [`2026-10-10_ternary_rsp_decode_probe.md`](2026-10-10_ternary_rsp_decode_probe.md); code `rsp_ternary_decode_probe.S`, `ternary_rsp_probe.c`. | Useful correctness and design baseline only. Scalar LUT/lane staging makes the five-trit case slower in Ares; it does not decide optimized physical throughput. |
| codesign_probe packed formats | Existing base-3 and 2-bit cases CPU-convert the representation to INT4 before invoking the RSP GEMV. No accepted physical codesign_probe capture found. **ARES/source** | `benchmarks/n64/codesign_probe.c` `benchmark_packed_i4_gemv` / packed-format cases; compare [`ternary decode note`](2026-10-10_ternary_rsp_decode_probe.md). | Not direct packed-format RSP decode evidence. The 2-bit/five-trit design in the new probe must decode on the RSP. |
| Physical CPU cached sequential read, CPU memcpy, CPU GEMV/INT8 dot | No direct accepted measurement found. | Searches of accepted `physical-sc64` cost primitives and the CPU/RSP capture. | Open measurement gap. The CPU epilogue and activation-conversion rows above are not substitutes. |

The old cost-primitives SP-DMA completion boundary is `rspq_block_run` to `rspq_wait` drain, timestamped by CP0 Count; `bench.c` records `sp_dma_issue_to_completion` and `work_boundary=sp_dma_transfer` (lines 2455–2471). The source code changed after rev4, so the new ROM must repeat the sweep with its own exact firmware, SDK, and harness. The measured 1 KiB effective service rate (36–39 MB/s) and current-kernel implied weight demand (~60 MB/s) are close enough to make DMA overlap and timer boundary a first-order question.

## 2. Promoted INT4 cycle accounting

Accounting target is one **32-output × 64-input** block: 2,048 scalar MACs and 1,024 packed weight bytes. Four 8-row blocks each call `unpack_preloaded` four times; each macro decodes a 16-column subgroup for eight output lanes. Source is [`rsp_scaled_i4.S`](../../benchmarks/n64/kernels/rsp_scaled_i4.S:88) and the `ScaledGemv_Batch` loop at lines 517–708.

| Work per 32×64 block | Static source count | Equivalent issue cycles/MAC | Scope/limit |
|---|---:|---:|---|
| Signed INT4 unpack (`vand` / `vmudl`) | 24 vector ops × 16 macros = 384 | 0.1875 | Four nibbles expanded across eight row lanes for each 16-column subgroup. |
| Dot product | 16 vector multiply-accumulate ops × 16 macros = 256 vector ops; eight lanes each = 2,048 MACs | 0.1250 | Ideal vector issue roof: one eight-lane MAC vector op/cycle. |
| Weight/activation vector loads | At least 64 × 16-byte `lqv` for 1,024 B of unique INT4 payload; loop also issues forward loads across each 8-row tile. Eight activation-vector loads cover one 64-column group. | ~0.0430 if all 88 `lqv` are charged serially | Upper issue ledger. Some loads overlap the multiply chain; four forward loads at the row-tile boundary can fetch beyond the 64-column group. Need trace/measurement before assigning their exposed cost. |
| DMA issue/wait, scalar control and explicit NOPs | Per command: one strided weight-slab DMA setup; per K group, an async ping-pong weight DMA issue plus status polling; cached mode loads activations from DMEM, uncached mode also issues activation DMA; per 32-row output chunk, one output DMA and final wait. Poll and delay slots execute scalar branches/`nop`s; scalar address, scale, and loop updates vary with group and command count. | Not a fixed RSP cycles/MAC term; expose it as residual until measured | `ScaledGemv_Batch` has no seven-NOP vector epilogue from `ScaledGemv_Run`; it does retain control-flow `nop` delay slots and a `nop` inside busy-wait loops. CP0 queue/poll timing and overlap determine the cost. |
| Wide accumulator extraction and partial reduction | Per 8-row tile: 8 `vsar`, 4 vector add/carry ops; across four tiles: 32 `vsar` + 16 vector adds | 0.0234 | Includes high/mid extraction and pairwise combination; `vsar` dependency scheduling can overlap scalar work. |
| Group-sum zero-point correction, Q0.15 scale and output store | 28 scalar/vector instructions × 4 row tiles = 112 | 0.0547 | Includes correction, four-part scale multiply, output combine/store, pointer work, and loop branch. |
| **Naive serialized subtotal** | **about 888 issue operations**, including all loads above | **about 0.434** | A bookkeeping model, not a hardware lower bound: scalar/vector overlap, load timing, and queue waits are unresolved. |
| **Measured wall-equivalent rate** | 62.5 MHz / 120.662 MMAC/s | **0.518** | Effective RSP clock cycles/MAC derived from physical wall throughput; not active RSP counters. |
| **Unattributed residual** | 0.518 − 0.434 | **about 0.084** | About 172 cycles per 2,048-MAC block. It includes any exposed loads/hazards, per-group scalar/DMA queue work, synchronization and timer boundary. Do not label it as a particular stall without a trace. |

The theoretical vector issue roof is 0.125 cycles/MAC (500 MMAC/s). Relative to that ideal, unpack costs 0.188, payload movement is up to ~0.043, reduction ~0.023, and scale/zero-point epilogue ~0.055 in this serialized ledger. The measured 0.518 adds another ~0.084 unexplained. This decomposes the 500→120.7 gap by named operations while keeping the overlap uncertainty explicit.

The audit's seven-NOP removal applies to legacy `ScaledGemv_Run` at its scale/store epilogue. It estimates 7 NOPs × 4 blocks = 28 issue slots per 2,048-MAC block (~0.0137 cycles/MAC, an analytic ~3% in that loop). It does **not** apply as a further saving to SOL5's promoted `ScaledGemv_Batch`: Batch already uses `unpack_preloaded` interleaving and has no equivalent seven explicit NOPs in that epilogue. See [`2026-10-17_rsp_ucode_audit_v1.md`](2026-10-17_rsp_ucode_audit_v1.md:64). Do not add this theoretical Run saving to the 120.662 measured Batch result.

At the measured rate, current INT4 weight traffic alone is **60.3 MB/s** (0.5 B/MAC × 120.662M MAC/s); activation and metadata traffic are additional. Batch-k that reuses each decoded weight across k activation columns divides weight bytes/MAC by k. The rev4 1 KiB SP-DMA effective service point is only 36–39 MB/s, while the 2 KiB point is 65–66 MB/s; transfer size, prefetch, and overlap must be measured in the promoted pipeline before deciding whether data movement or vector issue binds.

## 3. Candidate ceilings and memory fit

All rates are analytic/frozen hypotheses for a future optimized physical probe, not promises from existing runs. Predicted 80% intervals intentionally include implementation and completion-boundary uncertainty. Current loaded resident-activation INT4 is the anchor. Payload bytes/MAC count only weight bytes; extra activation, scales, padding, PI, and output traffic are stated separately.

| Candidate | Frozen median and 80% range (MMAC/s) | Approx cycles/MAC at median | Weight bytes/MAC; required RDRAM→DMEM at median | 4 KiB DMEM fit / likely binding limit | Confidence |
|---|---:|---:|---:|---|---|
| (a) Current Q6 INT4, audit-safe Batch schedule | 121 [108, 134] | 0.516 | 0.50; 60.5 MB/s | Existing ACT/W0/W1/OUT layout fits. Binding is combined nibble unpack, exposed SP-DMA service, and RSPQ/CPU group/launch cost. Safe `Run` NOP fix gets no extra credit for Batch. | Medium for baseline replication, low for causal split. |
| (b) Symmetric INT4, one scale per output row, no group zero-point/sum correction | 150 [115, 185] | 0.417 | 0.50; 75 MB/s | Same weight tile and unpack fit; delete group-sum correction and repeated per-group scale work, apply one row scale after full dot. Likely vector issue/DMEM schedule after savings; transfer remains. | Low. Changed quantization contract needs QAT/fine-tune with symmetric per-row weight scales and no weight zero point/group scales; retain activation calibration, then retrain/evaluate quality and exact integer oracle. |
| (c) INT8 weights | 65 [40, 105] | 0.962 | 1.00; 65 MB/s | No nibble expansion but twice the current weight traffic. A 32×64 tile is 2 KiB, twice each current 1 KiB W0/W1 buffer; split the K tile or give up double buffering. DMEM fit and SP-DMA/RDRAM are likely limits before vector issue. | Low. |
| (d1) Signed INT2 weights | 145 [80, 230] | 0.431 | 0.25; 36.3 MB/s | 4×2-bit unpack increases VU work; 1 KiB weight tile fits. Likely unpack/issue unless a compact decode wins. | Low. |
| (d2) Ternary, five trits/byte | 55 [25, 95] | 1.136 | 0.20; 11 MB/s | 1.6 stored bits/weight; base-3 lookup/scalar lane staging may bind before data. K tiles need bounded partial sums because VADD/VSUB saturate. | Very low; existing evidence is Ares K=40 only. |
| (d3) Ternary, 2 bits/weight | 85 [45, 145] | 0.735 | 0.25; 21.3 MB/s | Two-bit decoder has 25% more bytes than five-trit but may save scalar decode work; 1 KiB tile fits. Likely decoder/activation staging and saturating partial-sum handling. | Very low; no physical direct-decode result. |
| (e) Batch-k INT4, k=2 / 4 / 8 activations per unpack | 160 [125, 205] / 205 [150, 270] / 245 [165, 330] | 0.391 / 0.305 / 0.255 | 0.25 / 0.125 / 0.0625; 40 / 25.6 / 15.3 MB/s | In 4 KiB: 1 KiB activation tile, two 1 KiB weight buffers, and output partials (32 rows × k × 4 B = 256/512/1,024 B). k=8 exactly fills current 4 KiB partition, leaving no separate scale/sum scratch. 32 vector regs are already budgeted (16 decoded weights, 8 activations, 4 constants, 4 dot/reduction); batch accumulators must spill/rotate through DMEM or reuse regs in stages. Likely accumulator spill/load and layout limits for k≥4. | Low; priority measurement. Assumes one unpack shared across all k and all other schedule costs stay bounded. |
| (f) VR4300 CPU INT8 / INT4 GEMV | INT8 13 [8, 20]; INT4 9 [5, 15] | ~5–12 / ~6–18 CPU cycles/MAC | ~1.0 / 0.5; at medians 13 / 4.5 MB/s | Nominal 93.75 MHz CPU; 8 KiB, 16-byte D-cache lines. Streamed weights exceed cache; one cache line amortizes 16 INT8 or 32 INT4 values, but physical fill latency/bandwidth is unknown. INT4 adds nibble extract/sign-extend. Likely scalar multiply/HI-LO latency and cold-line fill. | Very low, analytic only. Ares CPU measures ~6.2M INT8 and ~3.5M packed INT4, not silicon. |
| CPU + RSP row split, with resident inputs/weights | Potential total throughput ~125 [100, 145] MMAC/s if CPU takes 1/16 rows; 1/8 CPU split expected ~95 [65, 125] due to CPU becoming the tail. | Not additive: makespan is max(CPU slice, RSP slice) plus fence/join. | Weighted average near 0.5 B/MAC; at 125M ≈62.5 MB/s before activations. | Disjoint row slices avoid output races. Pairwise U08 shows CPU uncached RDRAM stream and SP DMA serialize; cached CPU data may behave differently. Triple PI+SP+CPU path is unmeasured; contention and completion tail can erase parallelism. | Very low. |

Arithmetic notes: RSP peak = 8 lanes × 62.5 MHz = 500 MMAC/s, or 0.125 cycles/MAC. The CPU scenarios use static instruction counts plus cache-line behavior rather than an unverified scalar-MAC benchmark. At a minimum, each scalar output term needs a weight load, multiply/HI-LO extraction, accumulation, address/loop work; packed INT4 adds shifts/masks/sign extension. The manual establishes cache geometry, not a physical cache-fill rate or a fixed MULT latency for this benchmark; the above ranges are deliberately broad and must be replaced by probe results.

Batch-k feasibility assumes a 32×64 weight group reused across k tokens and a 64-element INT16 activation tile per token. Its output scratch is 32×k×4 B. For k=8 that is 1,024 B, exactly one 0x400 DMEM quarter; current scale/sum metadata must be streamed/overlaid or handled outside this tile. The 32-register pressure means “fits in 4 KiB” is not the same as “no spill or extra vector moves.”

## 4. What the primary sources do and do not establish

| Source and locator | What it establishes | What remains unknown |
|---|---|---|
| SGI/Nintendo *RSP Programmer's Guide*, printed pp. 96–97, DMA discussion; corpus locator `n64-reference/manuals/rsp/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md` | Documented SP-DMA alignment/API rules, 8 B per RSP cycle ideal transfer figure and 6–12 clock setup discussion. | Not a measured N64-wide RDRAM sustained rate, not proof of DMEM-side throughput under competing traffic, and not an arbitration curve. |
| Nintendo 64 Programming Manual 001G draft, printed pp. 47–50, PI timing; corpus PI/RDRAM notes | The manual gives a PI “50 Meg/sec” peak and “5 Meg/sec” average for typical slow ROM conditions. | It does not give a measurement method, and the PI/cartridge path is distinct from RDRAM→DMEM bandwidth. Preserve the ambiguous manual units as printed. |
| MIPS *R4300 Specification*, Rev. 2.2 (preliminary), printed pp. 21–25 and 39; corpus `n64-reference/manuals/mips/R4300_SPECIFICATION_SOURCE_NOTES.md` | Cache organization/address behavior and CP0 Count relation to PClock. | Does not benchmark sequential cache fills or VR4300 GEMV. |
| NEC *VR4300/VR4305/VR4310 User's Manual*, 7th ed. (2000), cache/integer-unit sections; corpus `n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md` | Processor cache and instruction architecture context for an instruction-count model. | No calibrated cycles/MAC for this kernel, and no RDRAM sustained rate. Exact multiply dependency timing should be checked against the relevant manual revision when implementing the CPU probe. |
| Pinned systembench and community RSP-DMA notes: corpus `n64-reference/measurements/systembench/N64_SYSTEMBENCH_SOURCE_NOTES.md`, `.../rsp_dma/RSP_DMA_TIMING_SOURCE_NOTES.md` | Useful case-generation leads and a community Count-based DMA curve. | systembench has no identified calibrated original-N64 result; the community DMA report lacks known apparatus/software. Neither is a hardware coefficient. |

For N64 physical RDRAM→DMEM transfer, the strongest relevant evidence found is therefore Tensor64's own rev4 physical SP-DMA sweep above, and it measures **effective issue-to-observed-drain service**, not a clean pin/bus peak. PI has separately measured cartridge→RDRAM rates at PWD=5 and PWD=7; do not substitute those for SP DMA. The accepted U08/U08b cases demonstrate pairwise overlap for PI+SP DMA and CPU+PI, and serialization for an uncached CPU RDRAM stream with SP DMA. No accepted experiment combines PI stream, SP DMA, and CPU cached line fills together.

## 5. Frozen physical probe plan (maximum three ROMs)

Use no more than the following three ROM builds. Each must record console/SC64 identity and firmware, ROM/source/toolchain hashes, CP0 Count raw start/issue/end, queue and cache operations, RDRAM/DMEM address alignment, PWD, complete repetitions, output CRC, and failures. Use the standard SC64 session lock/reset protocol during the later physical run; no run is authorized by this plan until the HIL queue allows it. All `main()` functions must make `t64_crash_recovery_install();` their first executable statement and link `crash_recovery.o` plus `sc64aux.o`.

### ROM 1 — direct format decode and batch-k reuse

**Reuse:** `codesign_probe.c`, the existing ternary RSP overlay design, SOL5 build scripts and `cost_primitives*` telemetry. Do not use the existing CPU conversion path for timed packed cases. Implement only after this plan review.

**Cases:** 32×64 and 512×512, fixed seeds and identical activations: current grouped INT4, symmetric row-scale INT4, INT8, signed INT2, five-trit ternary, 2-bit ternary, then current INT4 batch-k at k=2/4/8. At least five alternating-order repetitions per case after warmup; add a compute-only control to remove command/DMA boundary. Keep input and output CRCs per shape/format. Use exact int64 CPU oracle for each declared integer contract; require exact output CRC match, guard checks, and zero telemetry/extractor errors. QAT quality is evaluated later and is not replaced by kernel CRC.

| Frozen compute-rate prediction | Physical 80% interval |
|---|---|
| Current Batch INT4: 121 MMAC/s | [108, 134] |
| Symmetric row-scale INT4: 150 MMAC/s | [115, 185] |
| INT8: 65 MMAC/s | [40, 105] |
| Signed INT2: 145 MMAC/s | [80, 230] |
| Five-trit ternary: 55 MMAC/s | [25, 95] |
| 2-bit ternary: 85 MMAC/s | [45, 145] |
| Batch-k INT4: k=2 160; k=4 205; k=8 245 MMAC/s | [125,205]; [150,270]; [165,330] respectively |

**Acceptance:** current INT4 must reproduce the SOL5 medians within the frozen interval; each candidate passes the independent exact oracle for its own fixed-point contract, output CRC, shape/packing checks, DMEM canaries, and watchdog. Invalid base-3 bytes 243–255 must be rejected or deterministically handled. Record actual DMA waits separately from compute-only timing. **Build effort:** 2–3 engineer-days because packed decoders, Batch-K accumulation, oracle/telemetry integration and candidate scheduling need new code; existing harnesses reduce setup, not kernel work.

### ROM 2 — RDRAM→DMEM, CPU cache-line fills, and PI concurrency

**Reuse:** `cost_primitives*` SP-DMA and PI harnesses plus `codesign_probe.c` telemetry. Cases: SP DMA sizes 32, 64, 128, 256, 512, 1,024, 2,048 and 4,096 B, RDRAM offsets mod16 0 and 8 where API permits, DMEM offset 0; CPU cached sequential reads of 4, 8, 16, 32 and 64 KiB working sets, separating a warmed 4 KiB cache-resident pass from cold/streaming working sets above the 8 KiB D-cache; repeat each case alone and while a validated continuous PI DMA runs at PWD=5 into a disjoint RDRAM range. Validate all source/destination bytes and use five randomized repetitions. PI and SP must never share a destination buffer.

| Frozen prediction | Physical 80% interval |
|---|---|
| SP DMA effective service, 32 / 64 / 128 / 256 / 512 / 1,024 / 2,048 B | 1.3 [0.5, 3] / 2.5 [1.6, 3.4] / 5.2 [3.6, 6.8] / 10.4 [7.3, 13.5] / 19.6 [13.7, 25.5] / 37 [25.9, 48.1] / 65 [45.5, 84.5] MB/s |
| SP DMA 4,096 B | 72 MB/s [50, 90] |
| SP DMA during PI PWD=5 | 0.96× isolated [0.88, 1.02]×; pairs with U08's 1.0427 SP slowdown but different ROM/timing boundary |
| CPU 4 KiB warmed cached pass | 90 MB/s [40, 180] |
| CPU cold/streaming 64 KiB cached read | 20 MB/s [8, 55] |
| CPU cold/streaming 64 KiB read during PI PWD=5 | 20 MB/s [7, 58] |

Cached read tests should perform a cache invalidation/writeback only outside the timed region when measuring cold-line fills, then touch each line exactly once; report warm-hit and cold-stream cases separately. For cache-hot throughput, keep the timed working set within 4 KiB so it cannot be evicted by its own pass. **Acceptance:** exact readback/hash, stable line counts and address aliases, validated PI bytes, aligned non-overlapping buffers, no cache/DMA ownership ambiguity, and no missing repetitions. **Build effort:** 1–2 engineer-days using the existing cost-primitives telemetry and strict capture extractor.

### ROM 3 — RSP GEMV and CPU row split under PI stream

**Reuse:** promoted SOL5 `rsp_scaled_i4.S`, cost-primitives PI harness and CPU integer oracle. Measure a 512×512 resident INT4 GEMV alone and under a sustained PI PWD=5 stream into another buffer. Then run CPU+RSP row splits of 1/16 and 1/8 to CPU (remaining rows on RSP), with disjoint row ranges, one shared read-only matrix/activation set, and a joined output CRC. Repeat each with and without PI. Five alternating-order runs; include CPU cache warmup mode and a cold-weight mode to expose the cache fill. Compare CPU-only 1/16 and 1/8 slices for fitted CPU cost.

| Frozen prediction | Physical 80% interval |
|---|---|
| RSP GEMV without PI | 120.7 MMAC/s [108, 134] |
| RSP GEMV while PI PWD=5 runs | 116 MMAC/s [100, 130] |
| 1/16 CPU row split, end-to-end | 125 MMAC/s [100, 145] |
| 1/8 CPU row split, end-to-end | 95 MMAC/s [65, 125] |

The split prediction is intentionally conservative: CPU and RSP rates cannot simply be added; wall time is the slower slice plus command, cache handoff, and join. U08 says uncached CPU RDRAM traffic can serialize with SP DMA, while cache-resident CPU reads under PI have a separate pairwise overlap result. The triple interaction is unknown. **Acceptance:** exact 512-output CRC against a scalar CPU int64 reference, disjoint-range guards, PI payload CRC, no lost tasks, completion timing including wait/fence/join, and separate CPU/RSP/PI intervals. **Build effort:** 1–2 engineer-days.

### Decision value ranking

1. **ROM 1, format and batch-k:** highest. A successful per-row-scale or batch-k jump changes the resident compute frontier and may justify a new QAT contract; it can move every model's MAC budget. The low-end result can reject decoder work before model training.
2. **ROM 2, SP-DMA/cache/PI matrix:** next. It replaces the current coarse size curve with current-code measurements and tests whether the observed 60 MB/s INT4 demand is serviceable under PI load; it calibrates buffer and schedule choices.
3. **ROM 3, CPU/RSP split:** third. It measures whether CPU work can shorten the tail or whether cache/RDRAM sharing erases the parallelism. The expected gain is modest relative to ROM 1 unless CPU physical GEMV is much faster than the analytic range.

## Primary-source locator notes

The research corpus was read from `/Volumes/NVM/n64-research` following its AGENTS, Research Map, corpus-navigation skill, and RSP/SP-DMA, RDRAM/RI, cache/coherency, and PI/DMA skills. Source text is not copied here. Primary locator files include `n64-reference/manuals/rsp/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`, `n64-reference/manuals/mips/R4300_SPECIFICATION_SOURCE_NOTES.md`, `n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md`, and the manual/measurement notes listed in §4. The community HCS64 DMA report remains unverified and is not a coefficient. The physical N64 result—not Ares, the ModRetro FPGA report, or a manual peak—is the authority for the eventual throughput result.
