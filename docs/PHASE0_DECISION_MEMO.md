# Tensor64 Phase 0 gate 2 — packed arithmetic, complete-block, and initial decode evidence

**Date:** 2026-10-01
**Decision:** keep the production architecture and runtime shortlist open; advance short-convolution/periodic GQA as the provisional matched-miniature lead while retaining dense GQA as the control; keep scalar CPU INT8 as the end-to-end decoder reference because the first staged RSP path loses in Ares; retain CPU FP32 per-row scales as the numerical reference; test a direct compact-INT8 RSP readout before integrating further RSP work.
**Evidence boundary:** the N64 timing in this memo is Ares v148 guest-counter data on native macOS/arm64. No physical N64 or SummerCart64 calibration is recorded.

## Gate 1 result: matched tiled INT8 GEMV

The native libdragon ROM now runs CPU and RSP GEMV over six projection, FFN, and vocabulary-head shapes. The latest capture has 30 correctness records, each with zero mismatches for seven CPU/RSP paths against an independent int64 accumulator. Five timing samples are preserved per shape. The raw log, ROM identity, median table, and report generator are under [`benchmarks/n64/results/`](../benchmarks/n64/results/) and [`benchmarks/n64/`](../benchmarks/n64/).

| Shape | MACs | CPU INT8 uncached median | RSP invocation median | CPU/RSP ratio in Ares |
|---|---:|---:|---:|---:|
| 64×64 projection | 4,096 | 31,098 ticks | 11,626 ticks | 2.67× |
| 384×128 QKV | 49,152 | 371,139 ticks | 95,905 ticks | 3.87× |
| 512×128 FFN expansion | 65,536 | 494,795 ticks | 127,166 ticks | 3.89× |
| 128×512 FFN contraction | 65,536 | 492,692 ticks | 106,772 ticks | 4.61× |
| 256×256 projection | 65,536 | 493,359 ticks | 113,228 ticks | 4.36× |
| 8,192×256 output head | 2,097,152 | 15,775,284 ticks | 3,542,633 ticks | 4.45× |

The RSP invocation includes activation invalidation/preparation, one RSPQ command, weight and activation DMA, all output tiles, output DMA, and synchronization. The full INT8 weight matrix is first widened to INT16 outside the timed interval, so this does not yet measure a compact deployed format. The 8K head uses the 8 MiB Expansion Pak configuration; the ROM reports memory and skips this shape on 4 MiB hardware. The final Ares capture completed without cache-coherency or memory-size warnings.

This result supports a **provisional dense-GEMV assignment to RSP in the Ares prototype**. It does not establish an N64 silicon speedup, INT4 performance, whole-layer advantage, end-to-end decode rate, or model architecture choice. Ares cached-alias CPU timings are diagnostic only; do not translate them into a hardware cache policy.

## Gate 2 result: packed INT4 correctness and initial scalar-decoder cost

The initial prototype used signed two's-complement nibbles (−8…7), lower input column in the low nibble, INT8 activations widened to INT16, and int32 accumulation without saturation. It reused the existing logical RSP tile and 2 KiB weight scratch: each 512-byte packed tile was DMAed there, and weights were extracted in scalar GPR instructions before eight `mtc2` lane writes. Its initial data image was 3,680/4,096 bytes. Its original 4 MiB run remains a historical capture and is superseded by the final decoder candidate below.

The initial 4 MiB Ares v148 capture reports 4,194,304 bytes RDRAM, no Expansion Pak, no cache/memory warnings, and 30 shape/pattern correctness records with zero CPU/RSP mismatches against the independent int64 oracle. The packed 8K×256 output head occupies 1 MiB and completes in 32 commands of 256 rows. This demonstrates that this benchmark allocation fits the emulator's 4 MiB map; it does not establish full-model residency or hardware speed. Raw data and median table: [`initial 4 MiB report`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.md).

| Shape | Packed INT4 RSP invocation | Same-run widened-INT8 RSP | INT4/INT8 RSP |
|---|---:|---:|---:|
| 64×64 projection | 25,321 ticks | 11,793 ticks | 2.15× |
| 384×128 QKV | 264,956 ticks | 95,999 ticks | 2.76× |
| 512×128 FFN expansion | 352,738 ticks | 127,233 ticks | 2.77× |
| 128×512 FFN contraction | 330,832 ticks | 106,768 ticks | 3.10× |
| 256×256 projection | 337,767 ticks | 113,202 ticks | 2.98× |

The measured packed RSP invocation was 2.15–3.10× slower on common shapes than the same-run widened-INT8 RSP implementation. The packed tile transfers one quarter as many bytes as that path's INT16 RSP tile and half as many as compact INT8 source weights. The CPU packed path is also about 1.8× slower than CPU INT8. No scales, activation quantization, SwiGLU, or complete block are included in this initial run.

### Final vector-sign-extension candidate

The final kernel keeps the packed tile in existing weight scratch, extracts raw nibble lanes with GPR operations and eight `mtc2` writes, then sign-extends in vector registers using `VOR` with `0xfff0`, `VLT` against 8, and `VMRG`. It clears VCO at command entry. The nibble identity is `x | 0xfff0 == x - 16` for raw `x >= 8`; outputs accumulate in the same non-saturating int32 contract. The decoder sequence is described as vector sign extension: nibble-to-lane placement itself still uses GPR/`mtc2` operations.

The corrected final native macOS/arm64 Ares v148 run reports 8 MiB RDRAM with Expansion Pak, a completion marker, zero warnings, and 30 correctness records with zero mismatches against the independent int64 oracle. Both head paths use 32 commands of 256 rows. This correction matters: the preceding nominal final capture had 32 INT4 commands but one INT8 command, so its head ratio was not comparable. Full corrected report and raw record: [`matched-head report`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.md) and [raw log](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log).

| Shape | Packed INT4 RSP invocation | Same-run widened-INT8 RSP | INT4/INT8 RSP |
|---|---:|---:|---:|
| 64×64 projection | 24,997 ticks | 12,005 ticks | 2.08× |
| 384×128 QKV | 260,887 ticks | 96,292 ticks | 2.71× |
| 512×128 FFN expansion | 347,316 ticks | 127,473 ticks | 2.72× |
| 128×512 FFN contraction | 324,834 ticks | 107,010 ticks | 3.04× |
| 256×256 projection | 331,996 ticks | 113,442 ticks | 2.93× |
| 8,192×256 vocabulary head | 10,591,890 ticks | 3,569,797 ticks | 2.97× |

Thus this packed kernel remains 2.08–3.04× slower than widened INT8 in Ares despite moving half as many bytes. A separate 4 MiB candidate capture had about 1.4–1.8% lower shared-shape medians than the initial scalar decoder run, but that small difference is not a paired same-run comparison and is not physical timing. GPT-6.1 Sol Medium reviewed the corrected capture and found that fixing the head comparison does not change the gate: close bounded decoder selection, retain the correct vector-sign-extension candidate provisionally, and keep INT8 as the performance control. The 3,712-byte DMEM data image leaves 384 bytes; this is a constraint, not assumed free workspace.

The earlier Sol review requested a bounded vector-based nibble decoder experiment and an equally segmented head comparison. Both are now complete: the corrected run holds head segmentation at 32×256 rows and reports zero mismatches across 30 shape/pattern records. The scalar decoder remains a correctness reference; the validated vector-sign-extension candidate is provisional, and no open-ended decoder tuning is planned before scale and block measurements.

## Architecture shortlist remains unchanged

| Candidate | Current role | Evidence still needed |
|---|---|---|
| Deep/thin dense GQA Transformer | Matched miniature control; predictable dense matrix stream and bounded short-context KV | Representative packed-weight execution, attention/prompt schedule, and calibrated cost |
| Short-convolution + periodic GQA | Provisional lead in the 3-seed WikiText mini-comparison; lower estimated state than dense while retaining periodic attention; weight-only INT8/INT4 retention preserves the lead in all three test pairs | Larger-context/corpus generalization, representative packed-weight execution, memory/traffic, and calibrated cost |
| Tiny sparse model | Storage/routing control, not a presumed winner | Much smaller active footprint; real prefetch lead and hidden page-fetch cost |
| Mamba2/DeltaNet descendants | Research control only | A reduced recurrent state and efficient update; published-size states are not a direct fit |

The source-backed [model-cost calculator](research/MODEL_COST_CALCULATOR.md) separates stored parameter count, per-token active matrix work, and modeled KV/convolution/recurrent-state traffic. It now models MobileMoE-S expert storage separately from top-4 active expert work using its official card profile; at INT4/group-32 with scale metadata, its source shape yields roughly 156 MB of active weight reads per token, before KV traffic. That makes it a sparse-architecture accounting reference, not a candidate to port at source size. Scaled shapes are not trained quality comparisons or measured N64 costs.

## First whole-decoder RSP comparison

The frozen hybrid seed-42 INT8 decoder now has a diagnostic synchronous RSP route: activations are quantized on CPU and widened to INT16, compact INT8 weights are staged tile-by-tile into DMEM, RSP GEMV computes each tile, then the CPU applies the same ordered FP32 row-scale epilogue. With component profiling disabled, matched native macOS/arm64 Ares v148 captures ran the same 3-word prompt and 100-token decode at 4 MiB. Both matched all 100 host token IDs exactly and emitted the same continuation; each capture had zero Ares warnings. These are separate captures, not alternating backends in one run.

| Backend | Median incremental `decoder_step` | Relative to CPU |
|---|---:|---:|
| Scalar CPU INT8 | 18,784,074 ticks | 1.000× |
| Staged INT8→INT16 RSP GEMV | 21,598,596 ticks | 1.150× |

The RSP route is 2,814,522 ticks (15.0%) slower in this unprofiled Ares pair. The timed interval covers 99 incremental `decoder_step` calls and excludes greedy selection and application/logging work; it is not complete application token throughput or physical N64 timing. The earlier profiled pair showed a larger 1.262× ratio because instrumentation is asymmetric (per-tile RSP timer reads versus CPU loop-level timing), so use the unprofiled pair for the latency comparison. The component breakdown is still diagnostic: weight staging dominates the RSP linear path, particularly the 8,192×128 vocabulary projection, but those profiled component totals must not be apportioned onto the unprofiled result. See the [unprofiled RSP report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-rsp-unprofiled-hybrid-seed42-3word-4m-2026-10-01.md) and [unprofiled CPU report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-cpu-unprofiled-hybrid-seed42-3word-4m-2026-10-01.md); both preserve ROM and log hashes plus example generated text.

Do not continue tuning the staging route as the preferred backend. The smallest useful next gate is one representative 8,192×128 vocabulary projection comparing scalar CPU INT8, this staged route, and a direct compact-INT8 RSP candidate on identical saved normalized activations. Include cache handoff, quantization, DMA, dispatch, waits, and FP32 epilogues; check exact integer dots against int64 and FP32 outputs separately. A direct candidate should sign-extend compact weight bytes inside DMEM, use a declared row-command granularity, and count any one-time cache writeback separately. If it wins this projection gate, integrate it into the complete decoder; otherwise keep the CPU path and redirect RSP effort. This is still emulator screening evidence.

## Width-128 SwiGLU reference captured

The per-row scale reference is implemented on 512×128 FFN expansion and 128×512 contraction fixtures. Its [component-separated report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-scaled-row-components-8m-2026-09-30.md) shows 2.32×/2.54× INT4-to-widened-INT8 RSP complete-path ratios, with scale/bias loop shares of 5.29%/0.94% of INT4 paths. Those loops include dot, scale, and bias loads plus output stores. Cache-alias invalidation is not established as necessary because the RSP and CPU consume the buffers through uncached aliases. Keep the ordered FP32 epilogue as the correctness baseline; fixed-point fusion remains conditional on end-to-end savings.

The [8 MiB full-block report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.md) and [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.md) share the preserved [ROM](../benchmarks/n64/results/tensor64-bench-swiglu-width128-semantics-final-8m-2026-09-30.z64), with raw [8 MiB log](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.log) and [4 MiB log](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.log). Both complete without warnings; the 8 MiB run has zero mismatches across 10 gate/up/down dot records and all eight explicit ties-to-even checks pass. The same zero-mismatch and tie results hold at 4 MiB.

| Ares RDRAM | INT4 complete block | Widened-INT8 RSP complete block | INT4/INT8 |
|---|---:|---:|---:|
| 8 MiB + Expansion Pak | 1,217,017 ticks | 558,846 ticks | 2.18× |
| 4 MiB base RDRAM | 1,217,038 ticks | 558,730 ticks | 2.18× |

In the 8 MiB capture, the three scale/bias FP32 epilogue loops consume 4.31% of INT4 and 9.65% of widened INT8 complete-path time. If those loops disappeared at zero replacement cost, the isolated-path speedup ceilings would be 1.045× and 1.107×. SiLU/product plus dynamic max/requantization consumes another 10.90%/23.92%; removing that work and all three epilogues at zero cost would produce broader 1.179×/1.505× ceilings. Those are bounds on removable measured intervals, not predicted gains; fusing nonlinear work also changes the numerical and handoff contract.

The exact reference semantics are per-row symmetric INT4 (max_abs/7, clamp −7…7) or INT8 (max_abs/127, clamp −127…127), round-to-nearest ties-to-even, all-zero weight row scale 1, input scale 1/128, ordered FP32 row-scale epilogues, `sigmoid_f32=1/(1+expf(-gate))`, `silu_f32=gate*sigmoid_f32`, FP32 product with up, and per-sample max-abs INT8 intermediate requantization. FP32 bias is included; target contraction is disabled. The RSP dots are exact against int64 oracles. This specifies a reproducible baseline, not the final deployment activation or quantization format.

The operands are deterministic synthetic values. INT8 source weights are constructed from integer steps divided by 127 and row peaks, making their INT8 reconstruction nearly exact by design. The five inputs are related grid-aligned cases plus a zero-input case; the latter still has nonzero hidden values because of bias. No intermediate tie, clipping, or zero vector occurred. Quantization maxima from distinct stages are different comparisons and should not be added as an error budget. The benchmark allocates both representations, references, work arrays, and command buffers simultaneously; its allocator snapshot is not one-path deployment footprint or process-wide peak RDRAM. The 4 MiB completion shows the fixture fits Ares base RDRAM, not that a model fits a physical console.

The current linked RSP data image is 3,712/4,096 bytes, leaving 384 bytes; this is a constraint, not assumed scratch space. The host command constructors reject row counts not divisible by their RSP tile sizes. Sol Medium reviewed the preceding scale gate and favored FP32 per-row scales for the reference. If future full-block data justify fixed-point, the proposed first candidate uses one existing row tile, an explicit shared int16 output scale, a signed-16-bit multiplier, full int32 dot multiplication via 16-bit limbs, ties-to-even for negative values, saturation after rounding, and checked scale/bias bounds. Eight rows of metadata plus 64-bit bias containers require 96 bytes before alignment; the actual linked DMEM layout and all metadata transfers must be counted. No fixed-point implementation is selected now.

## Matched miniature FFN traces captured

The post-fix ROM now runs the six frozen dense/hybrid checkpoints on representative WikiText validation FFN inputs under Ares v148 with both 4 MiB and 8 MiB RDRAM. Each configuration completes 1,152 trace records and reads the complete 6,839,040-byte asset; every integer dot agrees with its oracle, with zero Ares cache/memory warnings. Median block time is about 591k ticks for INT4 and 261k ticks for widened INT8; the two RDRAM maps differ by less than 0.02% in these Ares medians.

The latest [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-4m-2026-10-01.md) and [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-8m-2026-10-01.md) preserve the [rebuilt ROM](../benchmarks/n64/results/tensor64-bench-miniature-edge-fixtures-2026-10-01.z64) and [trace asset](../benchmarks/n64/results/tensor64-miniature-traces-2026-10-01.bin). These are emulator guest counters for traced FFN blocks only; they do not establish attention/state cost, whole-model memory fit, token latency, physical N64 timing, or an architecture/runtime choice.

## Quantization edge fixtures captured

The rebuilt ROM runs deterministic checks before loading the trace asset. Twenty scale-1 values exercise signed ties-to-even, both rounding branches, the `[-127,127]` endpoints, and post-round saturation. The expected output sequence matches exactly: 11 ties, four clamps, and zero mismatches. A production dynamic-quantizer case with values `[-254,-5,0,5,254]` selects scale 2 and produces `[-127,-2,0,2,127]` with two ties and no clamps. An all-zero vector, including negative zero, falls back to scale 1 and produces all-zero INT8/INT16 outputs with no ties or clamps. The same fixture passes under both 4 MiB and 8 MiB Ares maps; each run also completes the 1,152 traced FFN records with zero dot mismatches and no emulator warnings.

These checks cover finite, bounded inputs for the shared quantization helper. They do not validate every activation, attention, normalization, or recurrent-state boundary in a full decoder. The tracked report records values, expected counters, ROM/log/asset hashes, and the exact Ares launch settings.

## Hardware and architecture decision boundary

The following claims remain unproven:

- Whether RSP dense GEMV wins by a comparable margin on a physical N64.
- Whether scales and full-block movement can recover the packed format's measured Ares slowdown while retaining useful quantization quality.
- Whether the full decoder's stack-inclusive peak fits the target's 4 MiB or 8 MiB budget. The fixed-prompt decoder ran under Ares on both maps and showed no heap growth at 103 step boundaries, leaving 747,216 B free on 4 MiB and 4,941,520 B on 8 MiB; stack and linked sections are outside these heap counters.
- Whether bounded state lifecycle and context guards behave correctly. The same resident runtime executes prompt A, prompt B, then A again; all output IDs and selected full vectors match across the replay and fresh host references. Requests whose prompt plus output is exactly 128 tokens pass, and over-limit requests leave checked state/output buffers unchanged. A separate isolated probe accepts a finite `decoder_step` at position 127 and rejects position 128; the final emitted token occupies sequence position 127 without a subsequent forward call there. This is a fixed-prompt emulator check, not arbitrary prompt/UI validation or proof of host parity at a contiguous forward step 127.
- Whether PI/SC64 transfer overlaps useful RSP work; neither Ares nor the inspected CEN64 PI model predicts this full path.
- Whether the hybrid's matched-miniature lead generalizes beyond three seeds and weight-only dequantized-FP32 evaluation, and whether its estimated state reduction translates to measured decode cost.

The native benchmark does not yet have physical N64+SummerCart64 calibration. Both scalar CPU and the staged RSP route have run as full decoders under Ares and matched the host reference for all 100 output IDs on one trajectory; the staged route is slower in the unprofiled pair. A direct compact-INT8 RSP candidate and a matched dense-GQA control remain unmeasured. Keep the shortlist open and defer runtime selection until these gaps are addressed.

### KV-cache storage options

Both SummerCart64 and EverDrive-64 X7 support in-game filesystem reads and writes through libdragon's `DEBUG_FEATURE_FILE_SD`; programs open card files with the `sd:/` prefix. SummerCart64 additionally documents 64 MiB of cartridge SDRAM and a `ROM_WRITE_ENABLE` option that lets homebrew replace data in that SDRAM from the N64 side. These establish available storage paths, not their Tensor64 throughput or latency. [libdragon filesystem support](https://libdragon.dev/ref/debug_8h.html), [SummerCart64 hardware features](https://summercart64.dev/features.html), [SummerCart64 writable SDRAM option](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/04_config_options.md).

For the current miniature at context 118, the shape-derived FP16 KV estimates are about 62,464 B for the hybrid and 181,248 B for dense GQA. That cache alone is small relative to 4 MiB base / 8 MiB Expansion Pak RDRAM, so keep active attention state in RDRAM if the measured complete application fits. The proposed fallback hierarchy is writable SC64 cartridge SDRAM for a measured spill or model-page window, then SD for bulk weights, saved state, or coarse transfers. SC64's advertised SD peak of ~23.8 MiB/s implies ideal final-cache transfer lower bounds of ~2.5 ms (hybrid) and ~7.3 ms (dense); this excludes N64 command, copy, filesystem, contention, and latency costs, and is not measured end-to-end performance. Full attention rereads earlier KV during decode, so an SD-backed cache must be evaluated against the actual per-layer access schedule, not only append bandwidth. The SC64 USB protocol also disallows simultaneous PC-side and N64-side SD access. [SummerCart64 feature and speed specifications](https://summercart64.dev/features.html), [USB/SD protocol](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/03_usb_interface.md).

The current hybrid runtime reserves 131,072 B for FP32 KV at context 128. It is used in the 3-word decoder runs at both 4 and 8 MiB and the 8-/16-word runs at 4 MiB. This makes external KV storage unnecessary for the present miniature and target prompt/output length; consider SC64 SDRAM or SD only if a larger context/model creates measured RDRAM pressure.

There is no built-in N64 Ethernet or Wi-Fi. A current homebrew route, [n64net](https://github.com/rgloria/n64net), exposes TCP sockets over SC64 USB through a host bridge; its reported ~18.7 KiB/s link figure was measured on a ModRetro M64, not an original N64. Treat this as a development/remote-service option, not local cache storage or an N64 hardware throughput result. A historic Randnet modem for the 64DD was a 28.8 kbit/s dial-up accessory, not an onboard/general-purpose network interface and not a useful model-state path. No storage tier is selected until direct reads, writes, and latency are measured on the target cart and console.

GPT-6.1 Sol Medium reviewed this distillation and agrees with the tentative hierarchy: RDRAM for active KV; SC64 SDRAM as a candidate spill/window if needed; SD for bulk data or coarse transfers; tethered USB for development or remote access. It emphasized that published capacity and filesystem-write support do not establish latency, DMA behavior, or safe coexistence with a loaded ROM. Astra is not needed for this bounded choice; a small physical access-pattern benchmark is the missing evidence.

## User-directed first end-to-end path

To gain implementation experience without turning a provisional architecture result into a final choice, use the existing **short-convolution + periodic-GQA miniature** as the first integration path and keep dense GQA as the measurement control. GPT-6.1 Sol Medium reviewed the distilled paired-run, quantization, RSP, and user-goal evidence and agreed this is a reasonable provisional path: its paired test lead and smaller estimated state justify testing it first, but neither result establishes useful language generation or N64 performance. Astra is not needed for this step; the missing evidence is implementation and measurement.

The first decoder uses the existing trained checkpoint, INT8 as the deployment/reference format, and scalar CPU dots. The fixed prompt fixtures now run at 4 MiB; the 3-word case also runs at 8 MiB. The synthetic Ares SwiGLU fixture took 2.18× longer for packed INT4 than widened INT8, while the trained checkpoints have only been evaluated for weight-only quantization quality on MLX. This makes INT8 the simpler first runtime experiment; it does not select the final precision. The user's approximately 10-seconds-per-token target is a working budget, not a current performance claim.

The fixed pretokenized 3-, 8-, and 16-word fixtures each generate 100 tokens under Ares and match every host-reference ID. Selected full vectors compare all 8,192 logits at outputs 1, 50, and 100 for each prompt length; all selected top-two IDs match and the maximum observed absolute error is 3.82e-6. See the four [selected full-logit reports](../benchmarks/n64/README.md#selected-full-logit-comparisons). A separate lifecycle run on one resident runtime tested A→B→A with exact ID/vector replay and host agreement. Each request exactly fills the 128-token count; an isolated finite step at position 127 succeeds, position 128 is rejected, and an over-limit request leaves checked buffers unchanged. See the [lifecycle report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-lifecycle-hybrid-seed42-3word-boundary-2026-10-01.md) for the distinction between the final emitted token at position 127 and forward-step coverage. These are fixed-fixture emulator checks; arbitrary prompt tokenizer/UI support remains open. Prefill and incremental `decoder_step` forward calls are recorded separately; those timed calls exclude greedy selection, sampling, and application-loop overhead, so they are not end-to-end token throughput. The lifecycle report's 1e-5 maximum absolute logit limit was chosen after viewing these captures, so it is post-hoc; predeclare a criterion for the next expanded numerical suite. The selected-vector comparison is not a general correctness claim. At 10 seconds per token, 100 output tokens take about 16 minutes 40 seconds, plus prompt prefill; Ares counters do not validate physical N64 throughput. The current samples in [the generated-samples report](PHASE0_GENERATED_SAMPLES.md) show why runtime correctness must stay separate from model usefulness: this 2M-parameter WikiText base model currently produces weak, incoherent continuations.

Keep the architecture, tokenizer, model size, precision, and product-quality claims provisional. As the first path gains numerical, RSP, and physical-calibration evidence, use measured memory and latency together with visible output to decide whether to invest next in better training, a smaller/faster model, a larger/slower model, or runtime optimization. Do not introduce size tiers based only on the current emulator fixtures.

The frozen hybrid seed-42 checkpoint has now been serialized as an aligned, self-describing INT8 v2 model pack. The pack contains 52 tensors and is 2,073,808 B. Its native Ares loader validates tensor identities/shapes, bounds, alignment, finite FP32 values, positive finite scales, and code limits, while keeping only one resident payload copy. With 131,072 B of FP32 KV, 4,096 B of FP32 convolution history, and 45,952 B of planned auxiliary buffers, the requested live set is 2,257,008 B. The fixed-prompt decoder has run under Ares for all three lengths at 4 MiB and for the 3-word fixture at 8 MiB. See the residency [4 MiB capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-4m-2026-10-01.md), [8 MiB capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-8m-2026-10-01.md), decoder captures for [3 words at 4 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-4m-2026-10-01.md), [3 words at 8 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8m-2026-10-01.md), [8 words at 4 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8word-4m-2026-10-01.md), and [16 words at 4 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-16word-4m-2026-10-01.md). The reports preserve heap limitations and do not establish physical cartridge performance.

## Next actions

1. Before broadening the numerical fixture suite, apply the lifecycle checker's host-reference finite-value, per-token position/ID, and full-vector top-two checks across the existing prompt suite; predeclare the numeric criterion. Then add arbitrary tokenizer/UI support if it remains in the intended first application scope.
2. Compare CPU INT8, staged RSP, and direct compact-INT8 RSP on the 8,192×128 readout with saved activations; if direct RSP wins, integrate it into the full decoder. Use a dense-GQA control to separate mixer effects.
3. Compare guest counters with the approximate 10-second-per-token working budget, but do not translate Ares into physical tokens/s. If physical N64+Expansion Pak+SummerCart64 are available, calibrate CPU/RSP execution, PI reads, SD staging, and overlap separately.
4. Use the working path, measured costs, and visible output to decide whether the next investment should target training, vocabulary/model sizing, or runtime optimization. Keep tiny sparse MoE as a separate storage/routing control.
5. Use GPT-6.1 Sol Medium to review distilled foundational choices and implementation evidence. Astra may help if fixed-point proofs become intricate or measured quality, memory, and physical performance conflict; it is not needed for the current evidence gate.
6. Keep final architecture and runtime selection contingent on representative quantized execution, actual deployment memory/cost, and physical calibration evidence.
