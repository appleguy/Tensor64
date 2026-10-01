# Trained miniature FFN trace benchmark — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-4m-2026-10-01.log`
- Log SHA-256: `a753dcac81b2230ae5680a30599e91b75f297ecead2c5f754ba9d98dc2d8cfea`
- ROM SHA-256: `e7b5359835e4066b4308015c500c3ee383c712cc2f13ec6ce8612851244cd970`
- Trace asset SHA-256: `739b04080b617ef512ca564aaa10886cad1750fcc0ef0d919e283150ba38e0c7`
- ROM build: `e356bf3`, GCC `16.2.0`
- RDRAM: 4,194,304 B; Expansion Pak: `0`
- Ares CLI overrides: `Input/Defocus=Block`, `Nintendo64/ExpansionPak=false`
- Trace manifest SHA-256: `f646d42e4fe9004b0c2217d3ee1474cecf975fc9e745efb1e8c846f0ef0348ef`; tokenizer SHA-256: `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`
- Completion: present; expected/observed FFN trace records: 1152/1152; weight file bytes read: 6,839,040/6,839,040; Ares unusual/warning records: 0
- Exact dot checks: 1,152 records; total mismatches: 0; largest summed per-matrix max error: 0.
- Quantization edge fixtures: **PASS**; explicit-scale cases/ties/clamps/mismatches: 20/11/4/0; dynamic-scale ties/clamps/mismatches: 2/0/0; zero-vector ties/clamps/mismatches: 0/0/0.

Ticks are guest CP0 Count values at the logged N64 clock under Ares v148. They are emulator measurements, not physical console calibration.

## Matched validation traces

The export contains 6 checkpoints across the dense and short-convolution/periodic-GQA families, six layers per checkpoint, and 16 feed-forward input vectors per layer. It quantizes each layer's gate, up, and down matrices to INT4 and INT8. The FFN vectors come from 16 positions sampled across full 128-token WikiText validation windows. This benchmark runs only the SwiGLU FFN block; it does not run attention, convolution, residual layers, the vocabulary head, or token generation.

## Per-trace block latency

Each timed block includes input widening, gate/up/down RSP submissions and waits, ordered CPU FP32 scale epilogues, SiLU/product, dynamic intermediate INT8 quantization, and consumption of every output through a checksum. Weight reads, INT8-to-INT16 expansion, and command construction are separately timed setup stages.

| Model family | Format | Traces | Median block | p95 block | Median RSP commands (gate/up/down) | Median FP32 epilogues (gate/up/down) | Median SiLU + quantization |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense GQA | INT4 | 288 | 595,136 (12.696 ms) | 600,952 (12.820 ms) | 515,141 (10.990 ms) | 14,425 (0.308 ms) | 61,461 (1.311 ms) |
| Dense GQA | Widened INT8 | 288 | 264,707 (5.647 ms) | 270,515 (5.771 ms) | 184,620 (3.939 ms) | 14,425 (0.308 ms) | 61,421 (1.310 ms) |
| Short-convolution + periodic GQA | INT4 | 288 | 594,460 (12.682 ms) | 600,491 (12.810 ms) | 515,141 (10.990 ms) | 14,426 (0.308 ms) | 60,770 (1.296 ms) |
| Short-convolution + periodic GQA | Widened INT8 | 288 | 264,102 (5.634 ms) | 270,162 (5.763 ms) | 184,620 (3.939 ms) | 14,426 (0.308 ms) | 60,785 (1.297 ms) |

The INT8 RSP path widens signed INT8 weights to INT16 before execution. Its latency and memory are therefore a widened-INT8 reference, not a compact-INT8 kernel measurement.

## Numerical agreement with the host reference

The report values below are maximum absolute error and RMSE in output units. The host quantized reference uses the exported quantized weights, validation activations, and matched per-sample activation scale; the FP32 reference uses the source checkpoint weights.

| Model family | Format | Records | Max absolute vs FP32 | Max RMSE vs FP32 | Max absolute vs quantized reference | Max RMSE vs quantized reference |
|---|---:|---:|---:|---:|---:|---:|
| Dense GQA | INT4 | 288 | 0.556222 | 0.192789 | 0.000000 | 0.000000 |
| Dense GQA | Widened INT8 | 288 | 0.070790 | 0.025748 | 0.000000 | 0.000000 |
| Short-convolution + periodic GQA | INT4 | 288 | 0.472549 | 0.168471 | 0.000000 | 0.000000 |
| Short-convolution + periodic GQA | Widened INT8 | 288 | 0.110622 | 0.036665 | 0.000000 | 0.000000 |

Host quantized agreement is a precision/reference check, not a user-quality score. It is distinct from the weight-only retention experiment, which dequantized quantized weights back to FP32 and evaluated language-model loss.

## One-layer staging and working-set observations

The ROM processes one layer and one weight format at a time. The file reader uses cached scratch buffers before copying packed INT4 data to uncached RSP source memory. `mallinfo` deltas therefore describe this benchmark's layer-level allocations and command blocks, not a resident whole-model footprint or process-wide peak RDRAM.

| Format | Layer records | Median heap delta | Source weight bytes | FP32 scale bytes | Expanded INT16 bytes | Median ROM read ticks | Median copy ticks | Median INT8 expansion ticks | Median command-build ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INT4 | 36 | 52,600 B | 49,152 B | 2,560 B | 0 B | 486,390 | 125,033 | 0 | 3,670 |
| Widened INT8 | 36 | 200,056 B | 98,304 B | 2,560 B | 196,608 B | 930,341 | 0 | 377,859 | 3,716 |

Across the captured traces, activation ties / intermediate ties / intermediate clips / zero vectors by family and format:

- Dense GQA, INT4: 0 / 0 / 0 / 0
- Dense GQA, Widened INT8: 0 / 0 / 0 / 0
- Short-convolution + periodic GQA, INT4: 0 / 0 / 0 / 0
- Short-convolution + periodic GQA, Widened INT8: 0 / 0 / 0 / 0

## Limits and next gate

- These traces represent WikiText validation feed-forward inputs at four positions in four evenly spaced windows; they do not cover prompt prefill or autoregressive token-by-token state.
- Ares reads an embedded ROM asset. These timings do not measure SD-card, SummerCart64 SDRAM, USB, or physical PI-transfer costs.
- INT8-to-INT16 expansion is part of setup; compact INT8 RSP execution remains unmeasured. Both paths build command blocks before the timed samples.
- Traced matrix shapes cover only the three SwiGLU FFN projections. A complete decoder still needs attention or convolution kernels, embeddings/readout, normalization, residuals, full-model memory accounting, and per-token timing.
- Explicit quantization fixtures exercise positive and negative ties, both rounding branches, INT8 endpoints and saturation, dynamic scale selection, and the all-zero fallback. They do not replace full-block boundary coverage for every deployment operation.
- The next decision should use these traced costs together with one-format resident-memory measurements and physical N64+Expansion Pak+SummerCart64 calibration. Do not turn Ares timing into a physical tokens/second estimate.

Reproduce the report with: `python3 benchmarks/n64/summarize_model_trace.py benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-4m-2026-10-01.log --rom benchmarks/n64/results/tensor64-bench-miniature-edge-fixtures-2026-10-01.z64 --trace-asset benchmarks/n64/results/tensor64-miniature-traces-2026-10-01.bin --launch-setting Input/Defocus=Block --launch-setting Nintendo64/ExpansionPak=false`
