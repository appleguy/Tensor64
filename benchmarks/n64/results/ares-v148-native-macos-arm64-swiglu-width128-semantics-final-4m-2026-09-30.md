# Width-128 SwiGLU block reference — Ares native macOS/arm64

- Raw log: results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.log
- Log SHA-256: 8c19b550a6df1594e703e49aefd2de27030ba838062e82ef188cdd4d2f633f50
- ROM SHA-256: 961b9393b1e1eb8e4365d14cf7b45c40e0640ef6deee111209aaec26f5344d84
- ROM record: libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=4194304,expansion_pak=0
- Complete marker: present; Ares cache/memory warnings: 0
- Correctness: 10 path/sample records; gate/up/down dot mismatches = 0/0/0; max dot errors = 0/0/0.
- Ties-to-even: 0 mismatches across 8 explicit positive/negative cases.

Ticks are N64 guest CP0 Count measurements under Ares v148, not physical N64 calibration.

## Arithmetic contract

T64BENCH,SWIGLU_SEMANTICS,width=128,hidden=512,weights=int4_rowwise_symmetric_max_over_7_clamp[-7,7]_or_int8_max_over_127_clamp[-127,127],rounding=nearest_ties_even,input=int8_scale_1_over_128,gate_up_epilogue=(float(dot)*weight_scale)*input_scale+bias,activation=sigmoid_f32=1/(1+expf(-gate)),silu_f32=gate*sigmoid_f32,product=silu_f32*up_fp32,intermediate_scale=max_abs(product)/127_or_1_if_zero,intermediate_int8=nearest_ties_even_clamp[-127,127],down_epilogue=(float(dot)*weight_scale)*intermediate_scale+bias,bias=float32,fp32_contraction=disabled_by_target_no_fused_multiply_add

The block is width 128 → hidden width 512 → width 128. Gate/up use the same signed INT8 input at scale 1/128. Weights use symmetric per-row INT4 (max_abs/7, clamp −7…7) or INT8 (max_abs/127, clamp −127…127), ties-to-even; all-zero rows use scale 1. The CPU applies ordered FP32 row-scale epilogues, then the implemented activation sequence is sigmoid_f32=1/(1+expf(-gate)), silu_f32=gate*sigmoid_f32, product_f32=silu_f32*up_f32. It discovers max_abs(product_f32)/127 for that sample (or scale 1 if zero), requantizes to signed INT8 with ties-to-even and clamp −127…127, then sends the hidden vector to the RSP down projection.

Weights and inputs are deterministic synthetic values. The input lies exactly on the 1/128 grid, so initial input quantization is exact; intermediate values are produced by the block and requantized per sample. The synthetic weights are generated as integer steps divided by 127 and multiplied by a row peak, making INT8 reconstruction nearly exact by construction. The near-zero INT8 weight-error entries are therefore not representative evidence for trained FP32 weights. This is an explicit reference contract, not a final SiLU/intermediate format or a model-quality result.

## Five-sample median timing

The complete interval includes input preparation, three RSP block submissions and waits, three CPU FP32 epilogue loops, SiLU/product, max-abs discovery and intermediate requantization, and an FNV scan of every final output. Each epilogue loop includes dot/scale/bias loads, conversion, arithmetic, and output stores. Uncached dot/activation buffers are passed to the RSP and read through uncached aliases, so no cache-alias invalidation is timed. Weight quantization/packing and command construction are one-time setup and excluded from per-sample timing.

| Component | RSP INT4 | Widened INT8 RSP |
|---|---:|---:|
| Input prep | 7,818 (0.167 ms) | 8,082 (0.172 ms) |
| Gate command + wait | 347,997 (7.424 ms) | 127,234 (2.714 ms) |
| Gate FP32 epilogue loop | 24,775 (0.529 ms) | 23,241 (0.496 ms) |
| Up command + wait | 347,984 (7.424 ms) | 127,379 (2.717 ms) |
| Up FP32 epilogue loop | 22,929 (0.489 ms) | 24,841 (0.530 ms) |
| SiLU + product | 89,175 (1.902 ms) | 90,433 (1.929 ms) |
| Intermediate max + INT8 requant | 43,173 (0.921 ms) | 43,180 (0.921 ms) |
| Down command + wait | 324,050 (6.913 ms) | 105,545 (2.252 ms) |
| Down FP32 epilogue loop | 5,893 (0.126 ms) | 5,833 (0.124 ms) |
| Final output consume | 3,114 (0.066 ms) | 3,496 (0.075 ms) |
| Complete block | 1,217,038 (25.963 ms) | 558,730 (11.920 ms) |

RSP INT4/INT8 complete-path ratio: 2.18×.
The three FP32 epilogue loops account for 53,597/1,217,038 INT4 ticks (4.40%) and 53,915/558,730 widened-INT8 ticks (9.65%). If they vanished at zero replacement cost, isolated-path ceilings would be 1.046× and 1.107× speedup. These are optimistic arithmetic on measured medians, not predicted gains from an RSP replacement.
SiLU/product plus dynamic max/requantization takes 132,348/1,217,038 INT4 ticks (10.87%) and 133,613/558,730 widened-INT8 ticks (23.91%). If the epilogues plus these stages all vanished at zero replacement cost, isolated-path ceilings would be 1.180× and 1.505×. This is a different, much larger optimization boundary with new numerical and handoff costs; it is not an expected gain.

## Accuracy and quantization

The raw log stores maximum absolute errors in micro-units (1 micro-unit = 1e-6 output units); this table converts them to output units and takes the maximum across samples. A displayed 0.000000 means the error is below about 0.5e-6, not that it is exactly zero. Gate/up weight errors compare quantized linear results with source FP32 matrices in FP64. FP32 epilogue errors compare the ordered result with an FP64 evaluation of the same integer dot/scales/bias. SiLU/product error compares the implemented FP32 operation sequence with a double evaluation on FP32 projection outputs. Intermediate error compares dequantized INT8 hidden values with the FP32 product. Down weight error holds that dequantized hidden vector fixed. Complete output error compares with the entire source-FP32-weight block in FP64. These are distinct comparisons with different quantities held fixed; their maxima cannot be summed into a causal error budget.

| Path | Gate weight quant | Up weight quant | Gate FP32 arithmetic | Up FP32 arithmetic | SiLU/product FP32 | Intermediate INT8 quant | Down weight quant | Down FP32 arithmetic | Complete output vs FP64 |
|---|---|---|---|---|---|---|---|---|---|
| rsp_i4 | 1.180638 | 1.152682 | 0.000000 | 0.000001 | 0.000003 | 0.115760 | 9.094737 | 0.000004 | 28.973215 |
| rsp_i8 | 0.000001 | 0.000001 | 0.000001 | 0.000001 | 0.000002 | 0.113602 | 0.000007 | 0.000006 | 2.014863 |

## Intermediate scale and memory

| Path | Intermediate scale min–max | Product max-abs min–max | RNE ties | Clipped | Zero vectors |
|---|---:|---:|---:|---:|---:|
| rsp_i4 | 0.0001032692–0.2316042 | 0.01311518–29.41374 | 0 | 0 | 0 |
| rsp_i8 | 0.0001032692–0.2275128 | 0.01311518–28.89412 | 0 | 0 | 0 |

Resident weight/scale/bias payload if only one representation is retained: INT4 107,520 B; compact INT8 source 205,824 B; widened INT8 RSP 402,432 B. The benchmark allocates both INT4 and INT8 forms simultaneously.
newlib mallinfo after both paths and command buffers were allocated: heap arena 1,481,624 B; live allocator use 1,478,408 B (increase from before block 723,728 B); free chunks within that arena 3,216 B. The live delta includes both representations, reference/work buffers, and command allocations; it is not one-path deployment memory or process-wide peak RDRAM. Configured RDRAM: 4,194,304 B.
Weight generation/quantization/packing took 60,102,476 guest ticks; RSP command construction took 6,845. Both are reported separately and excluded from per-sample timing.

## Limits and next gate

- INT8 source weights are widened to INT16 for the current RSP kernel; this does not measure compact INT8 deployment performance.
- SiLU and per-token max-abs scaling are CPU reference operations; alternate approximations and intermediate formats may change both quality and timing.
- The five samples are four related grid-aligned inputs plus a zero-input case; biases make the zero-input case produce a nonzero hidden vector. No intermediate zero-vector, clipping, or tie case occurred in this capture.
- The next quality/performance gate should use matched-miniature weights and activation traces, repeated measurements on the same inputs, and explicit range/tie/zero edge fixtures. Keep the present FP32 path as the baseline.
- Synthetic weights do not establish language quality or matched-miniature results.
- Physical N64+Expansion Pak+SummerCart64 measurements are required before converting Ares ratios into hardware performance claims.

Reproduce with: python3 benchmarks/n64/summarize_swiglu.py LOG --rom ROM --output REPORT.md
