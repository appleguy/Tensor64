# Width-128 SwiGLU block reference — Ares native macOS/arm64

- Raw log: benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-4m-2026-09-30.log
- Log SHA-256: 57b8b5c96c0cf25398d1fed0d9708ecb33c4ecbc2d93ede9697faabfeaf6d5fc
- ROM SHA-256: fefc62304ea3caced13ccf314c739692a8cf1e0a118e8260e75207a6a3750175
- ROM record: libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=4194304,expansion_pak=0
- Complete marker: present; Ares cache/memory warnings: 0
- Correctness: 10 path/sample records; gate/up/down dot mismatches = 0/0/0; max dot errors = 0/0/0.
- Ties-to-even: 0 mismatches across 8 explicit positive/negative cases.

Ticks are N64 guest CP0 Count measurements under Ares v148, not physical N64 calibration.

## Arithmetic contract

T64BENCH,SWIGLU_SEMANTICS,width=128,hidden=512,weights=int4_rowwise_symmetric_max_over_7_clamp[-7,7]_or_int8_max_over_127_clamp[-127,127],rounding=nearest_ties_even,input=int8_scale_1_over_128,gate_up_epilogue=(float(dot)*weight_scale)*input_scale+bias,activation=silu(x)=x/(1+exp(-x))_fp32,product=silu(gate)*up_fp32,intermediate_scale=max_abs(product)/127_or_1_if_zero,intermediate_int8=nearest_ties_even_clamp[-127,127],down_epilogue=(float(dot)*weight_scale)*intermediate_scale+bias,bias=float32,fp32_contraction=disabled_by_target_no_fused_multiply_add

The block is width 128 → hidden width 512 → width 128. Gate/up use the same signed INT8 input at scale 1/128. Weights use symmetric per-row INT4 (max_abs/7, clamp −7…7) or INT8 (max_abs/127, clamp −127…127), ties-to-even; all-zero rows use scale 1. The CPU applies ordered FP32 row-scale epilogues, evaluates SiLU(gate)=gate/(1+exp(-gate)) with expf, multiplies by the up projection, discovers max_abs(product)/127 for the sample (or scale 1 if zero), requantizes to signed INT8 with ties-to-even and clamp −127…127, then sends the hidden vector to the RSP down projection.

Weights and inputs are deterministic synthetic values. The input lies exactly on the 1/128 grid, so initial input quantization is exact; intermediate values are produced by the block and requantized per sample. This is an explicit reference contract, not a final SiLU/intermediate format or a model-quality result.

## Five-sample median timing

The complete interval includes input preparation, three RSP block submissions and waits, three CPU FP32 epilogue loops, SiLU/product, max-abs discovery and intermediate requantization, and an FNV scan of every final output. Each epilogue loop includes dot/scale/bias loads, conversion, arithmetic, and output stores. Uncached dot/activation buffers are passed to the RSP and read through uncached aliases, so no cache-alias invalidation is timed. Weight quantization/packing and command construction are one-time setup and excluded from per-sample timing.

| Component | RSP INT4 | Widened INT8 RSP |
|---|---:|---:|
| Input prep | 7,859 (0.168 ms) | 8,082 (0.172 ms) |
| Gate command + wait | 348,000 (7.424 ms) | 127,270 (2.715 ms) |
| Gate FP32 epilogue loop | 24,775 (0.529 ms) | 23,302 (0.497 ms) |
| Up command + wait | 348,004 (7.424 ms) | 127,358 (2.717 ms) |
| Up FP32 epilogue loop | 21,855 (0.466 ms) | 24,841 (0.530 ms) |
| SiLU + product | 89,164 (1.902 ms) | 90,827 (1.938 ms) |
| Intermediate max + INT8 requant | 43,486 (0.928 ms) | 43,083 (0.919 ms) |
| Down command + wait | 324,284 (6.918 ms) | 105,515 (2.251 ms) |
| Down FP32 epilogue loop | 5,893 (0.126 ms) | 5,833 (0.124 ms) |
| Final output consume | 3,114 (0.066 ms) | 3,496 (0.075 ms) |
| Complete block | 1,217,286 (25.969 ms) | 558,392 (11.912 ms) |

RSP INT4/INT8 complete-path ratio: 2.18×.
The three FP32 epilogue loops account for 52,523/1,217,286 INT4 ticks (4.31%) and 53,976/558,392 widened-INT8 ticks (9.67%). If they vanished at zero replacement cost, isolated-path ceilings would be 1.045× and 1.107× speedup. These are optimistic arithmetic on measured medians, not predicted gains from an RSP replacement.

## Accuracy and quantization

The raw log stores maximum errors in micro-units (1 micro-unit = 1e-6 output units); this table converts them to output units and takes the maximum across samples. Gate/up weight errors compare quantized linear results with source FP32 matrices in FP64. FP32 epilogue errors compare the ordered result with an FP64 evaluation of the same integer dot/scales/bias. SiLU/product error compares the FP32 product with a double evaluation on FP32 projection outputs. Intermediate error compares dequantized INT8 hidden values with the FP32 product. Down weight error holds that dequantized hidden vector fixed. Complete output error compares with the entire source-FP32-weight block in FP64.

| Path | Gate weight quant | Up weight quant | Gate FP32 arithmetic | Up FP32 arithmetic | SiLU/product FP32 | Intermediate INT8 quant | Down weight quant | Down FP32 arithmetic | Complete output vs FP64 |
|---|---|---|---|---|---|---|---|---|---|
| rsp_i4 | 1.180638 | 1.152682 | 0.000000 | 0.000001 | 0.000003 | 0.115760 | 9.094737 | 0.000004 | 28.973215 |
| rsp_i8 | 0.000001 | 0.000001 | 0.000001 | 0.000001 | 0.000002 | 0.113602 | 0.000007 | 0.000006 | 2.014863 |

## Intermediate scale and memory

| Path | Intermediate scale min–max | Product max-abs min–max | RNE ties | Clipped | Zero vectors |
|---|---:|---:|---:|---:|---:|
| rsp_i4 | 0.0001032692–0.2316042 | 0.01311518–29.41374 | 0 | 0 | 0 |
| rsp_i8 | 0.0001032692–0.2275128 | 0.01311518–28.89412 | 0 | 0 | 0 |

Weight payload: INT4 packed weights 98,304 B plus scales 4,608 B; INT8 source weights 196,608 B plus INT16-expanded RSP weights 393,216 B and scales 4,608 B; FP32 biases 4,608 B.
newlib mallinfo after block and command allocation: heap arena 1,481,656 B; live allocator use 1,478,416 B (increase from before block 723,728 B); free chunks within that arena 3,240 B. This is a heap snapshot, not process-wide peak RDRAM. Configured RDRAM: 4,194,304 B.
Weight generation/quantization/packing took 60,132,605 guest ticks; RSP command construction took 6,900. Both are reported separately and excluded from per-sample timing.

## Limits and next gate

- INT8 source weights are widened to INT16 for the current RSP kernel; this does not measure compact INT8 deployment performance.
- SiLU and per-token max-abs scaling are CPU reference operations; alternate approximations and intermediate formats may change both quality and timing.
- Synthetic weights do not establish language quality or matched-miniature results.
- Physical N64+Expansion Pak+SummerCart64 measurements are required before converting Ares ratios into hardware performance claims.

Reproduce with: python3 benchmarks/n64/summarize_swiglu.py LOG --rom ROM --output REPORT.md
