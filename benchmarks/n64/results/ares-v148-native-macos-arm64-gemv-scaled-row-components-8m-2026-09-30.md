# FP32 per-row scale GEMV reference — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-components-2026-09-30.log`
- Log SHA-256: `b8184035ae42269a4104f7de50145773437992983631cd5ec856693aa261e136`
- ROM SHA-256: `ac69daef443ae615b4ef6e1f9868c51ddd12b5a6e2525ee0b01a5c5d56b05c62`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- Scaled records: 10 shape/sample correctness records; dot mismatches CPU INT4/RSP INT4/RSP INT8 = 0/0/0; CPU/RSP INT4 output-checksum mismatches = 0.
- RNE tie semantics: 0 mismatches across 8 explicit positive/negative tie cases.

The recorded ticks are N64 guest CP0 Count measurements under Ares v148, not physical N64 calibration.

## Arithmetic contract

`T64BENCH,GEMV_SCALED_SEMANTICS,weight_int4=symmetric_max_abs_over_7_clamp[-7,7],weight_int8=symmetric_max_abs_over_127_clamp[-127,127],rounding=nearest_ties_even,activation=signed_int8_common_scale_1_over_128_clamp[-127,127],all_zero_weight_row_scale=1,all_zero_activation_remains_zero,epilogue_order=(float(dot)*weight_scale)*activation_scale+bias,bias=float32,fp32_contraction=disabled_by_target_no_fused_multiply_add`

The fixture uses deterministic synthetic weights and activations. Activation inputs lie exactly on the 1/128 grid, so this gate isolates per-row weight quantization; it does not estimate trained-model quality or activation quantization loss. Its synthetic row scales are powers of two (0.25, 0.5, or 1), so the very small measured FP32 arithmetic error is especially favorable and should not be generalized to arbitrary model scales. All-zero weight rows use scale 1 and zero quantized weights. The activation all-zero sample produces bias-only output.

## Five-sample median timing

Each path reports activation preparation, dot or RSP command/synchronization, separately timed RSP dot-buffer cache-alias invalidation calls, the FP32 scale/bias epilogue loop, a separate FNV checksum scan that consumes every output, and direct complete-path time. The epilogue loop includes dot/scale/bias loads, integer-to-float conversion, ordered FP32 multiply/add operations, and output stores; it is not arithmetic latency alone. The RSP command interval contains block submission and wait; the invalidation column sums calls before and after it. These dot buffers come from malloc_uncached and the CPU reads their uncached aliases, so this capture does not establish the invalidations as required deployed coherency work. CPU command and invalidation fields are zero. INT8 weights are stored as INT8 fixtures and widened to INT16 for the current RSP kernel; that control does not yet represent a final compact deployed layout.

| Shape | Path | Activation prep | Dot | RSP command + sync | RSP dot-buffer invalidation calls | FP32 scale/bias epilogue loop | FNV output consume | Complete path |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 512 × 128 | cpu_i4 | 7,018 (0.150 ms) | 885,955 (18.900 ms) | 0 (0.000 ms) | 0 (0.000 ms) | 20,353 (0.434 ms) | 10,344 (0.221 ms) | 923,848 (19.709 ms) |
| 512 × 128 | rsp_i4 | 8,523 (0.182 ms) | 0 (0.000 ms) | 348,125 (7.427 ms) | 608 (0.013 ms) | 20,669 (0.441 ms) | 12,784 (0.273 ms) | 390,775 (8.337 ms) |
| 512 × 128 | rsp_i8 | 7,240 (0.154 ms) | 0 (0.000 ms) | 127,264 (2.715 ms) | 628 (0.013 ms) | 20,693 (0.441 ms) | 12,741 (0.272 ms) | 168,579 (3.596 ms) |
| 128 × 512 | cpu_i4 | 27,134 (0.579 ms) | 884,496 (18.869 ms) | 0 (0.000 ms) | 0 (0.000 ms) | 4,789 (0.102 ms) | 2,664 (0.057 ms) | 919,083 (19.607 ms) |
| 128 × 512 | rsp_i4 | 28,728 (0.613 ms) | 0 (0.000 ms) | 324,401 (6.921 ms) | 204 (0.004 ms) | 3,388 (0.072 ms) | 2,688 (0.057 ms) | 359,445 (7.668 ms) |
| 128 × 512 | rsp_i8 | 28,747 (0.613 ms) | 0 (0.000 ms) | 105,695 (2.255 ms) | 183 (0.004 ms) | 4,370 (0.093 ms) | 2,663 (0.057 ms) | 141,730 (3.024 ms) |

Ares RSP complete-path INT4/INT8 ratios: ffn_expand_128: 2.32×; ffn_contract_128: 2.54×.

## Quantized-dot accuracy

The raw log records maximum absolute output errors in micro-units (1 micro-unit = 1e-6 output units); this table converts them back to output units and takes the maximum across all samples. FP32 arithmetic error compares the deployed ordered FP32 epilogue with a double-precision evaluation of the same quantized dot and stored FP32 scales/bias. Quantization error compares that high-precision quantized result with the original synthetic FP32-weight dot.

| Shape | FP32 arithmetic INT4 | Weight quantization INT4 | FP32 arithmetic INT8 | Weight quantization INT8 |
|---|---:|---:|---:|---:|
| 512 × 128 | 0.000000 | 2.630859 | 0.000001 | 0.146561 |
| 128 × 512 | 0.000000 | 1.626953 | 0.000001 | 0.114927 |

## Weight and scale footprint

| Shape | INT4 packed weights | INT4 FP32 row scales | INT8 source weights | INT8 expanded RSP weights | INT8 FP32 row scales | Zero rows | INT4 ties | INT8 ties | Scaled fixture buffer payload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 × 128 | 32,768 B | 2,048 B | 65,536 B | 131,072 B | 2,048 B | 5 | 15,624 | 2,248 | 514,944 B |
| 128 × 512 | 32,768 B | 512 B | 65,536 B | 131,072 B | 512 B | 2 | 15,715 | 2,191 | 500,736 B |

Weight quantization/packing/widening setup took 10,237,231 guest ticks for ffn_expand_128 / 10,343,791 guest ticks for ffn_contract_128; it is one-time fixture initialization, not included in the per-token path timings.
The scaled fixture buffer payload is the sum of the arrays directly allocated by this benchmark shape. It excludes persistent ROM/BSS, allocator overhead, and libdragon heap reserves, so it is not a process-wide peak-RDRAM measurement.

## Limits and next gate

- This is a two-shape scaled GEMV reference, not a complete SwiGLU block. It excludes SiLU, gate multiplication, down-projection requantization, and model-state movement.
- The FP32 epilogue-loop column includes operand loads, conversion, arithmetic, and output stores; the FNV checksum scan is separate. The direct complete path includes both and the timed RSP alias-invalidation calls. Since the dot buffers are uncached and consumed through uncached aliases, do not count those calls as proven necessary handoff cost. This isolated GEMV does not predict what a full-block consumer can fuse or remove. Consider a fixed-point/RSP epilogue only if the measured removable CPU work remains material in a complete block.
- Quantization error is from deterministic synthetic values, not trained weights or a matched miniature. Keep architecture/runtime selection open.
- Physical N64+Expansion Pak+SummerCart64 calibration is still required to convert these Ares counters into hardware throughput claims.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv_scaled.py \
  benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-components-2026-09-30.log \
  --rom benchmarks/n64/results/tensor64-bench-scaled-row-components-8m-2026-09-30.z64 \
  --output <report-path>.md
```
