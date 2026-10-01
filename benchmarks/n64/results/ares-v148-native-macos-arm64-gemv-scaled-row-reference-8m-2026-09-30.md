# FP32 per-row scale GEMV reference — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-gemv-2026-09-30.log`
- Log SHA-256: `4954eae6a50c2f4eb0de77e88bb2dd5638264592f7aed78c9e306eabde961b85`
- ROM SHA-256: `b47aef77cbec72e3cd859c7dac6a14173e99c17c6fed08ce37da98f2ab962b6e`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- Scaled records: 10 shape/sample correctness records; dot mismatches CPU INT4/RSP INT4/RSP INT8 = 0/0/0; CPU/RSP INT4 output-checksum mismatches = 0.

The recorded ticks are N64 guest CP0 Count measurements under Ares v148, not physical N64 calibration.

## Arithmetic contract

`T64BENCH,GEMV_SCALED_SEMANTICS,weight_int4=symmetric_max_abs_over_7_clamp[-7,7],weight_int8=symmetric_max_abs_over_127_clamp[-127,127],rounding=nearest_ties_even,activation=signed_int8_common_scale_1_over_128_clamp[-127,127],all_zero_weight_row_scale=1,all_zero_activation_remains_zero,epilogue_order=(float(dot)*weight_scale)*activation_scale+bias,bias=float32,fp32_contraction=disabled_by_target_no_fused_multiply_add`

The fixture uses deterministic synthetic weights and activations. Activation inputs lie exactly on the 1/128 grid, so this gate isolates per-row weight quantization; it does not estimate trained-model quality or activation quantization loss. All-zero weight rows use scale 1 and zero quantized weights. The activation all-zero sample produces bias-only output.

## Five-sample median timing

Each path reports activation preparation, dot or RSP command/synchronization, FP32 scale/bias epilogue with output consumption, and direct complete-path time. INT8 weights are stored as INT8 fixtures and widened to INT16 for the current RSP kernel; that control does not yet represent a final compact deployed layout.

| Shape | Path | Activation prep | Dot | RSP command + sync | FP32 epilogue + consume | Complete path |
|---|---|---:|---:|---:|---:|---:|
| 512 × 128 | cpu_i4 | 7,019 (0.150 ms) | 885,858 (18.898 ms) | 0 (0.000 ms) | 29,696 (0.634 ms) | 922,573 (19.682 ms) |
| 512 × 128 | rsp_i4 | 8,619 (0.184 ms) | 0 (0.000 ms) | 348,049 (7.425 ms) | 30,267 (0.646 ms) | 386,971 (8.255 ms) |
| 512 × 128 | rsp_i8 | 7,315 (0.156 ms) | 0 (0.000 ms) | 127,487 (2.720 ms) | 30,289 (0.646 ms) | 165,115 (3.522 ms) |
| 128 × 512 | cpu_i4 | 27,135 (0.579 ms) | 884,400 (18.867 ms) | 0 (0.000 ms) | 7,129 (0.152 ms) | 918,663 (19.598 ms) |
| 128 × 512 | rsp_i4 | 28,845 (0.615 ms) | 0 (0.000 ms) | 324,522 (6.923 ms) | 5,893 (0.126 ms) | 359,282 (7.665 ms) |
| 128 × 512 | rsp_i8 | 28,844 (0.615 ms) | 0 (0.000 ms) | 105,685 (2.255 ms) | 6,594 (0.141 ms) | 141,123 (3.011 ms) |

## Quantized-dot accuracy

Errors are maximum absolute output errors in micro-units (1 unit = 1e-6 output units) across all samples. FP32 arithmetic error compares the deployed ordered FP32 epilogue with a double-precision evaluation of the same quantized dot and stored FP32 scales/bias. Quantization error compares that high-precision quantized result with the original synthetic FP32-weight dot.

| Shape | FP32 arithmetic INT4 | Weight quantization INT4 | FP32 arithmetic INT8 | Weight quantization INT8 |
|---|---:|---:|---:|---:|
| 512 × 128 | 0.000000 | 2.630859 | 0.000001 | 0.146561 |
| 128 × 512 | 0.000000 | 1.626953 | 0.000001 | 0.114927 |

## Weight and scale footprint

| Shape | INT4 packed weights | INT4 FP32 row scales | INT8 source weights | INT8 expanded RSP weights | INT8 FP32 row scales | Zero rows | INT4 ties | INT8 ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 × 128 | 32,768 B | 2,048 B | 65,536 B | 131,072 B | 2,048 B | 5 | 15,624 | 2,248 |
| 128 × 512 | 32,768 B | 512 B | 65,536 B | 131,072 B | 512 B | 2 | 15,715 | 2,191 |

Weight quantization/packing/widening setup took 10,236,064 guest ticks for ffn_expand_128 / 10,341,140 guest ticks for ffn_contract_128; it is one-time fixture initialization, not included in the per-token path timings.

## Limits and next gate

- This is a two-shape scaled GEMV reference, not a complete SwiGLU block. It excludes SiLU, gate multiplication, down-projection requantization, and model-state movement.
- CPU COP1 timing is measured with the FP32 epilogue on the consumed output. A fixed-point/RSP epilogue is only warranted if this cost remains material inside the complete block.
- Quantization error is from deterministic synthetic values, not trained weights or a matched miniature. Keep architecture/runtime selection open.
- Physical N64+Expansion Pak+SummerCart64 calibration is still required to convert these Ares counters into hardware throughput claims.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv_scaled.py \
  benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-gemv-2026-09-30.log \
  --rom benchmarks/n64/results/tensor64-bench-scaled-row-reference-8m-2026-09-30.z64 \
  --output <report-path>.md
```
