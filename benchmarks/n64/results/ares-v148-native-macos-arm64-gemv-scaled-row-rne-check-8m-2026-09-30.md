# FP32 per-row scale GEMV reference — Ares native macOS/arm64

- Raw log: `benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-rne-check-2026-09-30.log`
- Log SHA-256: `eb116a80674149d014275ed77926020c2480c8d24120efd31436374cad181ebb`
- ROM SHA-256: `1405af9d9cf9981cf20f4b0517fd5faf42af6f981deffcd7e6b8e4eec397626c`
- ROM record: `libdragon=e356bf3,gcc=16.2.0,emulog=1,ticks_per_sec=46875000,rdram_bytes=8388608,expansion_pak=1`
- Complete marker: present; Ares cache/memory warnings: 0
- Scaled records: 10 shape/sample correctness records; dot mismatches CPU INT4/RSP INT4/RSP INT8 = 0/0/0; CPU/RSP INT4 output-checksum mismatches = 0.
- RNE tie semantics: 0 mismatches across 8 explicit positive/negative tie cases.

The recorded ticks are N64 guest CP0 Count measurements under Ares v148, not physical N64 calibration.

## Arithmetic contract

`T64BENCH,GEMV_SCALED_SEMANTICS,weight_int4=symmetric_max_abs_over_7_clamp[-7,7],weight_int8=symmetric_max_abs_over_127_clamp[-127,127],rounding=nearest_ties_even,activation=signed_int8_common_scale_1_over_128_clamp[-127,127],all_zero_weight_row_scale=1,all_zero_activation_remains_zero,epilogue_order=(float(dot)*weight_scale)*activation_scale+bias,bias=float32,fp32_contraction=disabled_by_target_no_fused_multiply_add`

The fixture uses deterministic synthetic weights and activations. Activation inputs lie exactly on the 1/128 grid, so this gate isolates per-row weight quantization; it does not estimate trained-model quality or activation quantization loss. All-zero weight rows use scale 1 and zero quantized weights. The activation all-zero sample produces bias-only output.

## Five-sample median timing

Each path reports activation preparation, dot or RSP command/synchronization, FP32 scale/bias epilogue with output consumption, and direct complete-path time. INT8 weights are stored as INT8 fixtures and widened to INT16 for the current RSP kernel; that control does not yet represent a final compact deployed layout.

| Shape | Path | Activation prep | Dot | RSP command + sync | FP32 epilogue + consume | Complete path |
|---|---|---:|---:|---:|---:|---:|
| 512 × 128 | cpu_i4 | 6,971 (0.149 ms) | 886,444 (18.911 ms) | 0 (0.000 ms) | 29,696 (0.634 ms) | 923,131 (19.693 ms) |
| 512 × 128 | rsp_i4 | 8,546 (0.182 ms) | 0 (0.000 ms) | 348,350 (7.431 ms) | 30,384 (0.648 ms) | 387,365 (8.264 ms) |
| 512 × 128 | rsp_i8 | 7,245 (0.155 ms) | 0 (0.000 ms) | 127,534 (2.721 ms) | 30,363 (0.648 ms) | 165,183 (3.524 ms) |
| 128 × 512 | cpu_i4 | 27,086 (0.578 ms) | 884,612 (18.872 ms) | 0 (0.000 ms) | 7,129 (0.152 ms) | 918,827 (19.602 ms) |
| 128 × 512 | rsp_i4 | 28,915 (0.617 ms) | 0 (0.000 ms) | 324,384 (6.920 ms) | 5,943 (0.127 ms) | 359,228 (7.664 ms) |
| 128 × 512 | rsp_i8 | 28,751 (0.613 ms) | 0 (0.000 ms) | 105,726 (2.255 ms) | 6,637 (0.142 ms) | 141,157 (3.011 ms) |

Ares RSP complete-path INT4/INT8 ratios: ffn_expand_128: 2.35×; ffn_contract_128: 2.54×.

## Quantized-dot accuracy

Errors are maximum absolute output errors in micro-units (1 unit = 1e-6 output units) across all samples. FP32 arithmetic error compares the deployed ordered FP32 epilogue with a double-precision evaluation of the same quantized dot and stored FP32 scales/bias. Quantization error compares that high-precision quantized result with the original synthetic FP32-weight dot.

| Shape | FP32 arithmetic INT4 | Weight quantization INT4 | FP32 arithmetic INT8 | Weight quantization INT8 |
|---|---:|---:|---:|---:|
| 512 × 128 | 0.000000 | 2.630859 | 0.000001 | 0.146561 |
| 128 × 512 | 0.000000 | 1.626953 | 0.000001 | 0.114927 |

## Weight and scale footprint

| Shape | INT4 packed weights | INT4 FP32 row scales | INT8 source weights | INT8 expanded RSP weights | INT8 FP32 row scales | Zero rows | INT4 ties | INT8 ties | Scaled fixture buffer payload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 × 128 | 32,768 B | 2,048 B | 65,536 B | 131,072 B | 2,048 B | 5 | 15,624 | 2,248 | 514,944 B |
| 128 × 512 | 32,768 B | 512 B | 65,536 B | 131,072 B | 512 B | 2 | 15,715 | 2,191 | 500,736 B |

Weight quantization/packing/widening setup took 10,237,539 guest ticks for ffn_expand_128 / 10,345,240 guest ticks for ffn_contract_128; it is one-time fixture initialization, not included in the per-token path timings.
The scaled fixture buffer payload is the sum of the arrays directly allocated by this benchmark shape. It excludes persistent ROM/BSS, allocator overhead, and libdragon heap reserves, so it is not a process-wide peak-RDRAM measurement.

## Limits and next gate

- This is a two-shape scaled GEMV reference, not a complete SwiGLU block. It excludes SiLU, gate multiplication, down-projection requantization, and model-state movement.
- CPU COP1 timing is measured with the FP32 epilogue on the consumed output. A fixed-point/RSP epilogue is only warranted if this cost remains material inside the complete block.
- Quantization error is from deterministic synthetic values, not trained weights or a matched miniature. Keep architecture/runtime selection open.
- Physical N64+Expansion Pak+SummerCart64 calibration is still required to convert these Ares counters into hardware throughput claims.

## Reproduce the report

```sh
python3 benchmarks/n64/summarize_gemv_scaled.py \
  benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-rne-check-2026-09-30.log \
  --rom benchmarks/n64/results/tensor64-bench-scaled-row-rne-check-8m-2026-09-30.z64 \
  --output <report-path>.md
```
