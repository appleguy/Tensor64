# Benchmark Request `003_custom_triton_kernels`

## Purpose
1. Validate custom Triton kernels (`_tile_fake_quant_2d_kernel`, `_tile_fake_quant_3d_stacked_kernel`, `_swiglu_packed_fwd_kernel`, `_swiglu_packed_bwd_kernel`, `_engram_row_fake_quant_kernel`, `_engram_rms_gated_add_fwd_kernel`, `_cross_entropy_fwd_bwd_kernel`) on RTX 4090 (`sm_89`, `triton 3.8.0`).
2. Measure isolated and combined step throughput (`tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`) and capture `torch.profiler` top-20 CUDA kernels with all custom Triton kernels enabled on **A2 MoE** (`a2_moe`) and **CDB3 Dense** (`cdb3_dense`).

## Max Wall-Clock Budget
`<= 8 minutes` total on one free RTX 4090 (`sm_89`).

## Exact Commands (Windows PowerShell / CMD on WRX80)

```powershell
$PY = "T:\z-scratch\t64q1\torch_upgrade_20261020\Scripts\python.exe"
$OUT = "docs\research_notes\kernel_opt_20261023\bench_results\003_custom_triton_kernels"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

# 1. Run parameterized Triton kernel numerics tests on CUDA (~20 s)
& $PY -m unittest experiments/t64_quality/test_triton_kernels_v1.py > "$OUT\triton_unit_tests_cuda.txt" 2>&1

# 2. Isolated custom kernel benchmarks on A2 MoE (B=32, S=256, accum=16, QAT=True)
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry,qat_fast > "$OUT\a2_triton_qat_fast.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry,engram_fast,engram_sparse_adam > "$OUT\a2_triton_engram_fast.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry,moe_triton > "$OUT\a2_triton_moe_fast.json"

# 3. Full combined custom Triton + library stack on A2 MoE (eager + compiled) with profiler top-20
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --profile-dir "$OUT\prof_a2_full_opt" --flags defer_telemetry,qat_fast,qat_loop_cache,engram_fast,engram_sparse_adam,moe_triton,sdpa_enable_gqa,fused_ce_triton,pack_projections > "$OUT\a2_full_opt_eager.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --compile model --warmup 2 --steps 5 --profile-dir "$OUT\prof_a2_full_opt_compiled" --flags defer_telemetry,qat_fast,qat_loop_cache,engram_fast,engram_sparse_adam,moe_triton,sdpa_enable_gqa,fused_ce_triton,pack_projections > "$OUT\a2_full_opt_compiled.json"

# 4. Full combined custom Triton + library stack on CDB3 Dense (compiled) with profiler top-20
& $PY experiments\t64_quality\bench_step.py --preset cdb3_dense --compile model --warmup 2 --steps 5 --profile-dir "$OUT\prof_cdb3_full_opt_compiled" --flags defer_telemetry,qat_fast,qat_loop_cache,engram_fast,engram_sparse_adam,sdpa_enable_gqa,fused_ce_triton,pack_projections > "$OUT\cdb3_full_opt_compiled.json"
```

## Expected Output Files & Fields in `bench_results/003_custom_triton_kernels/`
- `triton_unit_tests_cuda.txt`: `OK`
- `a2_triton_*.json`, `a2_full_opt_*.json`, `cdb3_full_opt_compiled.json`:
  - `tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`, `last_loss`, `last_aux`, `last_grad_norm`, `top20_kernels`
- `prof_*/summary.json`: `step`, `wall_ms`, `top20`
