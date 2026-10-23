# Benchmark Request `002_library_and_stack_flags`

## Purpose
Measure steady-state step throughput (`tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`) and numerical parity (`last_loss`, `last_aux`, `last_grad_norm`) on RTX 4090 (`sm_89`) for the Increment 2 library and training-stack optimization flags individually and combined on both **A2 MoE** (`a2_moe`) and **CDB3 Dense** (`cdb3_dense`).

## Max Wall-Clock Budget
`<= 8 minutes` total on one free RTX 4090 (`sm_89`).

## Exact Commands (Windows PowerShell / CMD on WRX80)

```powershell
$PY = "T:\z-scratch\t64q1\torch_upgrade_20261020\Scripts\python.exe"
$OUT = "docs\research_notes\kernel_opt_20261023\bench_results\002_library_and_stack_flags"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

# 1. Run unit & numerical parity tests on CUDA (~15 s)
& $PY -m unittest experiments/t64_quality/test_kernel_optimizations.py > "$OUT\unit_tests_cuda.txt" 2>&1

# 2. A2 MoE incremental flag ladder (B=32, S=256, accum=16, QAT=True)
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry > "$OUT\a2_01_defer_telemetry.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry,qat_loop_cache > "$OUT\a2_02_qat_loop_cache.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry,qat_loop_cache,engram_sparse_adam > "$OUT\a2_03_engram_sparse_adam.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry,qat_loop_cache,engram_sparse_adam,moe_grouped_mm > "$OUT\a2_04_moe_grouped_mm.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --warmup 2 --steps 5 --flags defer_telemetry,qat_loop_cache,engram_sparse_adam,moe_grouped_mm,sdpa_enable_gqa,fused_ce_chunked,pack_projections > "$OUT\a2_05_stack_combined.json"

# 3. CDB3 Dense combined library/stack flags + compile mode (B=64, S=256, accum=8, QAT=True)
& $PY experiments\t64_quality\bench_step.py --preset cdb3_dense --compile model --warmup 2 --steps 5 --flags qat_loop_cache,engram_sparse_adam,sdpa_enable_gqa,fused_ce_chunked,pack_projections > "$OUT\cdb3_01_stack_compiled.json"
& $PY experiments\t64_quality\bench_step.py --preset cdb3_dense --compile model --compile-mode max-autotune-no-cudagraphs --warmup 2 --steps 5 --flags qat_loop_cache,engram_sparse_adam,sdpa_enable_gqa,fused_ce_chunked,pack_projections > "$OUT\cdb3_02_stack_max_autotune.json"
```

## Expected Output Files & Fields in `bench_results/002_library_and_stack_flags/`
- `unit_tests_cuda.txt`: `OK`
- `a2_01_*.json` .. `a2_05_*.json` & `cdb3_01_*.json` .. `cdb3_02_*.json`:
  - `tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`, `last_loss`, `last_aux`, `last_grad_norm`, `flags`
