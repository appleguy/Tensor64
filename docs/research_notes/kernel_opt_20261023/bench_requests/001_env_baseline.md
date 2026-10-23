# Benchmark Request `001_env_baseline`

## Purpose
1. Record exact WRX80 training environment versions (`torch`, `CUDA`, `cuDNN`, `triton`, `MSVC`, `torch._grouped_mm` availability, `F.scaled_dot_product_attention(..., enable_gqa=True)` availability, optional libraries `liger_kernel` / `torchao` / `cut_cross_entropy`).
2. Measure steady-state synthetic baseline step throughput (`tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`) and capture `torch.profiler` top-20 CUDA kernels (`summary.json` + `trace.json`) for both:
   - **CDB3 Dense + Engram v2 (`cdb3_dense`)** (`B=64, S=256, accum=8`, QAT enabled, `--compile model --device-telemetry`)
   - **A2 MoE Static Dispatch + Engram v2 (`a2_moe`)** (`B=32, S=256, accum=16`, QAT enabled, `--moe-dispatch static`)

## Max Wall-Clock Budget
`<= 8 minutes` total on one free RTX 4090 (`sm_89`).

## Exact Commands (Windows PowerShell / CMD on WRX80)

```powershell
$PY = "T:\z-scratch\t64q1\torch_upgrade_20261020\Scripts\python.exe"
$OUT = "docs\research_notes\kernel_opt_20261023\bench_results\001_env_baseline"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

# 1. Environment & feature probe (~5 s)
& $PY -c "import json, sys, torch; import triton; print(json.dumps({'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'triton': triton.__version__, 'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'sm': torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None, 'has_grouped_mm': hasattr(torch, '_grouped_mm')}, indent=2))" > "$OUT\env_versions.json"

# 2. CDB3 Dense baseline + torch.profiler top-20 (~2.5 min incl. compile warmup)
& $PY experiments\t64_quality\bench_step.py --preset cdb3_dense --compile model --device-telemetry --warmup 2 --steps 5 --profile-dir "$OUT\prof_cdb3_dense" > "$OUT\cdb3_dense_baseline.json"

# 3. A2 MoE static-dispatch baseline (eager & compiled) + torch.profiler top-20 (~3.5 min)
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --moe-dispatch static --warmup 2 --steps 5 --profile-dir "$OUT\prof_a2_moe_eager" > "$OUT\a2_moe_eager_baseline.json"
& $PY experiments\t64_quality\bench_step.py --preset a2_moe --moe-dispatch static --compile model --warmup 2 --steps 5 --profile-dir "$OUT\prof_a2_moe_compiled" > "$OUT\a2_moe_compiled_baseline.json"
```

## Expected Output Files & Fields in `bench_results/001_env_baseline/`
- `env_versions.json`: `python`, `torch`, `cuda`, `cudnn`, `triton`, `device_name`, `sm`, `has_grouped_mm`
- `cdb3_dense_baseline.json`: `tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`, `last_loss`, `top20_kernels`
- `a2_moe_eager_baseline.json`: `tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`, `last_loss`, `last_aux`, `top20_kernels`
- `a2_moe_compiled_baseline.json`: `tok_s_mean`, `tok_s_median`, `mean_step_ms`, `peak_mem_gb`, `last_loss`, `last_aux`, `top20_kernels`
- `prof_*/summary.json`: `step`, `wall_ms`, `top20` (`name`, `count`, `self_cuda_us`, `self_cpu_us`)
