# Optimization A/B kit

Python is used because the experiment is PyTorch model/autograd/optimizer/CUDA-stream work. Native grouped GEMM, SDPA and AdamW are preferred before extra libraries. No dependency installation or GPU auto-selection occurs.

- `conservative.json`, `aggressive.json`: CPU-verified flag families. Aggressive selects one implementation per mutually exclusive family; incompatible aliases, optional unverified libraries and precision-changing CE are recorded explicitly rather than silently enabled together.
- `run_ab.py`: isolated, sequential baseline/optimized processes; synthetic inputs, identical seed/geometry/initialization/LR. Loss gates cover every step, regardless of log frequency. An unsuccessful arm writes FAIL/error receipt; parity failure exits 1. Existing receipt paths are refused. CPU/MPS are reference evidence only.
- `verify_numerics.py`: explicit-device numerical checks the GPU operator must run before timing. `--device cpu` executes reference branches only; it does not qualify CUDA implementations.
- `test_run_ab.py`: negative tests for the receipt gate (unlogged steps, nonfinite values, missing steps, aux drift, nonfinite gradients).
- [RUNBOOK.md](RUNBOOK.md): owner-operated GPU commands and rollout/rollback.

Local example (CPU only):

```sh
OMP_NUM_THREADS=2 /Volumes/NVM/AI_Agent_Runtime/python/py313-ml/bin/python experiments/t64_quality/opt_ab/run_ab.py --device cpu --model tiny --preset aggressive --warmup 1 --steps 3 --output /Volumes/NVM/AI_Agent_Runtime/tmp/zagent/trainopt/example.json
```

Use a durable output path for retained evidence. Each receipt has a sibling `<name>_arms` directory containing exact worker jobs and raw per-step results; do not treat the receipt as evidence of the later committed tree if `dirty` is true. Timings with tiny models are smoke tests, not predictions of full-shape speedups. Tensor64-Private files are never read by this kit.
