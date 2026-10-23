# Training optimization second-read disposition

2026-10-23, lane M. CPU proof is not CUDA proof. No GPU/SSH/private-data runs were performed by this task.

| Finding | Disposition / required GPU-window proof |
|---|---|
| BLOCKER: QAT silently selects compact MoE | Regression test intercepts compact helper; QAT-only wrapper calls original dispatch. |
| BLOCKER: sparse-adam + compile | Trainer refuses block/model compile before patching; direct compiled embedding uses functional `F.embedding`. CPU `aot_eager`, fullgraph backward is tested. |
| RISK: bf16 CE | Keep out of presets: this changes CE precision, not just summation order. Compare bf16 logits against `cross_entropy(logits.float())`, ignored targets, loss and logits gradients; require loss atol=0.005 rtol=0.001 and gradient atol=0.002 rtol=0.02 before a separate experiment. Chunked fp32 is the preset choice. |
| RISK: grouped GEMM | Run CUDA bf16 output/input/router/expert-gradient comparisons vs static dispatch, capacity=1 (heavy overflow), empty experts, all tokens dropped for some experts, and top-k=2 fallback. Require finite outputs/gradients and atol=0.002 rtol=0.02; native API availability alone proves neither backward nor speed. |
| RISK: native GQA / backend | CUDA bf16 8Q/2KV, head=64, seq=256: compare explicit repeat KV loss and Q/K/V/projection grads using the same forced backend; atol=0.002 rtol=0.02. Unsupported backend/shape must raise, never silently become benchmark evidence. |
| RISK: Triton QAT | Compare 8x64 INT4 2D and stacked 3D tiles, zeros, tiny scales, rounding ties, noncontiguous and padded widths on sm89. Require identical quantized values and STE gradients before adoption; no tolerance can excuse changed quantization bins. |
| RISK: QAT cache + compile | Explicitly refused pending a functional cache implementation and fullgraph CUDA forward/backward proof. Eager recurrence-cache tests compare loss/grads and fresh-cache behavior across optimizer steps. |
| RISK: deferred telemetry | Three optimizer steps, accum>=2, log_every=2: toggle `collect_stats` for model and Engram; verify only logging microbatch refreshes scalar logs, finite logs, unchanged loss/gradients. `touched` must retain all train rows even when scalar telemetry is deferred. |
| NIT: capturable checkpoint | CUDA fused AdamW step, save/load into capturable=False, another matched step; also CPU reload. Compare weights and exp_avg/exp_avg_sq at atol=1e-6 rtol=1e-5. Capturable is not equivalent to whole-step graph capture. |
| NIT: unknown flags | Reject unknown or nonimplemented flags, including typos; no silent no-op benchmarking. |
| NIT: unused fused Engram gate | Remains unused; presets do not claim a fused RMS/gate kernel. |

CPU regression command: `OMP_NUM_THREADS=2 /Volumes/NVM/AI_Agent_Runtime/python/py313-ml/bin/python -m unittest experiments.t64_quality.test_trainopt_slate -v`.
Failing-first result before fixes: compact-override assertion failed; sparse+compile keyword was unsupported; direct compiled embedding raised AOT unsafe-side-effect error. Fixed tests must all pass.

Primary-source check (2026-10-23): native [grouped GEMM](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.grouped_mm.html) documents CUDA BF16 / SM80+, offset/layout constraints; [SDPA](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html) documents GQA/backend limits. Use native APIs before another extension. The library survey's Torch 2.1 assumption is superseded by RESULTS.md's environment receipt (2.14.1+cu126); local CPU tests use 2.14.1. No WRX80 environment was queried during this task.
