# Argon High task: speed up Tensor64 training (kernels and training-stack tuning)
From t64-codesign, 2026-10-23 12:4x PDT. Owner words (verbatim): "Training kernels and optimization: I want more effort to be spent on tuning our training runs and optimizing them. If we can write a concise package for Argon High on agy to run today before budget expires at 4PM, that would be great. It doesn't have a ton of budget so we should ask it to save incremental results, and also ensure it has access to the machine to run test builds. Prefer using existing kernel libraries or other auto-optimization training stacks, but proceed to writing custom kernels wherever we believe it would be helpful, especially if they can be sufficiently generalized to support higher training performance across some range of our experimentation space."

## Goal
Raise tokens/s of `experiments/t64_quality/train_t64cs.py` on one RTX 4090 (WRX80, Windows, 24 GB) for the CDB3-shaped models, with the same math (loss within bf16 noise, same checkpoints and resume contract). Deliver default-off flags and kernels plus a benchmark harness and ranked evidence, not a rewrite.

## Measured baselines (4090, from run logs; do not re-measure on a busy GPU)
- CDB3 10B-token run (dense + Engram v2, QAT): **134k tok/s**, peak 21.2 GB. Log: `/Volumes/NVM/Tensor64-Private/working/training_panel/evidence_20261023/cdb3_long10b_mc600_20261023/training/raw/progress.jsonl` (run_meta.json beside it).
- A2 MoE (static dispatch) seed 1997: **~63.8k tok/s**, peak 20.4 GB, running now on GPU1.
- Shape: d_model 512, 5 groups x 2 loops x 2 physical layers, 8 heads / 2 KV, MoE 10 experts top-1 (hidden 640), Engram v2 (orders 2,3, 4 heads, d_head 64, ~3.1M table rows), 8K vocab, seq 256, micro-batch 32 x accum 16 = 131,072 tokens/step, 4-bit QAT late in training. Compute per token is tiny, so the run is likely launch-, elementwise- and gather-bound, not matmul-bound (hypothesis, not yet profiled).
- Existing hooks: `--compile {model,...}`, `--compile-mode`, `--moe-dispatch static`, `--torch-profile-dir` + `--torch-profile-step`, `--device-telemetry`, `eltwise_jit.py`. Read `train_t64cs.py` (1236 lines) and `t64cs_hybrid.py` (827) first.

## Rules
1. Work only in your leased worktree (path in the prompt). Never touch `/Volumes/NVM/AI_Coding_Projects/Tensor64` main checkout, WRX files, or any running job. No SSH into WRX.
2. **No CUDA GPU is free** (GPU0 = protected U-MoE training, GPU1 = A2 seed-1997 until ~midnight, GPU2 = GLM). Do not request or assume a GPU run. This Mac (M2 Ultra) gives CPU/MPS for numerical reference tests and tooling. For CUDA/Triton builds and timings, write a self-contained request under `bench_requests/NNN_<name>.md` (exact commands, expected output fields, max 10 min per request); t64-codesign brokers it with the WRX lead and drops logs into `bench_results/NNN_<name>/`. Poll `bench_results/` between steps; never block on it.
3. Library first. For each candidate record: installs on Windows + sm_89 + the WRX torch (version unknown: your first request records `torch.__version__`, CUDA, triton/triton-windows, MSVC), expected gain for THIS shape, risk. Candidates: whole-step CUDA graphs and `torch.compile` modes (reduce-overhead, max-autotune-no-cudagraphs), fused/capturable AdamW, Liger-Kernel (RMSNorm, SwiGLU, fused linear CE), torchao (int4/QAT, float8), `torch._grouped_mm`/megablocks/ScatterMoE for 10-expert top-1, SDPA backends at seq 256, cut-cross-entropy (8K vocab: probably no gain, say so).
4. Custom kernels (Triton preferred, plain-PyTorch reference kept as fallback and test oracle) only for hotspots the profile or launch-count analysis supports and no library covers; likely Engram gather + gated add, QAT fake-quant fused with the matmul input/weight path, MoE top-1 dispatch/combine. Parameterize over d_model, heads, Engram orders/heads/d_head, expert count/hidden and QAT bits so they serve the wider experiment space.
5. Every change is behind a new default-off flag; default behaviour and checkpoint format stay byte-identical. Add a numerics test per kernel (fwd + bwd vs reference, bf16 tolerances stated) runnable on CPU/MPS.
6. Python is acceptable here (PyTorch/Triton is the work). No new services, no downloads beyond `pip download`-style metadata checks; do not install into shared environments.

## Increments (finish and save each before the next)
1. **Read + plan (no GPU).** Per-step launch-count and byte-traffic estimate from the code; ranked hotspot hypotheses; `bench_step.py` (synthetic batch of the A2 shape, N warm + M timed steps, optional `torch.profiler` top-20 by CUDA time, prints tok/s and peak memory, `--flags` for every option below). Write `RESULTS.md` section 1.
2. **Library flags.** Implement/validate the library options above as default-off flags; CPU/MPS tests; first bench request (`001_env_baseline`: versions + baseline tok/s + profiler top-20 for dense and MoE, <=10 min).
3. **Custom kernels** for the top 1-2 hotspots with tests and a bench request each.
4. **Wrap-up:** `RESULTS.md` (what exists, what is tested, what needs a GPU, expected-gain ranges labelled ANALYTIC vs MEASURED, exact next requests).

## Saving and budget (the budget is small)
After each increment: append to `LOG.md` (time, what changed, what was tested), `git add` + `git commit` in your worktree (no push), and update `RESULTS.md`. If you sense the budget ending, stop starting new work and finish `RESULTS.md` first. Your last message: under 250 words, paths only. Mark every number MEASURED (source file) or ANALYTIC.
