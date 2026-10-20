# MoR/L255-recipe training-step kernel profile: receipt (2026-10-20)

Task: `2026-10-20_task_mor_training_kernel_profile_v1.md`. Host: WRX80, GPU 0 (RTX 4090, `CUDA_VISIBLE_DEVICES=0`, GPU 0 idle before each run; GPU 1/2 untouched, no queue lane-0 job started).
Scratch: `T:\z-scratch\t64q1\profile_20261020\` (code copy of `repo\experiments`, run dirs `runs\`, logs `*.log`). Python `E:\...\english_facts_venv` (torch 2.3.1+cu121, Python 3.12).

## Verdict
**No: the L255-recipe step cannot reach >= 1.3x with levers available on this stack.** Best measured: **~1.07x** (187.2k vs 174.8k tok/s steady), from `--jit-eltwise rms` + `--defer-stats`, and that one is **not bitwise** (final loss 5.7286 vs 5.7343). The only strictly parity-clean lever is `--defer-stats` (bitwise, +2.3%). Reason: the step is already ~95% GPU-busy with GEMMs at ~128 TFLOP/s; the remaining ~50% is memory-bound fp32 elementwise (RMSNorm, residual add, dtype copies), which needs a fusing compiler. `torch.compile` is impossible here (torch 2.3.1 + Python 3.12: "Dynamo is not supported on Python 3.12+"; no Triton). 1.3x likely needs a newer torch/Python env (or hand-written CUDA kernels via the installed nvcc 12.x + VS2022) which I did not attempt.

## Setup (reproducibility)
Argv = L255 recipe flags taken from `runs\longq_W5P_X0_ctrl_L255recipe_50m_20261013\run_meta.json` (same recipe, 50M-token control) rather than rendering via the queue script (its `command()` needs a queue row with `run`/`kind` and Windows paths); batch 64, grad-accum 8, seq 256, wsd, QAT int4 at 85% (step 85 of 100), seed 1996, fresh init, mix `general=.78,simplewiki=.06,facts=.16`. Only change: `--steps 100 --warmup 20 --log-every 10 --val-every 50 --ckpt-every 100`. Command file: `profile_20261020\run_base.cmd <name>` with extra flags in env `T64X`. 100-step runs from fresh init (not from an L255 checkpoint).

## 1. Baseline and eager repeat (parity reference)
| run | steady tok/s (steps 20-80) | ms/step | peak GB | step-100 loss | val_nll general/simplewiki/facts |
|---|---|---|---|---|---|
| base1 (eager) | 174,763 | 750 | 8.81 | 5.7343 | 5.9951 / 5.7544 / 4.0594 |
| base2 (eager repeat) | 174,763 | 750 | 8.81 | 5.7343 | identical |
Eager-vs-eager difference at every logged step (loss, val, grad_norm): **exactly 0** (bitwise deterministic). So the strict allowed difference is 0.

## 2. torch.profiler (one optimizer step = 8 micro-batches, step 20, no QAT)
Trace: `trace_eager\trace_step20.json` (chrome trace), `trace_eager\summary_step20.json`; with input shapes: `trace_eager_shapes\`. Profiler wall 1062 ms, summed kernel CUDA time 1012 ms => **GPU busy 95.3%**, CPU launch gap ~4.7% (profiler overhead included). Counts are over the 8 micro-batches.
Top kernels by self CUDA time (% of 1012 ms):
| # | op | ms | % | calls |
|---|---|---|---|---|
| 1 | aten::mm (all GEMMs) | 188.6 | 18.6 | 1656 |
| 2 | aten::mul | 171.5 | 16.9 | 3369 |
| 3 | aten::copy_ (dtype casts/contiguous) | 131.9 | 13.0 | 3112 |
| 4 | aten::add_ (grad accumulation) | 66.3 | 6.6 | 1630 |
| 5 | aten::sum | 35.5 | 3.5 | 736 |
| 6 | aten::add | 27.6 | 2.7 | 929 |
| 7 | _efficient_attention_backward | 26.7 | 2.6 | 96 |
| 8 | _local_scalar_dense (host syncs, `.item()`) | 16.7 | 1.7 | 8 |
| 9 | aten::transpose | 15.4 | 1.5 | 4392 |
| 10 | aten::fill_ | 15.4 | 1.5 | 601 |
| 11 | _log_softmax_backward_data | 14.1 | 1.4 | 8 |
| 12 | embedding_dense_backward | 13.8 | 1.4 | 72 |
| 13 | aten::as_strided | 13.7 | 1.4 | 7459 |
| 14 | aten::pow | 11.8 | 1.2 | 648 |
| 15 | aten::silu | 11.4 | 1.1 | 96 |
Note: the "aten::mm" row is only 18.6% in this attribution because key_averages self-time nets out child ops; by shape, the six big GEMM shapes sum to ~35% and run at ~128 TFLOP/s (e.g. [16384x512]x[512x1024]: 0.134 ms). Elementwise on [64,256,512] fp32 (residual stream stays fp32 under autocast) dominates: mul 5.7%, copy_ 4.5%, add_ 4.4%, sum 3%, plus rope mul [64,8,256,64] 2.6% + copy_ 2%.
Per-module: **GPU time per module was not measured** (kernels are not attributed to modules in this trace). CPU-side time inside forward ranges (ms, summed over 8 micro-batches): attention 114, engram 69 (8 calls, includes `.cpu().tolist()` telemetry syncs), ffn 48, attn_norm 19, ffn_norm 17, final_norm 1.4, optimizer_step 1.5 (fused AdamW; negligible). Embedding/head: log_softmax fwd+bwd+logits fp32 cast ~4% of kernel time (from the op table).

## 3. Levers (steady tok/s steps 20-80, 100-step runs, peak GB)
| lever | tok/s | vs base | peak GB | loss@100 | parity | verdict |
|---|---|---|---|---|---|---|
| baseline eager | 174,763 | 1.000 | 8.81 | 5.7343 | ref | |
| `--defer-stats` (skip engram/gate host telemetry except last micro-batch of log steps) | 178,735 | 1.023 | 8.81 | 5.7343 | **bitwise identical** (all losses/val/grad_norm diffs = 0) | recommend; logged stats unchanged |
| `--defer-stats --jit-eltwise rms` (TorchScript/NNC fused RMSNorm) | 187,246 | 1.071 | 8.83 | 5.7286 (val_gen 5.9907) | **not bitwise**, 0.006 loss diff > allowed 0 | not recommended as default; usable only if owner accepts float-level non-determinism |
| `--defer-stats --jit-eltwise rms,rope,swiglu` | 163,840 | 0.937 | 9.97 | 5.7474 | not bitwise | rejected (slower, +1.2 GB) |
| micro-batch 128 x accum 4 (40 steps) | ~160.8k cumulative | ~0.92 | 15.75 | n/a | data order differs | rejected |
| micro-batch 32 x accum 16 (40 steps) | ~160.6k cumulative | ~0.92 | 5.34 | n/a | differs | rejected (64x8 is the sweet spot; cumulative tok/s incl. startup: 64x8 was 175.3k) |
| micro-batch 256 x accum 2 | 13.1k | 0.07 | 29.6 (> 24 GB, spills) | n/a | | rejected |
| `torch.compile` (core block / model) | not run | | | | | **impossible on this stack**: "Dynamo is not supported on Python 3.12+" (inductor and aot_eager both fail), Triton not installed. Not measured. |
| CUDA graphs | not implemented/measured | | | | | profile bounds the gain: CPU launch gap + host syncs ~4.7% of the step, so <= ~1.05x even if free. Not measured. |
| fused cross-entropy / head | not implemented/measured | | | | | head+log-softmax+fp32 logits copy is ~4% of kernel time; ceiling ~1.03x. Not measured. |
| bf16/TF32 settings | no change tried | | | | | GEMMs are bf16 autocast at ~128 TFLOP/s already; TF32 does not apply to bf16 GEMMs. Not measured separately. |
The microbatch-vs-baseline comparison for 128x4/32x16 uses cumulative tok/s over 40 steps (both ~160k) vs 175.3k for the same 40-step run of the default split, not the steady-state number.

## 4. Parity statement
QAT (step 85) and WSD ran in every 100-step run, unchanged. Only `--defer-stats` meets the zero-difference gate. `--jit-eltwise rms` forward is bit-identical to eager (unit-tested allclose, fwd maxdiff 0 in the micro-bench) but the NNC backward differs, giving a different trajectory; I did not run a 100-step noise-floor study for it beyond the single comparison above. No GPU run from an actual L255 checkpoint (fresh init only).

## 5. Code (all opt-in, defaults unchanged)
Committed: `experiments/t64_quality/step_profiler.py` (`--torch-profile-dir/--torch-profile-step`), `eltwise_jit.py` (`--jit-eltwise`), `t64cs_hybrid.py` (`collect_stats` attr, default True), `engram_v2.py` (`collect_stats` guard, default True), `test_mor_step_opts_v1.py` (2 CPU tests pass).
**Not committed:** the three flag hunks in `train_t64cs.py` (`--defer-stats`, `--jit-eltwise`, `--torch-profile-*`) are applied in the Mac working tree only, because that file also carries other agents' uncommitted edits and the shared index has others' staged files; the identical standalone patch is `docs/research_notes/2026-10-20_mor_kernel_profile_trainer_flags_v1.patch` (against HEAD 0a64129). The tested WRX80 scratch copy is `T:\z-scratch\t64q1\profile_20261020\repo` (older repo snapshot; same hunks). Queue repo `T:\z-scratch\t64q1\repo` untouched.

## Risks / not measured
Fresh-init 100 steps, not an L255 checkpoint; per-module GPU time; compile/CUDA graph/fused CE (see above); `--jit-eltwise` adds JIT warm-up and is Windows/torch-2.3.1-specific. A custom fused RMSNorm+residual CUDA extension (nvcc 12.x, VS2022 present) could plausibly reach ~1.15-1.2x but is unproven; a newer torch/Python env with working `torch.compile` is the more promising route to >= 1.3x.
