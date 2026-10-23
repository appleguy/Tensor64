# First released GPU window: t64-training / t64-codesign

Run **only after the owners release each GPU AND checkpoint/infra work finishes**. The supplied estimates are GPU0 after about 9:05 PM PDT and GPU1 after about 9:10 PM PDT on October 23; those are not admission. GPU2 remains reserved. This branch's author used no GPU or SSH. Integrate/review this branch first; run from the owners' staged Windows checkout root, in its normal visible training session. Python is required for PyTorch training/autograd; no extra packages or host changes are needed.

PowerShell setup (the interpreter path follows the existing training launcher; use the released environment if it moved):

```powershell
$py = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$out = 'F:\Tensor64\runs\opt_ab_20261023'
New-Item -ItemType Directory -Force $out | Out-Null
& $py -c "import torch; print(torch.__version__); print(hasattr(torch.nn.functional,'grouped_mm'), 'enable_gqa' in torch.nn.functional.scaled_dot_product_attention.__doc__)"
```

GPU0 after release: verify kernels, then A2 baseline vs conservative and aggressive, QAT ON. Every receipt name must be new (the kit refuses overwrites).

```powershell
& $py experiments/t64_quality/opt_ab/verify_numerics.py --device cuda:0
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:0 --model a2_moe --preset conservative --warmup 2 --steps 10 --seed 1997 --output "$out\g0_a2_conservative.json"
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:0 --model a2_moe --preset aggressive --warmup 2 --steps 10 --seed 1997 --output "$out\g0_a2_aggressive.json"
```

GPU1 after release: verify kernels, then dense baseline vs both presets, QAT ON.

```powershell
& $py experiments/t64_quality/opt_ab/verify_numerics.py --device cuda:1
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:1 --model cdb3_dense --preset conservative --warmup 2 --steps 10 --seed 1997 --output "$out\g1_dense_conservative.json"
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:1 --model cdb3_dense --preset aggressive --warmup 2 --steps 10 --seed 1997 --output "$out\g1_dense_aggressive.json"
```

Run these sequentially per GPU; check `$LASTEXITCODE` after each and stop that sequence on failure. `verify_numerics` covers quantization ties/tiny/zero/padded tiles, MoE overflow/empty experts/top-k fallback with all gradients, full-size hash moduli without full table allocation, GQA math/flash, CE loss/grads, deferred scatter, 1000 pinned draws and capturable checkpoint reload to CUDA noncapturable/CPU. Failure is evidence to isolate the affected flag, not a reason to loosen tolerance. Repeat A/B with `--no-qat` and fresh receipt names before enabling the slate for the pre-QAT phase. The full Engram tables are used by A/B: monitor peak allocation; 24 GB OOM is possible. Use `--batch-size` / `--grad-accum` only as a separately labeled geometry trial. Keep the existing WRX80 20 GiB E: reserve; these synthetic probes write receipts on F:, no checkpoints/datasets.

Accept only **PASS at every step**, finite gradients, and usable memory headroom. CUDA loss gate: `abs(delta) <= 0.005 + 0.001 * abs(baseline)` on mean NLL **and** total loss for all 12 steps (warmup included); CPU uses 1e-4/1e-4. Logits/gradients can differ because BF16 GEMM/SDPA change summation order and packed projections change tiling. This short numerical gate does not prove long-run quality. Receipts record Torch, device, architecture, seed, effective flags, per-step loss/tok/s/peak allocated memory, parity, speedup and source commit/dirty state. Timing includes sampler draws/transfers/forward/backward/flush/clip/update, excludes per-step receipt printing; MPS/CPU peak is null. Synthetic Engram V is deliberately nonzero to exercise gradients immediately.

Enable first in a real, separate run: `--defer-telemetry --fused-ce chunked --moe-fast compact`; then add `--engram-vector-hash --engram-pack-projections --pinned-prefetch`. After kernel and aggressive A/B proof, trial `--engram-defer-scatter`, native `--moe-fast grouped_mm`, `--pack-projections`, `--qat-loop-cache`, then `--qat-fast --engram-fast --sdpa-enable-gqa --sdpa-backend flash`; capturable AdamW last, after checkpoint proof. Presets use one implementation per family; JSON lists mutually exclusive alternatives. Eager is the default comparison; current compiled production runs need an additional matched check: conservative supports `--compile model`, aggressive caches/gradient side effects explicitly refuse compile. Benchmark eager aggressive against the accepted compiled recipe before adopting it.

Rollback: remove **all new flags**, set `--opt-flags '' --compile` to the original recipe, preserve existing model/optimizer/sampler checkpoint and seed. Flags OFF restores baseline installation and checkpoint keys; do not toggle mid-accumulation. No running job or its output directory should be edited for these trials. See [audit disposition](../../../docs/research_notes/kernel_opt_20261023/AUDIT_FOLLOWUP.md) and [slate limits](../../../docs/research_notes/kernel_opt_20261023/SLATE.md).
