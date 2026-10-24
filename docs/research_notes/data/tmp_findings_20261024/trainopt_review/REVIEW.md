# Trainopt Branch Review (`b05d5c45..644ef5c6`)

- **Worktree**: `/Volumes/NVM/AI_Agent_Runtime/worktrees/Tensor64-zagent-trainopt-20261023`
- **Branch**: `agent/zagent-trainopt` (3,073 lines)
- **Review Scope**: Read-only, CPU only, no GPU, no SSH, no network.

---

## 1. Questions & Findings (In Order)

### 1. Zero-Flag Rollback Promise
- **Verdict**: **VERIFIED IDENTICAL**.
- When all flags are omitted or empty, `validate_flags(flags, compile_mode)` returns an empty set, and `apply_optimizations()` returns `{}` without monkey-patching any methods, modules, or attributes.
- In `train_t64cs.py`, `active_opt_flags` remains empty, `prefetched` is None, `opt_ctx` is empty, no `flush_grads` is called, and `fwd_model` follows the standard code path. Model architecture, forward pass, loss computation, optimizer state, and checkpoint keys are completely identical to base commit `b05d5c45`.

### 2. `defer_telemetry` Verification
- **Verdict**: **BIT-IDENTICAL TRAINING MATH**.
- Math & Updates: `nll`, `aux`, total loss, backward pass, and optimizer parameter updates are completely identical to baseline.
- Telemetry Suppression: When `defer_telemetry` is active and `collect_stats` is False (non-logged microbatches), `self_m.cfg.moe_telemetry` is temporarily set to False, suppressing `rctx.tele` accumulation and MoE telemetry entries in `self.last_stats`.
- Logging Guarantee: On microbatches where `micro == eff_accum - 1 and (step + 1) % args.log_every == 0`, `model.collect_stats` is True, so `moe_telemetry` and `self.last_stats` are fully populated before `stats_for_log()` is called for stdout/metrics logging.
- Engram `touched` Safety: In `experiments/t64_quality/triton_kernels_v1.py:622`, `defer_touched=False` is passed, ensuring `touched{i}` table buffers are updated on all training steps regardless of `collect_stats`.

### 3. `fused_ce_chunked` & `pinned_prefetch` Numerical & Lifetime Hazards
- **`fused_ce_chunked`**:
  - Exact FP32 analytical gradient math matches `F.cross_entropy` within FP32 machine precision on forward loss and backward gradients.
  - Tail chunks are correctly handled with `end = min(start + chunk_tokens, n)`.
  - Ignored indices (`-100`) are masked out in backward via `m_chunk.float().unsqueeze(1) * scale`, giving exact zero gradients.
  - *Edge case discrepancy*: If an entire microbatch has only `-100` targets (`valid_count == 0`), `fused_ce_chunked` returns `0.0` loss and zero gradients (due to `clamp_min(1.0)` on denominator), whereas PyTorch's native `F.cross_entropy` returns `NaN`. In standard training this suppresses PyTorch's non-finite guard on all-masked batches (though `byte_order_mode` skips all-masked batches regardless).
- **`pinned_prefetch`**:
  - Uses two-slot double-buffering. On CUDA, slot reuse waits on `events[slot].synchronize()`, guaranteeing the previous H2D copy finished before CPU memory is overwritten.
  - Consumer stream issues `consumer.wait_event(ready)` and calls `tensor.record_stream(consumer)` on every yielded tensor.
  - Drained cleanly per step: generated batches are bounded to `eff_accum`, and `train_t64cs.py` closes the iterator (`prefetched.close()`) after each optimizer step, executing `finally: stream.synchronize()`.
  - CPU/MPS path is a deterministic synchronous pass-through (`tuple(t.to(device) for t in draw_cpu())`).

### 4. `moe_fast_compact` & `engram_vector_hash` Parity
- **`moe_fast_compact`**:
  - Restores bit-exact parity with unflagged `StreamedExpertPool.forward` for `top_k=1` and `dispatch_mode == 'static'`.
  - Tested on CPU across non-overflow and heavy-overflow regimes (`capacity=2`): maximum output delta is `0.0`, and dropped token fraction matches bit-identically.
  - Correctly falls back to `_orig_forward` when `top_k > 1` or when `dispatch_mode == 'legacy'`.
- **`engram_vector_hash`**:
  - Bit-identical output to `engram_v2_indices` across all tested shapes, sequence lengths, and left-context offsets. Does not alter routing, table indexing, or capacity behavior.

### 5. `opt_ab/run_ab.py` and `verify_numerics.py` Receipts & Smoke Parity
- **Step Enforcement**: `compare_losses()` validates that `len(baseline) == len(optimized)` and checks every step sequentially for finite values, relative difference `<= atol + rtol * abs(x)`, and `finite_grad`.
- **Smoke Hazard**: If `run_ab.py` is invoked with `--steps < 100` (e.g. `--steps 5`), and the steps pass relative tolerance, `receipt["parity"]` is written as `"PASS"`, the script exits with code 0, and `receipt["qualification"]` is set to `"SMOKE_ONLY"`. Any downstream tool checking exit code 0 or `receipt["parity"] == "PASS"` will mistake a smoke run for an authorized qualification.
- **Numeric Variants**: When flags contain numeric variants (`numeric_selected=True`), `passed` only verifies finiteness (`atol=math.inf`), and qualification is set to `"FIXED_SET_NLL_REQUIRED"`.

---

## 2. Test Execution Result (Item 6 Verbatim)

Command executed on CPU:
```bash
python3 -m pytest experiments/t64_quality/test_trainopt_slate.py experiments/t64_quality/opt_ab/test_run_ab.py -q
```

### Result without environment override:
```text
FAILED experiments/t64_quality/test_trainopt_slate.py::TestAuditBlockers::test_cpu_inductor_sparse_embedding_gradient_parity
1 failed, 13 passed, 2 warnings, 14 subtests passed in 52.87s
```
*Failure details*: `torch._inductor.exc.InductorError: ImportError: dlopen(...): Library not loaded: @rpath/libc++.1.dylib ... Reason: no LC_RPATH's found`.

### Result with `DYLD_LIBRARY_PATH=/usr/lib`:
```text
14 passed, 1 warning, 14 subtests passed in 42.25s
```

---

## 3. Defects Ranked by Harm to Scientific MoE/Engram-vs-Dense Pairs

| Defect | file:line | Why | How to reproduce on CPU |
|---|---|---|---|
| 1. Smoke test writes `parity: "PASS"` and exits 0 | `experiments/t64_quality/opt_ab/run_ab.py:360-363,391` | When `--steps < 100`, the receipt writes `parity: "PASS"` and the script exits with code 0 (only `qualification` is `"SMOKE_ONLY"`). Automated scripts checking only exit code or `parity == "PASS"` can falsely qualify an incomplete smoke run as valid scientific evidence. | Run `python3 experiments/t64_quality/opt_ab/run_ab.py --device cpu --model tiny --steps 5` and inspect `opt_ab_receipt.json`. Script exits 0 and writes `"parity": "PASS"`. |
| 2. `fused_ce_chunked` masks all-ignore nonfinite guard | `experiments/t64_quality/kernel_optimizations.py:202` | On a microbatch where all targets are `-100`, native `F.cross_entropy` returns `NaN` (which trips `args.finite_guard`), but `fused_ce_chunked` returns `0.0` with 0 gradients, masking empty/corrupt target batches unless `byte_order_mode` skips them. | Run `chunked_fp32_cross_entropy(torch.randn(4, 8), torch.full((4,), -100, dtype=torch.long))` and observe return `0.0` vs `F.cross_entropy` returning `NaN`. |
| 3. Inductor CPU compile test fails on macOS without DYLD path | `experiments/t64_quality/test_trainopt_slate.py:40` | `torch.compile(K.inplace_grad_embedding, backend="inductor", fullgraph=True)` builds a `.so` linking `@rpath/libc++.1.dylib` without an LC_RPATH entry on macOS, failing during dlopen. | Run `pytest experiments/t64_quality/test_trainopt_slate.py -k test_cpu_inductor_sparse_embedding_gradient_parity` without `DYLD_LIBRARY_PATH=/usr/lib`. |
| 4. Un-detached `aux` tensor converted to float in trainer | `experiments/t64_quality/train_t64cs.py:1271` | `"aux": round(float(aux), 4)` converts a tensor requiring grad to float without `.detach()`, triggering PyTorch autograd UserWarning during training loop. | Run `pytest experiments/t64_quality/test_trainopt_slate.py::TestSlateParity::test_real_trainer_flags_flush_before_checkpoint` and observe warning. |

---

## 4. Per-Flag Verdicts

- `defer_telemetry`: **SAFE-FOR-PAIR** (Bit-identical training loss, gradients, and updates; telemetry populated on logging steps; touched buffers preserved).
- `fused_ce_chunked`: **SAFE-FOR-PAIR** (Exact analytical FP32 cross-entropy forward and backward match; tail chunks handled correctly).
- `pinned_prefetch`: **SAFE-FOR-PAIR** (Bounded per step, event-synchronized before buffer reuse, exact synchronous fallback on CPU/MPS).
- `moe_fast_compact`: **SAFE-FOR-PAIR** (Bit-identical outputs and drop rates vs unflagged static top_k=1 dispatch; safe for scientific MoE pair).
- `engram_vector_hash`: **SAFE-FOR-PAIR** (Bit-identical splitmix hash outputs across all sequence lengths and left context).
- `sdpa_flash`: **NEEDS-GPU-GATE** (Alters numerical reduction order in attention; requires 200M pilot fixed-set NLL gate).
- `sdpa_mem_efficient`: **NEEDS-GPU-GATE** (Alters numerical reduction order in attention; requires 200M pilot fixed-set NLL gate).
- `sdpa_cudnn`: **NEEDS-GPU-GATE** (Alters numerical reduction order in attention; requires 200M pilot fixed-set NLL gate).
- `sdpa_math`: **NEEDS-GPU-GATE** (Alters numerical reduction order in attention; requires 200M pilot fixed-set NLL gate).
- `sdpa_enable_gqa`: **NEEDS-GPU-GATE** (Alters numerical reduction order vs repeat_interleave; requires 200M pilot fixed-set NLL gate).
- `moe_grouped_mm`: **NEEDS-GPU-GATE** (BF16 grouped GEMM changes accumulation order; requires 200M pilot fixed-set NLL gate).
- `moe_triton`: **NEEDS-GPU-GATE** (BF16 grouped GEMM / Triton dispatch; requires 200M pilot fixed-set NLL gate).
- `pack_projections`: **NEEDS-GPU-GATE** (Packed GEMMs alter summation order; requires 200M pilot fixed-set NLL gate).
- `engram_pack_projections`: **NEEDS-GPU-GATE** (Packed K/V projections alter summation order; requires 200M pilot fixed-set NLL gate).
- `qat_fast`: **NEEDS-GPU-GATE** (Triton INT4 tile quant requires CUDA verification on SM89).
- `qat_loop_cache`: **NEEDS-GPU-GATE** (Requires CUDA validation; incompatible with torch.compile).
- `adamw_capturable`: **NEEDS-GPU-GATE** (Capturable fused optimizer requires CUDA checkpoint reload validation).
- `engram_fast`: **NEEDS-GPU-GATE** (Compound flag enabling packed projections; requires 200M pilot fixed-set NLL gate).
- `fused_ce_triton`: **NEEDS-GPU-GATE** (Custom Triton kernel cross-entropy requires CUDA sm89 validation).
- `engram_sparse_adam`: **REJECT** (In-place parameter.grad side effects incompatible with AOTAutograd / fullgraph torch.compile; excluded from presets).
- `engram_defer_scatter`: **REJECT** (Alters gradient reduction order and raises RuntimeError under torch.compile).
- `fused_ce_bf16`: **REJECT** (Changes loss precision from FP32 to BF16; strictly forbidden in scientific pairs).
- `liger_flce`: **REJECT** (External library not verified on released stack).
- `cut_ce`: **REJECT** (External library not verified on released stack).
