STATUS: complete: Defaults are 100% clean when all flags are OFF, but 2 BLOCKERs (silent moe-compact override when moe-fast is OFF, and torch.compile breakage with engram-sparse-adam) plus CUDA numerical drift in fused-ce bf16 require fixes/tests before production.

# Tensor64 Kernel Optimization Flag Audit (Second Read)

## 1. Flag-by-Flag Audit Table
| Flag | 1. Semantics Parity (Math / Dtype / RNG / Drops / Tile 8x64 / Grads) | 2. Touches Anything When OFF? | 3. Required Verification Beyond Existing CPU Tests | Rank |
|---|---|---|---|---|
| `--opt-flags` | Exact: splits comma-separated string to `active_opt_flags` (`train_t64cs.py:856`). Unknown flags silently ignored in `apply_optimizations` (`kernel_optimizations.py:497`). | No: default `""` (`train_t64cs.py:646`). | Smoke test parsing unknown/empty flag tokens. | NIT |
| `--defer-telemetry` | Exact math: gates non-autograd `moe_telemetry` and `touched` buffer updates to logging micro-batches (`kernel_optimizations.py:511-513, 726, 750`). Math/grad identical; `engram.touched*` buffers have fewer `True` marks. | No: default `False` (`train_t64cs.py:649`), guard at `train_t64cs.py:1195`. | Multi-microbatch MoE run (`log_every > 1`) verifying metrics log without crash. | RISK |
| `--sdpa-backend` | Numerical drift: forces CUDA backend (`flash`, `mem_efficient`, `cudnn`, `math`) via `sdpa_kernel` (`kernel_optimizations.py:50-80`). Reassociates float sum; no RNG change (dropout=0). | No: default `"auto"` (`train_t64cs.py:650`), returns `nullcontext` (`kernel_optimizations.py:58`). | Parity on CUDA with bf16 across backends; check `RuntimeError` on unsupported shapes. | RISK |
| `--sdpa-enable-gqa` | Exact math / slight drift: uses `enable_gqa=True` in CUDA SDPA (`kernel_optimizations.py:643`) avoiding `repeat_interleave` KV expansion, and single-tensor RoPE at `r > 0` (`kernel_optimizations.py:639`). | No: default `False` (`train_t64cs.py:652`); when OFF, `attention` either unpatched or uses `repeat_interleave`. | Parity test on CUDA with bf16 + GQA (`n_heads=8, n_kv_heads=2`); CPU tests bypass `enable_gqa=True`. | RISK |
| `--fused-ce` | Mode-dependent: `chunked`/`triton` exact fp32 match in 2048-token chunks (`kernel_optimizations.py:182`). `bf16` mode computes CE in bf16 (`kernel_optimizations.py:236`), changing numerics vs baseline fp32 cast (`train_t64cs.py:1209`). `liger`/`cce` fall back to `chunked`. | No: default `"off"` (`train_t64cs.py:654`), `loss_fn_opt` is `None`, executes baseline `F.cross_entropy(logits.float()...)`. | CUDA test verifying `fused_ce=chunked` vs baseline `logits.float()`; measure `bf16` divergence tolerance. | RISK |
| `--moe-fast` | Parity for `compact`: identical math for top-1 static dispatch (`kernel_optimizations.py:376-396`). Parity for `grouped_mm`/`triton`: token-sorted GEMM via `torch._grouped_mm` on CUDA (`kernel_optimizations.py:449`) has different accumulation order. Same dropped-token rule (`pos < capacity`). **BLOCKER**: when `--moe-fast off`, enabling `--qat-fast` or `--qat-loop-cache` triggers `kernel_optimizations.py:656` and silently forces `moe_forward_compact` (`line 681`)! | Untouched when ALL flags OFF. But if `--qat-fast` or `--qat-loop-cache` is ON with `--moe-fast off`, MoE pool forward is redirected to `moe_forward_compact` (`kernel_optimizations.py:681`). | CUDA parity test with `torch._grouped_mm` and bfloat16; test heavy dropped tokens (`capacity_factor < 1.0`); test `top_k > 1` fallback. | BLOCKER |
| `--qat-fast` | Exact tile math: Triton kernel `_tile_fake_quant_2d_kernel` / `_tile_fake_quant_3d_stacked_kernel` (`triton_kernels_v1.py:43, 70`) reproduces 8x64 tile symmetric INT4 quant with STE backward. Automatically enables `use_loop_cache` (`kernel_optimizations.py:543`). | Yes when ALL flags OFF. When ON, monkeypatches `model.fake_quantize_tile_int4`, `t64cs_hybrid._fq_stacked`, `engram_v2._fq4` (`kernel_optimizations.py:538-541`). | CUDA-only Triton kernel execution on RTX 4090 (CPU tests use PyTorch fallback); check float division rounding ties. | RISK |
| `--qat-loop-cache` | Exact autograd math: caches quantized weights across recurrent loops $r=0..\text{loops}-1$ within one microbatch (`kernel_optimizations.py:561, 602, 741`). Since STE has identity Jacobian $\partial w_q / \partial w = I$, grad accumulation across loops is mathematically identical. | Yes when ALL flags OFF. Cleared to `None` in `finally:` block (`kernel_optimizations.py:758`). | Test with `torch.compile(model)` to ensure attribute mutation on blocks does not cause Dynamo graph breaks. | RISK |
| `--engram-fast` | Exact math: vectorized splitmix uint32 hash is bit-identical (`triton_kernels_v1.py:550`), batch row quant reproduces per-row INT4 quant (`triton_kernels_v1.py:468`), packed KV linear projection matches separate linear calls (`triton_kernels_v1.py:598`). `_engram_rms_gated_add_fwd_kernel` is defined but unused. Defers `touched` updates. | Yes: untouched when OFF (`kernel_optimizations.py:686`). | CUDA test with full-scale Engram table sizes (`rows=[1179659, 1966087]`) on RTX 4090. | NIT |
| `--engram-sparse-adam` | In-place gradient accumulation: `_InPlaceGradEmbedding` (`kernel_optimizations.py:272-306`) mutates `weight.grad` directly via `index_add_` and returns `None, None` to autograd. Disables itself in DDP (`line 302`). **INCOMPATIBLE WITH `torch.compile`**: AOTAutograd cannot capture in-place side effects on `param.grad` from functions returning `None`. | Yes: untouched when OFF (`kernel_optimizations.py:686`). | Test with `torch.compile` (expected failure / silent zero grad); multi-microbatch grad accumulation parity test on CUDA. | BLOCKER |
| `--pack-projections` | Exact math: packing QKV (`kernel_optimizations.py:619`) and SwiGLU gate+up (`kernel_optimizations.py:567`) linear projections matches separate linear calls up to standard GEMM tile summation associativity. Exact gradient flow. | Yes: untouched when OFF (`kernel_optimizations.py:544`). | CUDA parity test with bf16 attention and SwiGLU forward/backward. | NIT |
| `--adamw-capturable` | Exact optimizer update: sets `capturable=True` and `fused=True` on `torch.optim.AdamW` (`train_t64cs.py:926`). Converts scalar step counter to a 1-element CUDA tensor to support CUDA graphs. Math is identical. | Yes: untouched when OFF (`train_t64cs.py:927` calls `build_optimizer`). | CUDA test verifying checkpoint save/load compatibility between `capturable=True` and `capturable=False`. | NIT |

## 2. Ranked Findings

### BLOCKER
1. **`--moe-fast` silent override when OFF (`kernel_optimizations.py:656, 681`):**
   When `--moe-fast off`, enabling either `--qat-fast` or `--qat-loop-cache` matches `if any(...)` at line 656 and installs `_pool_fwd`. Line 681 unconditionally executes `moe_forward_compact` because neither `moe_triton` nor `moe_grouped_mm` is in `flag_set`. This silently modifies the MoE dispatch path away from baseline `StreamedExpertPool.forward` even though `--moe-fast` was explicitly left `off`.
   *Fix:* Line 681 must call `self_pool._orig_forward(x, idx, weights, capacity, qat=qat)` if no `moe_fast_*` flag is present.
2. **`--engram-sparse-adam` incompatible with `torch.compile` (`kernel_optimizations.py:272-306`):**
   `_InPlaceGradEmbedding.backward` side-effects `weight.grad.index_add_` directly and returns `None, None`. Under `torch.compile`, AOTAutograd requires functional return values for requires_grad parameters; returning `None` causes AOTAutograd to drop the table gradient completely or fail graph compilation.
   *Fix:* Disable `inplace_grad_embedding` when `torch.compiler.is_compiling()` or raise an error if `--compile` is passed with `--engram-sparse-adam`.

### RISK
1. **`--fused-ce bf16` changes precision (`kernel_optimizations.py:236-238`):**
   Baseline `train_t64cs.py:1209` explicitly casts logits to float32 before cross-entropy. `--fused-ce bf16` skips this cast, reducing logit subtraction and gradient precision to bf16 (7-8 mantissa bits). Only `chunked` and `triton` preserve exact fp32 semantics.
2. **`--moe-fast {grouped_mm,triton}` relies on `torch._grouped_mm` on CUDA (`kernel_optimizations.py:449`):**
   Existing tests only exercised the CPU fallback loop. On CUDA sm_89 with bf16, `torch._grouped_mm` autograd backward behavior and potential uninitialized values beyond `offs[-1]` must be validated with CUDA unit tests.
3. **`--sdpa-enable-gqa` untested on CUDA (`kernel_optimizations.py:642-643`):**
   CPU tests bypass `enable_gqa=True` because `x.device.type != "cuda"`. Requires CUDA parity validation against `repeat_interleave(rep)`.
4. **`--qat-fast` Triton kernel untested on CUDA (`triton_kernels_v1.py:43, 70`):**
   Existing tests fell back to CPU PyTorch because Triton is unavailable on macOS. Needs sm_89 CUDA parity run to verify division rounding ties.
5. **`--qat-loop-cache` dynamic attribute mutation under `torch.compile` (`kernel_optimizations.py:744, 758`):**
   Mutating `blk.attn._step_cache = {}` inside `_wrapped_forward_impl` may trigger Dynamo graph breaks on compiled models.

### NIT
1. **`--engram-fast` unused Triton kernel (`triton_kernels_v1.py:427`):**
   `_engram_rms_gated_add_fwd_kernel` is implemented but `engram_v2_forward_fast` leaves RMSNorm and gate multiplication in PyTorch ops.
2. **`--adamw-capturable` checkpoint state tensor device (`train_t64cs.py:926`):**
   State dict stores step as a CUDA tensor; verify resuming on CPU or with non-capturable optimizer.
3. **`--opt-flags` silent discard of typos (`kernel_optimizations.py:497`):**
   Typing `--opt-flags qat_fst` silently ignores the flag without warning.
