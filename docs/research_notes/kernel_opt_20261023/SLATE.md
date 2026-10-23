# Post-audit training slate

2026-10-23, lane M. Python is used because this work implements PyTorch autograd, training and CUDA stream integration.

| Rank | Implementation / default-OFF flag | Analytic estimate from supplied ranking (not additive, not measured here) |
|---|---|---|
| 1 | `engram_defer_scatter`: store gathered index/gradient pairs across microbatches; concatenate and scatter once per table. Flush before active-batch rescaling, clipping and dense AdamW. `engram_sparse_adam` remains an alternative direct-scatter implementation, not a sparse optimizer. | +12–16% tok/s; original -0.8–1.6 GB estimate unverified. Queued gradients add memory proportional to accum × tokens × table width. |
| 3 | `moe_grouped_mm` / `moe_triton`: native `F.grouped_mm` preferred, private API fallback; same capacity mask. Padded sentinel/tail rows masked before activation and after output. CPU uses segmented GEMMs as a reference, not GPU performance evidence. | +10–16% tok/s |
| 5 | `qat_loop_cache` / `qat_fast`: existing physical-block cache, now also caches experts with baseline dispatch and K/V without shared KV. No process-global quantizer mutation. Fresh per microbatch, cleared in finally. | +15–25% during QAT; +3–5% full-run average |
| 8 | `engram_vector_hash`: independent vectorized head hashes, cached multipliers; `engram_fast` includes it. CPU exact index tests cover duplicate tokens, short/missing left context and multiple seeds. | +2–4% tok/s |
| 9 | `engram_pack_projections`: independent packed K/V; `pack_projections`: QKV + FFN gate/up. `engram_fast` includes Engram packing and batched row QAT. | +2–4% tok/s (rank 9 envelope; no separate Engram KV gain measured) |
| 10 | `pinned_prefetch`: two pinned slots + separate CUDA copy stream, event before host overwrite, consumer wait/record_stream, exactly one optimizer step of sampler draws. No persistent lookahead across checkpoint boundaries. CPU/MPS reference path preserves batches. | +1.5–3% tok/s (rank 10 also proposed validation/optimizer work, so not all attributable to prefetch) |

No version-based item was skipped on local Torch 2.14.1: grouped GEMM and GQA symbols exist. CUDA build/layout/backward support is still a GPU-window gate. On older wheels, `moe_grouped_mm` / `moe_triton` refuse with **needs torch upgrade (+10–16% analytic)**; native GQA refuses with **needs torch upgrade (+3–6% analytic)**. Do not infer the active GPU wheel from the older library survey's 2.1 assumption.

CPU contract: loss atol/rtol=1e-5, parameter gradients 1e-4, updated weights atol=2e-5/rtol=2e-4 across three steps (first fp32, then QAT), two accumulation microbatches, nonzero Engram value projection. Separate original tests cover CPU/MPS fake-quant, CE, MoE and end-to-end gradients. CPU `aot_eager` exercises direct compiled embedding capture. No API support is inferred from a CPU fallback.

Deferred scatter and direct scatter require `.backward()`, not functional `autograd.grad`, higher-order differentiation or parameter gradient hooks; deferred scatter refuses DDP/compile. Do not checkpoint pending gradients; the trainer and A/B kit flush before every step. No GradScaler is used (trainer uses BF16). Exceptions abandon the current optimizer step and resume from the last completed checkpoint. Prefetch is single-process; interrupted iterators must be closed. Sampler generators must remain independent of the model RNG (current trainers use NumPy samplers).

Flag OFF behavior: no optimization installation; state_dict keys unchanged. Attention dispatch is now attached to individual attention modules; QAT/telemetry no longer monkeypatch module-level functions. Scalar telemetry may represent only logging microbatches; touched-row coverage remains complete. Compile + side-effect gradient paths / QAT caches is explicitly refused until separately proven. The trainer still uses existing AdamW and checkpoint format.
