# Training throughput round 2 — CPU-verifiable report

README: CPU-only diagnostics for task `20261024-114435-f2fd`; no GPU throughput claims.

## Part 1 — screened flags

- `defer_telemetry`: Root cause of the reported CUDA screen failure is **not established**. The candidate path suppresses model/Engram stats on non-logging microbatches and temporarily disables `cfg.moe_telemetry` while forwarding (`kernel_optimizations.py:795-817`, `run_ab.py:181-184`). Those paths only guard detached telemetry collection and should not change the objective. A tiny fixed-seed CPU MoE with `grad_accum=2`, five optimizer steps and identical batches reproduced exact per-microbatch losses and exact grad norms. Thus the reported failure was not reproducible on CPU. No fix is claimed.
- `fused_ce_chunked`: The hand-written chunked CE has its own chunk reduction (`total_nll += chunk_sum`) and manually implements the softmax gradient. On the tiny CPU run the first observed loss delta was `2.3841858e-7`; following losses were equal at printed precision, and grad norms were equal at printed precision across five steps. This is consistent with reduction-order rounding, but does not explain the screened CUDA failure. Root cause for that screen remains unconfirmed; no fix is claimed.

Reproduction command used the installed PyTorch environment:

```sh
/Volumes/NVM/AI_Agent_Runtime/python/c315-ml/bin/python <inline tiny-model script>
```

The source regression suites were not changed or run. No GPU, WRX access, external spend, or tok/s measurement was used. There is no defensible pass/fail verdict for the GPU screens from this CPU-only evidence.

## Part 2 — MoE lean dispatch

Not implemented. No `moe_lean_dispatch` flag or exactness tests were added, so no parity claim is made for top-k/route-mode combinations.

## Commit

No repository files changed; no commit was created. The checkout had unrelated dirty work, left untouched.
