# Teacher-cache writing variant for the 50 M-token distillation test (candidate packet)

t64-codesign, 2026-10-23 14:3x PDT. Precondition (a) of the route decision in ledger 7942a09b. Nothing here is installed or run on any host, nothing is trained or scored, and no quality or speed number is claimed. Private packet: `Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/cache_writer_20261023/` (README, patch, plan, 154 request bodies, spec candidate, tools, 33 fixtures, `SHA256SUMS` 177 files). Row-level data stays in Private.

## What was built
- A third opt-in (`MTPLX_T64_PROJECTION_CACHE=1` plus a host-pinned `cache` spec block) on the executed projection diagnostic. Per selected row it keeps the top-32 projected student IDs and their probabilities conditional on the projectable mass (float32), writes one atomic, fsynced chunk file per request (40 micro-batches, the unit measured at 782 s) and returns only a receipt. Existing aggregates are unchanged by construction.
- An in-engine independent check: every 64th row (all rows of the sentinel) is recomputed by a separate float64 NumPy path; the request aborts and writes nothing if a value differs by more than 4.2e-7 (t64-training's noise bound), the mass by more than 1e-6 relative, or the top-1 differs.
- A CPU tool that verifies chunks against the replay plan (exact `(micro, b, s)` position set and teacher logit-row binding, hashes, single teacher configuration) and assembles the dense `topi/topl/tail/valid` layout the trainer's `KDCache` reads.

## Plan numbers (MEASURED-CPU, tokenizer plan on the WRX slice of micro-batches [0, 6096), hashes re-checked, 0 replay mismatches)
44,542,471 labelled positions; 35,379,365 aligned (79.43 %); 1,372 partial-UTF-8 windows CE-only; 0 adjacency mismatches; 37,055,944 teacher input tokens in 153 chunks (shards 1-9 = 16 chunks, shard 10 = 9); max teacher prompt 414. Chunk 0 and the sentinel request bodies are byte-identical to the already executed ones; the first 40 micro-batches' masks and logit index equal the earlier proposal.

## Cost (ANALYTIC from the measured 321 teacher tok/s)
37.06 M tokens / 321 tok/s = 32.1 h engine time plus about 1 % verification; Metal cost of the added argsort/gather unmeasured. Sparse chunks about 7.4 GB, dense cache about 6.5 GB. A crash loses at most one chunk (about 13 min).

## Verification (CPU, MLX on CPU with deterministic logits; not Metal)
27 fixtures in the engine venv plus a torch test: the earlier 12 unchanged; cache on/off aggregate parity; values vs a float64 reference within 4.2e-7 with identical top-1; the verification gate aborts with nothing written; atomic write, no overwrite, crash leftover recoverable; spec-block and request-scope validation; no row values leave the route; exact rank-32/33 tie does not false-alarm; tool tamper/missing-row/config-drift detection; the assembled dense cache loads in the real `KDCache` and gives a finite `kd_mixed_loss`. Four injected bugs (reversed order, unnormalised values, strict tie edge, misaligned ids) each fail the suite. Live engine base files re-hashed read-only after the 14:00 reboot: unchanged.

## Status and gate
The owner has not approved exclusive Mac Qwen time (his selector answer asked for more explanation; t64-training published a report). Per t64-training 14:30 there is no host-window or mac-lead admission request until he chooses; the packet waits. Admission, installation and every run step are the Mac Host Lead's. Not claimed: Metal behaviour, cache-writing throughput, any KD effect, N64 relevance.
