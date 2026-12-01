# DeepSeek V4.1 Maya-S: single RTX 4090 vs mixed three-GPU trial
**Date:** 2026-10-31 PDT | **Evidence class:** HOST (native WRX80 logs/JSON/VRAM), with ADVICE only for proposed experiments.

## Test provenance and isolation
Checkpoint DeepSeek-V4.1-Flash-1017 Maya-S IQ2_XXS, pinned six-shard checksum-verified publisher checkpoint, original hash/integrity receipts retained. Maya native Windows build `project-maya/build-sm86-sm89/maya-ds4.exe`, context 98,304, DSpark draft2, Max reasoning, temperature zero on evaluation requests. GPU UUIDs: GPU0 RTX4090 `GPU-2032d9d2-0a99-8395-db50-f6351549c1e2`; GPU1 RTX4090 `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9`; GPU2 RTX3090 `GPU-67dee5f9-d668-a5de-60c4-44fc348051f3`. All clocks kept at host-policy 2520/2520/1695MHz, power limits 450/450/400W. No power, fan, service or Tensor64 training reservation changes. Existing Mac OpenCode sessions remain preserved.

## Verified one-GPU measurements
Original 800-token coding benchmark on already-loaded GPU0 (same coding prompt/tool contract): stage 1 1,463 cold prompt tokens at 194.6 tok/s; stage 2 800 tokens at **23.9 tok/s**, 468/548 drafts accepted, **0 tokens reused after tool boundary**. This stopped at length mid-function; no assertions and no coding pass.
New full4096 matched recipe on GPU0: stage 1 1,463 cold prompt tokens at **191.8 tok/s**, 37 completion tokens at **16.8 tok/s**, finish `tool_calls`. Stage 2 decoded **4,096 output tokens at 22.4 tok/s**, 0 cached after tool, expert cache 57.9% hit, finish `length`. All output was internal reasoning; visible code content was empty, no assertions or correctness claim. Static quality checker recorded `static_accept=false`. This is a decode throughput measurement only.

## Verified three-GPU placement and failure
Three-card route `deepseek-v4.1-flash-maya-s-three` uses source-backed `--tp 0` normalized to layer split (not three-way tensor parallel), actual `[0,1,2]`. System guarded admission included exact GPU UUIDs and rejection of unknown GPU compute processes. Windows GUI processes on GPU1 were explicitly enumerated; GPU2 had none. Existing GPU0 route was allowed to unload naturally before launching the three-card route.

- **Trial A: 1,024 MiB reserve per GPU.** Maya loaded layers across GPU0/1/2. VRAM expert allocations 16.77/17.05/16.77 GB; 11,435 CPU-lane experts copied into 126.1 GB RAM. The attempt to pin ~126.5 GB host copies failed; engine fell back to staging. Internal CUDA expert-room log reported 0 MiB free on all three cards. First request failed with `cudaMalloc 0 MiB on CUDA0 failed`; HTTP 400 and **0 tokens**.
- **Trial B: 3,072 MiB reserve per GPU.** Isolated challenger saved separately. VRAM expert allocations 14.61/14.90/14.63 GB; 12,020 CPU-lane experts copied into 132.5 GB RAM, with ~90.5 GiB system RAM free. Pinning ~133.0 GB failed; engine retained staging fallback. Again internal GPU free 0 MiB and first request failed with **the same CUDA allocation error**, HTTP 400, **0 tokens**.

The initial model-change HTTP 500 was a separate admission race while the old GPU0 Maya process was still exiting; once naturally exited, three-card loading succeeded. Other safety-preflight refusals likewise did not produce an engine inference attempt. Do not count these as CUDA failures or hide them.

## Conclusion, caveats and next falsifiable test
**Three-GPU decode throughput is not measurable with this build/configuration.** The model's additional VRAM residency is real, but neither tested three-card setup generated any tokens. Comparing its hypothetical throughput to GPU0's 22.4 tok/s would be invalid. The two trials also differed in reserve size, so do not describe them as equal-memory matched A/B outcomes.

**Next isolated engine diagnostic [ADVICE]:** At `project-maya/src/ds4/ds4_model.cu:2318`, log exact requested allocation **bytes** (existing `b >> 20` rounds sub-MiB to 0), CUDA status/string and per-device `cudaMemGetInfo`, caller/allocation stage, plus outstanding host-pinning status. Reproduce one synthetic 3-GPU startup/request only in a separate diagnostic build after fresh GPU admission. Stop at identical failure and avoid further blind reserve increases. Test only after a clear source-backed fix; require successful requests, parity, then matched coding throughput.

## Artifacts, rollback and lifecycle
All raw receipts on WRX80:
`F:\z-tmp\glm-engine-comparison-20261030\gpu4090-vs-three-deepseek-20261031\`
- `gpu0-4090-ram-coding-benchmark-full4096.json`, `gpu0-4090-ram-coding-quality-full4096.json`, historical `gpu0-4090-ram-coding-benchmark.json`.
- `gpu012-three-ram.engine.log`, `switch-three-guard-receipt.after-exit.json`, `switch-three-guard-receipt.reserve3072.json`.
- `gpu012-three-ram.reserve1024.backup.json` (original SHA-256 `CDCF8FEECCB4E2D9307244B06CD29D7656B36AAD295861459A6F439F5F83F91C`), `gpu012-three-ram.reserve3072.failed.json` (SHA-256 `42AFB729B1CCDC0778CDF6ED0013F266C7B838DD6303D1373E5254627A3ACC40`).
- Exact model-specific unload API returned OK; the failed three-GPU PID exited without forced kill. Original three-GPU config restored byte-identically. The known-working single-4090 router was reloaded and verified **ready** with an exact 15-token STOP smoke (receipt `restored-single4090-receipt.json`); the extra two GPUs remain free. No OpenCode session or router service was restarted.

Keep receipts for the next Maya allocation diagnostic; retire duplicate scratch scripts after the source-backed outcome is committed. Do not publish raw model-generated code or session transcripts.
