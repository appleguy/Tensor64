# DeepSeek V4.1 Maya-S three-GPU CUDA failure: pinning-isolation experiment

**Date:** October 31, 2026 (PDT) | **Evidence:** HOST, one bounded A/B correction smoke. **Status:** Three-GPU CUDA OOM bypassed and one bounded exact-response correctness smoke PASSED; repeatability, parity and production readiness remain gated.

## Exact source and isolation
- WRX80 isolated Git worktree: `F:\z-tmp\glm-engine-comparison-20261030\ds4-alloc-diagnostic-20261031`, derived from Maya v1.1.42 `cd48762b6d4888205c130238dbc0c7f7904993cf`, carrying existing nonproduction source variants.
- Diagnostic source: `src/ds4/ds4_model.cu` with byte-exact allocation failure details, per-device scratch-entry CUDA state, and late CUDA0 pre-allocation probes. Production checkout, binary, router configuration, OpenCode sessions and services unchanged.
- GPU0 RTX 4090, GPU1 RTX 4090, GPU2 RTX 3090; source-verified automatic layer split `[0,1,2]`. DeepSeek V4.1 Flash Maya-S checkpoint unchanged, context 98,304, DSpark draft2, 3,072 MiB reserve/card. The host-copy pinning toggle is supported by `cp_pin()` in Maya source: `DS4_COPY_PIN=0` takes its established unpinned staging path, not a new inference algorithm.
- Baseline and challenger use the same trace-enabled executable; their configs differ in `DS4_COPY_PIN=0` plus separate log/receipt paths. Both use a direct localhost endpoint, not production router registration, and a guarded one-shot harness. Individual runs are serial, with separate model-specific unload and restore checks.

## Baseline: optional copied-expert pinning enabled
- On entering scratch setup, CUDA0, CUDA1, CUDA2 all had successful CUDA status and `cudaMemGetInfo` returns. CUDA0 began with 24,140,316,672 bytes free.
- CUDA0 had **3,208,642,560 bytes free** at its last 1,536-byte successful tracked allocation, `prior_allocs=589`; `cudaSuccess`, meminfo success. It later attempted to pin about 133 GB of host expert copies and reported insufficient lockable OS memory.
- Before the next 67,584-byte CUDA0 `cudaMalloc`, the CUDA prior-error state was **already** `cudaErrorMemoryAllocation` (2), and `cudaMemGetInfo` itself returned 2. That attempted allocation also failed, HTTP 400, no output.
- This brackets the *first observed* CUDA error transition to the host-registration / post-copy phase; it does **not** independently identify whether `cudaHostRegister`, the pin-room `cudaHostAlloc` test, or another asynchronous CUDA operation first set the error. Do not mistake failed meminfo output 0 for a measured zero free VRAM.

## Challenger: `DS4_COPY_PIN=0` only
- Host expert copies remain in RAM, but the optional attempt to pin those copies is skipped. Maya retains its documented staging fallback.
- CUDA0 successfully passed the previously failing region: trace rows 598–604 show `cudaSuccess`, with approximately 3.2 GB VRAM free. The model served the 36-token prompt in about 1.2 seconds (~29.1 prompt tokens/sec) and generated **19 tokens in ~4.89 seconds, 3.89 tokens/sec**, `finish=stop`, with the exact visible response **`READY`**. The one-shot receipt reports `status=pass` and `smoke.correct=true`. MTP/draft telemetry: 10 of 13 drafted tokens accepted. Each of CUDA0/1/2 participated.
- This is a bounded first-actual-generation proof, not a repeated performance distribution or coding quality/parity acceptance. The low-rate 19-token run cannot be fairly compared to the 4,096-token one-GPU Max review decode.

## Root-cause boundary and recommendation
- Evidence strongly implicates optional copied-expert pinning on this Windows/WDDM mixed-GPU configuration. It does not prove which CUDA host-allocation call first failed. The smallest supported workaround is `DS4_COPY_PIN=0` **only for isolated three-GPU sessions**, not a production/global default.
- Next if pursuing production readiness: source-instrument the concurrent `cudaHostRegister` failures and the `pin_room()` probe with status and correct per-thread error capture, then qualify checksum/parity and multi-turn outputs under mixed GPU on the unpinned path. Only after repeat runs should throughput/correctness be compared fairly to the RTX4090 baseline.

## Source receipts and lifecycle
- Isolated source root on WRX80 above. Baseline engine log `three-gpu-diagnostic-engine-trace-v2.log`, receipt `one-shot-trace-v2-result.json`; challenger engine log `three-gpu-diagnostic-engine-pin0-v3.log`, receipt `one-shot-pin0-v3-result.json`.
- Original baseline trace binary preserved in `maya-ds4.trace-v1.backup.exe`; corrected pin0 config in `three-gpu-diagnostic.pin0-v3.candidate.json`. No new CUDA binary was necessary between baseline and challenger.
- Cleanup **verified:** exact diagnostic launcher exited with code 0, zero diagnostic engines remained, original single RTX4090 router returned to `ready`, GPUs1/2 idle. The production binary SHA-256 matched before and after: `997cd1f07da957ea1014bebb8eebc00ffc4c1995d1fc6c0e651cebbd8c9a1855`.
- Isolated traced executable SHA-256 `79576098D9471B794C42EDC61EA31E1DF2BF1DB165E3F8964D12C81511603C95`; v2 failing receipt SHA-256 `ECCBFA2FD4184F4F475A459A691BE9F3EF2A575C4265B53998E8A08AC022198C`; v3 passing receipt SHA-256 `A4C02D83A1B0C0072F39A2E79330D89840F0BE9E200519CF45110FEC71B93FE1`; pin0 config SHA-256 `F86D4E685772A619C2DCE3EF7D4137ACAA000CBC5B71AC5AF00D6D93652EA371`. Keep all original receipts until Tensor64 lead reviews the bounded result; retire additional scratch after adoption.
