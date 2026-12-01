# DeepSeek V4.1 Maya-S mixed three-GPU CUDA allocation diagnostic
Date: 2026-10-31 PDT. Evidence: **HOST** (native Windows build, CUDA logs, GPU state). Recommendations: **ADVICE**. This does not establish a working three-GPU inference route.

## Isolation and build
- Original production checkout: `F:\z-tmp\glm-engine-comparison-20261030\project-maya` at git `cd48762b6d4888205c130238dbc0c7f7904993cf`; retains its pre-existing modified `maya.py` and `src/ds4/ds4_model.cu`. No edits made in production.
- Diagnostic Git worktree: `F:\z-tmp\glm-engine-comparison-20261030\ds4-alloc-diagnostic-20261031`. Pre-existing working source variants copied from production, plus local diagnostic-only `dalloc` instrumentation.
- Separate Ninja/MSVC/CUDA 12.9 build, GPU architectures SM86 and SM89, Release, 120/120 targets linked, `BUILD_OK`. Diagnostic executable `build-sm86-sm89-diag\maya-ds4.exe`; original `project-maya\build-sm86-sm89\maya-ds4.exe` not replaced.
- Diagnostic instrumentation logs `n`, `sizeof(T)`, aligned allocation bytes, CUDA allocation error code/name/message, device ID, prior allocation count, tracked scratch, account class, `cudaMemGetInfo` status/values and pending error.
- Original host clocks/power limits, Paperclip services, Mac OpenCode Terminal session and stored evidence left unchanged.

## One bounded real three-GPU request
- GPU IDs selected and verified: GPU0 RTX4090 `GPU-2032d9d2-0a99-8395-db50-f6351549c1e2`; GPU1 RTX4090 `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9`; GPU2 RTX3090 `GPU-67dee5f9-d668-a5de-60c4-44fc348051f3`.
- Maya reported `layer split across GPUs [0, 1, 2] (auto)`, context 98,304, reserve 3,072 MiB/card, DSpark2, host expert copy approximately 132.6 GB; CUDA single-GPU-specialized decode path disabled in multi-GPU mode.
- The diagnostic executable was started on an isolated localhost port 19139. No production router config, binary or service was changed.
- Actual failure diagnostic:
  `DS4_ALLOC_DIAG phase=device-allocation device=0 elements=67584 element_bytes=1 request_bytes=67584 request_mib=0.064453 alloc_status=2 alloc_name=cudaErrorMemoryAllocation alloc_text=out of memory select_status=0 meminfo_status=2 free_bytes=0 total_bytes=0 prior_allocs=589 accounted_scratch=35424512 account_mode=scratch pending_status=2 pending_name=cudaErrorMemoryAllocation`.
- Thus, the earlier `cudaMalloc 0 MiB on CUDA0 failed` was *rounded*: the failed allocation is **67,584 B = 66 KiB**. GPU0 returned CUDA OOM (2). `cudaMemGetInfo` also returned error 2, so its reported zero free/total bytes are **not** a valid VRAM measurement. Exactly **zero output tokens** were produced; the one-shot correctness smoke **failed**.
- The diagnostic process shut down gracefully via SIGBREAK (launcher exit 0), with **no diagnostic Maya engines remaining**. The original single-4090 router was automatically restored and verified **ready**. The original production binary SHA-256 matched before and after: `997cd1f07da957ea1014bebb8eebc00ffc4c1995d1fc6c0e651cebbd8c9a1855`. The one-shot receipt is `one-shot-after-unload-result.json`; its status `cuda_failure_or_server_error` accurately reflects the failed smoke, while `restore_status=ready` confirms cleanup and restoration.

## Interpretation and next gate
- A small allocation failing after **589 successful tracked allocations** and 35,424,512 accounted scratch bytes indicates internal allocation pressure or an earlier CUDA context error/fragmentation; the exact mechanism is not proven. Avoid attributing it to host RAM, missing GPUs, or insufficient total physical VRAM on this evidence alone.
- **[ADVICE]** Next isolated source-level test: log `cudaMemGetInfo` *before* the final group of runtime scratch allocations, trace allocation size/count across CUDA0 and sizes already reserved for cached experts, and capture the first sticky error before any follow-on CUDA call. Change only the smallest demonstrated root cause; no further blind reserve ladders.
- Production route remains known-working single RTX4090. A three-GPU tok/s comparison remains **unavailable**, not zero throughput by algorithm.

## Artifact hashes and current publication state
- Isolated diagnostic binary SHA-256: `B49EF2125961D12843108E308C028235C0582FEA2C9C7C298E522CF31EA19FCC`; production Maya-S binary SHA-256: `997CD1F07DA957EA1014BEBB8EEBC00FFC4C1995D1FC6C0E651CEBBD8C9A1855`.
- Final one-shot private JSON receipt SHA-256: `15A57E4D493F5F86D673254325660CC324C8A41BB34F5BD39D5B836FB013C953`. The one-shot ended with a failed correctness smoke (HTTP 400, zero tokens) but `restore_status=ready`, `diagnostic_launcher_exit=0`, and zero diagnostic engines remaining.
- `git diff --check` passed in the isolated worktree. No changes were made to the production checkout.
- **Paperclip publishing not completed:** its Mac Pro launchd service was installed/enabled but inactive and both local port 3100 and HTTPS proxy health were unavailable (502). It was **not restarted** as part of this GPU task. The next authorized issue update should add this report to existing SCO-335, without changing ownership or accepted status.

## Evidence and retention
Diagnostic root: `F:\z-tmp\glm-engine-comparison-20261030\ds4-alloc-diagnostic-20261031`. Keep `build.log`, `configure.log`, `three-gpu-diagnostic-engine.log`, `one-shot-after-unload-launch.log`, `one-shot-after-unload-result.json`, `three-gpu-diagnostic.json` and diagnostic source. Review/retire these when a source-backed fix is accepted. Preserve original raw logs privately; no secret or raw transcript publication.
