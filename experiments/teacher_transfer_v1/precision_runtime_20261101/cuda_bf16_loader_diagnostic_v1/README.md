# CUDA native BF16 model-loading failure: discriminating allocator tests

**Verified 2026-11-01 16:29–16:42 PST on physical WRX80 GPU1 RTX4090, all under genuine SCO-301 versioned v11 single-GPU admission and canonical CAS leases.** No trained model was loaded by these *allocation-only* tests; CUDA12.4/CUDA12.9 runtimes, GGML original backend binaries, GPU policy and live Maya were not changed.

## Findings (original SHA-256 receipts below)

| Admitted experiment | Exact implementation tested | One 16 GiB allocation | 12 and 8 GiB | Free before/after |
| --- | --- | --- | --- | --- |
| cuda129_direct_receipt.json | Official CUDA 12.9 `cudaMalloc` | **PASS** | PASS | 23,040 MiB / 23,040 MiB |
| cuda124_direct_receipt.json | **Bundled** llama.cpp CUDA 12.4 `cudart64_12.dll`, `cudaMalloc` | **PASS** | PASS | 23,040 MiB / 23,040 MiB |
| cuda124_managed_receipt.json | Same bundled CUDA 12.4, `cudaMallocManaged` | **PASS** | PASS | 23,040 MiB / 23,040 MiB |
| ggml_cuda124_native_buffer_receipt.json | **Exact existing GGML** `ggml-cuda.dll` and `ggml-base.dll`, exported `ggml_backend_cuda_buffer_type` → `ggml_backend_buft_alloc_buffer` | **PASS** | PASS | 23,040 MiB / 23,040 MiB |

Each 16 GiB allocation left approximately 6,654–6,656 MiB free and was released cleanly. For the direct and GGML tests, allocating 16 GiB as sixteen 1 GiB chunks was intentionally unnecessary, since the single allocation had already succeeded. Do **not** misread `chunks_16GiB_success=false` with an empty chunk list as a failure. The exact original backend `ggml-cuda.dll` had file SHA256 `aa1a76dccd86928dcea2a7328360ff7ca4ba4df0538f2d8c9921b5344ae2b988` and original bundled CUDA12.4 DLL `d28e42265da7462162a54da6b7a99ea4fa2caf8139d862bb500db875d0b32dfc`.

**Decisive boundary:** these tests disprove the narrow hypotheses that (a) the 4090 cannot allocate 16 GiB in one call, (b) the bundled older CUDA12.4 runtime alone prevents it, (c) WDDM has a universally binding per-call 13–16 GiB limit on this machine, or (d) the existing exported GGML CUDA buffer allocator cannot allocate 16 GiB by itself. They **do not** prove why the *llama model-loading sequence* fails.

## Prior BF16 model-load failures, preserved separately

The original officially post-trained Unsloth LFM2.5-8B BF16 GGUF is source-verified at 16,947,260,768 bytes (SHA256 `bc9c40afbdbeb0bbc764f52c7d0b0088701fdecc78668c92ebc0a89e4a463bbe`), with exact official HF / GGUF C1 26/26 tokenizer IDs (receipt SHA256 `7701e557aba037d249f5c5cc21cbc6550a71e1db5eaf5e5d0a44cb6350925408`). Yet the existing llama.cpp native scorer failed before producing any logits:

- **GPU1, full 99 layers:** one model CUDA buffer of 16,154.31 MiB failed `cudaMalloc`, child exit 1, root `E:\Tensor64\sco301\gpu1_lfm_posttrained_bf16_gguf_c1_run_20261101_07`, exit SHA256 `8d3e96dd5080d9c0e96da3af0098beaa264835f4d5e1495e448ff3c5a94de252`.
- **GPU1, 19 layers:** one 13,117.10 MiB CUDA buffer failed, exit SHA256 `c92c3b5d7fde21bfb936ae1a7bb5b55d59cf3b2be665631689278d56d35420d7`.
- **GPU2 RTX3090, full offload:** same 16,154.31 MiB model buffer failed despite 23,336 MiB initial free, exit SHA256 `6cca664284ab2df65e04bab649c602d1d2c9ca6da831d488dc2b4eb449002a30`. This excludes a display-attached-4090-only explanation.
- **GPU1, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`:** changed, source-pinned single-GPU scorer spec activated the backend's `cudaMallocManaged` option, but the same model-load failure persisted; full stderr SHA256 `02e70664917f3e365e43b5040589b8f3280c014ff165084d849018ebd4c18097` matched the original, and supervisor EXIT SHA256 `8e71c5567887f8f4f9438db70d68c9b870450432b24d92dc9e169bec27e5fd06`. **The identical stderr does not establish whether the env branch was taken**; the code's error message says "cudaMalloc failed" for either allocation implementation.

Each failed model-score child exited 1; each original supervisor safely released its lease. A parent supervisor exit 0 indicates teardown, **not student logits**. Never reuse a failed run root or make an unchanged third model-load attempt.

## Next *root* discriminator, not another benchmark or speculative restart

Use the original `ggml-cuda.cu` file of llama.cpp b11716 (the historical code lives in `F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\toolchain\llama.cpp-b11716\ggml\src\ggml-cuda\ggml-cuda.cu`). This backend's static `ggml_backend_cuda_buffer_type_alloc_buffer` at approximately line 923 directly calls `ggml_cuda_device_malloc`, which selects `cudaMalloc` or `cudaMallocManaged`. Its temporary CUDA **VMM pool** already uses mapped physical allocations, but the model buffer itself does not.

1. **Isolated native SM89-only *instrumented* backend copy, not production Maya:** insert `cudaMemGetInfo` and `cudaGetLastError` diagnostics immediately before and after the model-weight buffer call. Record the model loader's actual free VRAM, CUDA device identity, request size, return code and earlier allocations *in the same process*, plus Windows GPU process budget if available. Do not guess from `nvidia-smi` before model loading.
2. If free VRAM *at allocation time* falls below the request plus safety overhead, identify the earlier CUDA/model staging allocator and remove or defer it, preserving numerics. If enough memory remains but the call fails, trace the backend's CUDA context/error state and initialization order; test exact same DLL with the source-pinned buffer-only control again. Only then consider an isolated SM89-native allocator patch or version upgrade with strict A/B.
3. **Do not change GPU driver/WDDM, live Maya, shared CUDA, GPU power settings or other GPU slots.** Do not relaunch original model configs or claim CUDA 13.4/FP8 speedup from this evidence.
4. Science priority: do not block original student-quality GPU work on this optional native BF16 GGUF path. The independently qualified **HF Transformers BF16** teacher on GPU2 already supplies a proper full-precision reference, and native Q8_0 is the efficient score-only baseline. Current J4 matched CE/KD under SCO-339 has priority.

All source and evidence here are aggregate/nonprivate; the raw WRX failures, row-level C1 source, model weights and all original receipts stay in their existing locations until at least **November 30, 2026**. The original local-owned CUDA allocation probes were complete, cleanly released GPU1 after each, and were never run on GPU2 or GPU0. Related original issue: https://Scotts-Mac-Pro.local/SCO/issues/SCO-301 and coordination issue SCO-396.
