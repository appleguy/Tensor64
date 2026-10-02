# SmolLM2 layer 12 captured-input Ares probe

**Date:** 2026-10-02  
**Emulator:** Ares v148, native macOS arm64, Expansion Pak, 8 MiB RDRAM map  
**Checkpoint:** HuggingFaceTB/SmolLM2-135M-Instruct, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`  
**Prompt:** `In 1945 Japan`, pinned chat template, 37 input tokens  
**Probe:** layer 12, affine groupwise INT4 weights (group size 64), per-vector symmetric INT16 activation encoding, FP32 output

## Result

The probe consumed the exact 37 × 576 activation matrix captured from the N64 layer-11 run and emitted 21,312 finite FP32 values. The target token position is 36.

| Comparison | Max absolute error | RMSE | Values > 0.01 | Target-position max |
| --- | ---: | ---: | ---: | ---: |
| N64 output vs host layer 12 from identical input | 0.000579834 | 0.0000456113 | 0 | 0.0000457764 |
| Host layer 12 from N64 input vs host-chain input | 0.701172 | 0.00510907 | 22 | 0.00750589 |
| N64 layer 12 output vs host-chain output | 0.701172 | 0.00510923 | 22 | 0.00750971 |

The same-input comparison keeps layer-12 arithmetic error separate from upstream differences. In the host input-path comparison, the maximum remains at p0/c507 (`−0.701171875`), with threshold exceedances at p0 (13), p2 (2), p4 (1), p5 (1), p9 (1), p25 (3), and p26 (1). The target-position maximum remains below 0.01.

The p0/c507 output from both host paths rose from about 14.18 at layer 10 to about 26,141 at layer 11; layer 12 then lowered both values by about 9.754 while preserving their 0.70117 difference. This localizes when the large activation appears in these recorded host paths, but does not explain why. Channel concentration alone does not establish a channel-specific cause. A pinned MLX-stage comparison or targeted stage trace is the next useful diagnosis.

## Timing and memory

Instrumented stages totaled 979,997,921 guest ticks, or 20.90662 guest-counter seconds at 46.875 MHz. This is one layer's 37-position causal pass, not host elapsed time, full-model prefill, generated-token latency, or physical-console performance.

| Tracked item | Bytes |
| --- | ---: |
| Quantized pack | 2,934,656 |
| Matrix workspace | 1,769,472 |
| Additional packed embedding rows | 10,656 |
| Activation buffers, including KV state | 852,480 |
| Explicit live bytes | 5,567,264 |
| Projection scratch | 58,564 |
| **Tracked peak** | **5,625,828 (5.37 MiB)** |
| RDRAM map | 8,388,608 |

The 56,832 KV bytes are included in activation buffers. Tracked memory excludes allocator overhead, RSPQ command storage, code, stack, and other runtime allocations; it is not a full-model memory proof. ROM-payload read and weight-copy costs were 26,542,032 and 4,115,125 guest ticks. These are Ares ROM-filesystem measurements, not EverDrive X7 or SummerCart64 transfer-rate estimates.

## Reproduction artifacts

| Artifact | SHA-256 |
| --- | --- |
| ROM `tensor64-smol-layer12-captured-input-g64-2026-10-02.z64` | `7981169c6137290557077e2656923762e2700e17e438f7b0872d407cac00b9a8` |
| Ares log `ares-v148-smol-layer12-captured-input-g64-8m-2026-10-02.log` | `53d98275a83cbbb88a742ddb00ba148d8ca04a41f2d09ca2eb93e0f9d66b760b` |
| Captured N64 layer-12 output | `6a6f1abc82a9b04deb92c570ee74f6d71606e5f01a11b434f5393994baeede55` |
| Accuracy-comparison JSON | `2897697eeb014fb56e8152bb8d24716c62fb0ee31900208ef6c5f934bf6d7a4e` |
| N64-input augmented validation pack | `02e6523f0d5fbd86fbd71033ad168f289ee1654417446ad493d4aaa391113e35` |
| Host-chain augmented validation pack | `2e8a543c8c71ae13ed8b38411a9daa0ebd07a4e8799147675b9ad283915c0a02` |
| Host-reference JSON from N64 input | `62f87713efe9b463a644cda3d961b329942e551b6a9a857f63b07957b596c014` |
| Host-reference JSON from host-chain input | `595a3ae9683351b501f971eb3f5ffd4493391d4e913768dca568a8472a80fe34` |

The packs, activation matrices, and comparison files are on NVM in `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/`. The Ares probe process closed after its result markers. A GPT-6.1 Sol Low review independently verified the layer-12 hashes, chunk capture, metrics, tick conversion, and memory accounting; it found that Low reasoning was sufficient to report this result.
