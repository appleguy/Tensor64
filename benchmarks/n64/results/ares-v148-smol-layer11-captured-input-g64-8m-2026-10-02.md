# SmolLM2 layer 11 captured-input Ares probe

**Date:** 2026-10-02  
**Emulator:** Ares v148, macOS arm64, Expansion Pak, 8 MiB RDRAM map  
**Checkpoint:** HuggingFaceTB/SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac  
**Prompt:** In 1945 Japan, pinned chat template, 37 input tokens  
**Probe:** causal layer 11, affine groupwise INT4 weights (group size 64), per-vector symmetric INT16 activation encoding, FP32 output

## Result

Layer 11 consumed the exact 37 × 576 FP32 activation matrix captured from the N64 layer-10 run. It emitted 21,312 finite FP32 values. The target token position is 36.

| Comparison | Max absolute error | RMSE | Values > 0.01 | Target-position max |
| --- | ---: | ---: | ---: | ---: |
| N64 output vs host layer 11 from the identical N64 input | 0.000630379 | 0.0000445292 | 0 | 0 |
| Host layer 11 from N64 input vs host layer 11 from host-chain input | 0.701172 | 0.00507320 | 16 | 0.00668764 |
| N64 layer 11 output vs host-chain layer 11 output | 0.701172 | 0.00507312 | 16 | 0.00668764 |

The maximum host input-path difference is at p0/c507 (−0.701172). Thirteen of the 16 values over 0.01 are at prefix position 0; the other three are p2/c507, p9/c507, and p25/c507. At p25/c507, the host-path difference decreases from +0.0203476 at layer 10 to +0.0147743 at layer 11. The target-position maximum remains below 0.01.

Compared with layer 10, same-input N64-versus-host error decreases, while the host input-path maximum, RMSE, threshold count, and target-position maximum increase. Report this as an observed increase in path-difference magnitude, concentrated mainly at position 0. It remains distinct from N64-versus-host arithmetic error on identical inputs. These measurements do not establish a cause, monotonic behavior across later layers, final-logit accuracy, or output quality. GPT-6.1 Sol Low independently verified the files, metrics, hashes, timing, and memory accounting. A higher-reasoning review may help a later causal diagnosis; it was not needed to verify or report this measurement.

## Timing and memory

Instrumented stages totaled 980,068,417 guest ticks, or 20.90813 guest-counter seconds at 46.875 MHz. This is the timing for one layer's 37-position causal pass, not host wall time, full-model prefill, generated-token latency, or physical-console performance.

| Tracked item | Bytes |
| --- | ---: |
| Quantized pack | 2,934,656 |
| Matrix workspace, as logged | 1,769,472 |
| Additional packed embedding rows | 10,656 |
| Activation buffers, including 56,832 bytes of KV state | 852,480 |
| Explicit live bytes | 5,567,264 |
| Projection scratch | 58,564 |
| **Tracked peak** | **5,625,828 (5.37 MiB)** |
| RDRAM map | 8,388,608 |

The explicit-live total is pack + matrix workspace + packed embedding rows + activation buffers. The 56,832 KV bytes are included in activation buffers. Tracked memory excludes allocator overhead, RSPQ command storage, code, stack, and other runtime allocations; it is not a full-model memory proof.

The ROM-payload read took 26,542,032 guest ticks and measured weight copying took 4,115,125 ticks. These are ROM-filesystem probe costs, not estimates of EverDrive X7 or SummerCart64 transfer speed.

## Reproduction artifacts

| Artifact | SHA-256 |
| --- | --- |
| ROM tensor64-smol-layer11-captured-input-g64-2026-10-02.z64 | 2e787d979cf40f86877404df3ce42f69fdba7fab8fbbbc07c489ab3c19b230a8 |
| Ares log ares-v148-smol-layer11-captured-input-g64-8m-2026-10-02.log | 93107c577ec87fc82a47b7b852a4b34426765b725344903438dd508735f93faa |
| Captured N64 layer-11 output | 6c8de8b2941c35af58299fd151af08813cb1485947dad0f613e517763d3a4405 |
| Accuracy-comparison JSON | 1028d28701bb8bc135d089a950b76c86073a0fa694825c38a0398fa6d37fffb8 |
| N64-input augmented validation pack | 0a907fdab893e9f48a7ab323b61941a328d88ac01af934dd3722331c416b5784 |
| Host-chain augmented validation pack | e10eecf8cc1d799265f2480bc98f76500492988c619230944387e17937ee6520 |
| N64-input host-reference JSON | a47b0eb51c0bc35aab31b907cf476c915a9b9582b859b7a447d4726487b7d808 |
| Host-chain host-reference JSON | eeed6b1a7a0d382e051135244d3d48091bd4fdab1f56c02eb9a7f7bff1fef4aa |

The packs, input/output activation matrices, and comparison data are on NVM in `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/`. All 444 logged activation chunks matched the captured output file. The Ares probe process closed after its completion markers; the user's prompt-demo process was left running.
