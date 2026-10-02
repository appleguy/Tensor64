# SmolLM2 layer 9 captured-input Ares probe

**Date:** 2026-10-02  
**Emulator:** Ares v148, macOS arm64, Expansion Pak, 8 MiB RDRAM map  
**Checkpoint:** HuggingFaceTB/SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac  
**Prompt:** In 1945 Japan, pinned chat template, 37 input tokens  
**Probe:** causal layer 9, affine groupwise INT4 weights (group size 64), per-vector symmetric INT16 activation encoding, FP32 output

## Result

Layer 9 consumed the exact 37 × 576 FP32 activation matrix captured from the N64 layer-8 run. It emitted 21,312 finite FP32 values. The target token position is 36.

| Comparison | Max absolute error | RMSE | Values > 0.01 | Target-position max |
| --- | ---: | ---: | ---: | ---: |
| N64 output vs host layer 9 from the identical N64 input | 0.000885010 | 0.000106205 | 0 | 0.000491142 |
| Host layer 9 from N64 input vs host layer 9 from host-chain input | 0.0269165 | 0.00127356 | 1 | 0.00305200 |
| N64 layer 9 output vs host-chain layer 9 output | 0.0269470 | 0.00127414 | 1 | 0.00314116 |

The one host path difference above 0.01 is at prefix position 25, channel 507 (+0.0269165); p25/c260 is -0.00403976. The same-input N64-versus-host comparison remains small.

At layer 8, the host input-path comparison had max 0.065948 and two values over 0.01, at p25/c260 and p25/c507. At layer 9, the observed path difference is smaller and only p25/c507 remains above 0.01. This single observation does not show resolution, monotonic convergence, isolated FP32-rounding causation, or final-logit/model-quality behavior. Aggregate maxima and RMSEs cannot be subtracted to assign per-layer error.

GPT-6.1 Sol Low reviewed the interpretation and recommended describing the layer-9 measurement as observed attenuation while keeping numerical sensitivity open. The metric applies to this pinned model, quantization/export path, prompt, and intermediate layer only.

## Timing and memory

Instrumented stages totaled 980,003,006 guest ticks, or 20.90673 guest-counter seconds at 46.875 MHz. This counter total covers this one layer's 37-position causal pass; it is not host wall time, full-model prefill latency, or generated-token latency.

| Tracked item | Bytes |
| --- | ---: |
| Quantized pack | 2,934,656 |
| Matrix workspace | 1,769,472 |
| Activation buffers, including 56,832 bytes of KV state | 852,480 |
| Explicit live bytes | 5,567,264 |
| Projection scratch | 58,564 |
| **Tracked peak** | **5,625,828 (5.37 MiB)** |
| RDRAM map | 8,388,608 |

Tracked memory excludes allocator overhead, RSPQ command storage, code, stack, and other runtime allocations. The KV figure is already included in activation buffers. This is not a full-model memory proof.

## Reproduction artifacts

| Artifact | SHA-256 |
| --- | --- |
| ROM tensor64-smol-layer9-captured-input-g64-2026-10-02.z64 | 0b53f96f107189ce7465d3b19efa5dda7a7692ae3a692c66e81017fa51c97038 |
| Ares log ares-v148-smol-layer9-captured-input-g64-8m-2026-10-02.log | c7e628e5d6177e7bb7b5948468df78f915540d8094d339f51c02a6b91dcd48c1 |
| Captured N64 layer-9 output | 399368ce51cde0acea2e1b5921c4f0e65dc27182777e991042f5d69b61cd1cd2 |
| Accuracy-comparison JSON | 5d4789497de405a1b197c8b4ec2fa8fa7595f817288b36c687e5c95baaaa30d9 |
| N64-input augmented validation pack | 02e06b0a3267147df4fd063d4c3f1755e1a8336a16cde723df2d6bea187280d6 |
| Host-chain augmented validation pack | 13f37f991e96e0041fc4c0e7bc071a9cb7a4fd0c72f076f86977f857a7806654 |

Validation packs and comparison data are in the NVM eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/ directory. The Ares probe process closed after its completion marker; the user's prompt-demo process was left running.
