# SmolLM2 layer 10 captured-input Ares probe

**Date:** 2026-10-02  
**Emulator:** Ares v148, macOS arm64, Expansion Pak, 8 MiB RDRAM map  
**Checkpoint:** HuggingFaceTB/SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac  
**Prompt:** In 1945 Japan, pinned chat template, 37 input tokens  
**Probe:** causal layer 10, affine groupwise INT4 weights (group size 64), per-vector symmetric INT16 activation encoding, FP32 output

## Result

Layer 10 consumed the exact 37 × 576 FP32 activation matrix captured from the N64 layer-9 run. It emitted 21,312 finite FP32 values. The target token position is 36.

| Comparison | Max absolute error | RMSE | Values > 0.01 | Target-position max |
| --- | ---: | ---: | ---: | ---: |
| N64 output vs host layer 10 from the identical N64 input | 0.000953674 | 0.0000805015 | 0 | 0.00000762939 |
| Host layer 10 from N64 input vs host layer 10 from host-chain input | 0.0203476 | 0.00149631 | 6 | 0.00482512 |
| N64 layer 10 output vs host-chain layer 10 output | 0.0202789 | 0.00149570 | 5 | 0.00482368 |

The host input-path values above 0.01 are p0/c134 (+0.0127959), p0/c246 (+0.0124035), p0/c369 (-0.0101743), p0/c531 (+0.0105362), p1/c507 (+0.0100632), and p25/c507 (+0.0203476). The same-input N64-versus-host comparison remains small.

The host input-path maximum is smaller than layer 9's 0.0269165, but its RMSE is larger (0.00149631 vs 0.00127356) and the count above 0.01 rises from one to six. Describe this as a changed distribution with a smaller largest observed difference, not as an overall improvement or monotonic attenuation. This probe does not establish resolution, identify FP32 rounding as the cause, or measure final-logit/model quality. GPT-6.1 Sol Low independently checked the comparison values and endorsed that limited interpretation.

## Timing and memory

Instrumented stages totaled 980,052,555 guest ticks, or 20.90779 guest-counter seconds at 46.875 MHz. The counter total covers this one layer's 37-position causal pass; it is not host wall time, full-model prefill latency, or generated-token latency.

| Tracked item | Bytes |
| --- | ---: |
| Quantized pack | 2,934,656 |
| Matrix workspace | 1,769,472 |
| Activation buffers, including 56,832 bytes of KV state | 852,480 |
| Explicit live bytes | 5,567,264 |
| Projection scratch | 58,564 |
| **Tracked peak** | **5,625,828 (5.37 MiB)** |
| RDRAM map | 8,388,608 |

The logged ROM-payload read took 26,542,032 guest ticks and the measured weight copy took 4,115,125 ticks. Tracked memory excludes allocator overhead, RSPQ command storage, code, stack, and other runtime allocations. The KV figure is already included in activation buffers. This is not a full-model memory proof.

## Reproduction artifacts

| Artifact | SHA-256 |
| --- | --- |
| ROM tensor64-smol-layer10-captured-input-g64-2026-10-02.z64 | 14d001e1822821add703120ad2fd69251cfbc62f9ccbdb83f8e98f638ec00aee |
| Ares log ares-v148-smol-layer10-captured-input-g64-8m-2026-10-02.log | 7ba827575ee104ffc36dce5e1c5704b956779049e8fe0706d978b15428a2a8fc |
| Captured N64 layer-10 output | f248546042fe3c01db08fff3dd806b7a74725990726099c7a34db4ff9c2b3811 |
| Accuracy-comparison JSON | 28c4f550dc0219bca98158ce466774541e890b5929d6ff28d110b7ffd7ee1e23 |
| N64-input augmented validation pack | 379a8e46e3bf7cecd6a35df6177dd022d448725af90d593e2ccdb2705545c4df |
| Host-chain augmented validation pack | b1e2295176095a9f89958b96eb23b2d4e161c00e019e21a7039f76ac16f02f10 |

Validation packs and comparison data are in the NVM `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/` directory. The Ares probe process closed after its completion markers; the user's prompt-demo Ares process was left running.
