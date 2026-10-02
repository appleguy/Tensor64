# SmolLM2 layer-3 causal-prefix probe on Ares — 2026-10-02

## Result

Ares v148 ran layer 3 of the pinned `HuggingFaceTB/SmolLM2-135M-Instruct`
groupwise affine INT4 checkpoint for all 37 positions of the fixed chat prompt
`In 1945 Japan`. The input was the complete 37 × 576 FP32 activation matrix
captured from the N64 layer-2 run. The emulator emitted 444 activation chunks,
all 21,312 values were finite, and the recovered output hash is recorded
below.

Against the host FP32 oracle using the **same captured input**, the N64 layer
output has max absolute error **0.0003921**, RMSE **0.00004946**, no values over
0.01, and target-position (p36) max error **0.0001089**. This is one
layer-level emulator comparison, not full-model inference or a physical
console result.

The separate host input-path comparison remains visible at prefix position
25. Host layer 3 from the captured N64 layer-2 activation versus host layer 3
from the host-chain layer-2 activation has max error **0.071381**, RMSE
**0.0007144**, and two values over 0.01 at p25/c260 and p25/c507. Its target-
position max is **0.001198**. Comparing N64 layer 3 with the host three-layer
chain gives max error **0.071289** (RMSE **0.0007140**) and a p36 max of
**0.001192**. The p25 differences do not establish amplification by those
individual input channels, and pairwise maxima/RMSE values must not be
subtracted to assign per-layer error.

The layer-2 higher-precision replay also shows that the input-path difference
persists when host arithmetic is evaluated in FP64. That supports investigating
upstream numerical sensitivity, but does not identify a mechanism or an
acceptance tolerance.

## Ares timing and buffer accounting

The instrumented stages totaled **979,798,161 guest ticks**, or **20.90236
guest-counter seconds** at 46.875 MHz. This is an accumulated stage counter,
not host elapsed time; the probes omit some surrounding validation,
allocation, and logging work. The ROM-backed validation pack includes the
layer weights, references, and captured input; its timing is not cartridge
streaming performance.

| Counter / buffer | Value |
| --- | ---: |
| Sequence length / hidden width | 37 / 576 |
| Validation pack bytes | 2,934,656 |
| Matrix bytes | 1,769,472 |
| FP32 activation bytes | 852,480 |
| KV-state bytes | 56,832 |
| Explicit live bytes | 5,567,264 |
| Projection scratch | 58,564 |
| Tracked peak | 5,625,828 bytes (5.37 MiB) |
| RDRAM map | 8,388,608 bytes (8 MiB Expansion Pak) |
| Instrumented stages | 979,798,161 ticks (20.90236 guest-counter s) |

The measured stages include 26,542,032 ticks to read the pack and 4,115,125
ticks to copy the matrix codes. The 56,832 KV-state bytes are included in FP32
activation accounting, not an additional allocation. Tracked memory omits
allocator overhead, RSPQ command storage, stack, code, and other runtime
allocations.

## Reproduction artifacts

- ROM: `tensor64-smol-layer3-captured-input-g64-2026-10-02.z64`
- Raw Ares log: `ares-v148-smol-layer3-captured-input-g64-8m-2026-10-02.log`
- ROM SHA-256: `99160910cf5bfb615451d7542d5f069c49da4fc3c8a6821ef9852cace119455e`
- Log SHA-256: `70909a4b07005a05c96b45a25bbcc142531d7779f0be106bc03296324ecdd512`
- Captured N64 layer-3 output SHA-256: `3b5d27fcaa524e6cd0a4be786e2a1f2e388c4e10468ea9f5c0c86e7b24bd6274`
- Accuracy-comparison JSON SHA-256: `6af6ba6f0c726e2c13821b76c3bb45f37c09a05e8a886d9099e528b6c8494977`
- Augmented validation pack SHA-256: `e3da3e262204ded7b5c0824073c74a58a14d46e42aca8ffebdf48c1d22d2ef71`
- The exact N64 layer-2 input, host-chain input, host references, captured output, and JSON are under the NVM `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/` directory.

The temporary layer-3 Ares process was closed after `T64BENCH,DONE`; the
user-owned prompt-demo Ares process was left running. System CPU remained well
below the 70% ceiling during the probe.

## Next gate

Layers 4 and 5 have since run from captured N64 activations; see the
[layer-4 Ares report](ares-v148-smol-layer4-captured-input-g64-8m-2026-10-02.md)
and [layer-5 Ares report](ares-v148-smol-layer5-captured-input-g64-8m-2026-10-02.md).
Continue with layer 6 while preserving same-input and host-chain comparisons.
After the block path reaches the final layer, the remaining end-to-end work
still includes final RMSNorm, tied vocabulary projection, token choice, the
official tokenizer/chat template, an autoregressive loop, and weight-movement
accounting.
