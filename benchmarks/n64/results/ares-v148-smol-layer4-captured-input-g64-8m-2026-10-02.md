# SmolLM2 layer-4 causal-prefix probe on Ares — 2026-10-02

## Result

Ares v148 ran layer 4 of the pinned `HuggingFaceTB/SmolLM2-135M-Instruct`
groupwise affine INT4 checkpoint for all 37 positions of the fixed chat prompt
`In 1945 Japan`. The input was the complete 37 × 576 FP32 activation matrix
captured from the N64 layer-3 run. The emulator emitted 444 activation chunks;
all 21,312 values were finite.

Against the host FP32 oracle using the **same captured input**, the N64 layer
output has max absolute error **0.0004499**, RMSE **0.00004869**, no values over
0.01, and target-position (p36) max error **0.0001747**. This is one
layer-level emulator comparison, not full-model inference or a physical
console result.

The separate host input-path comparison remains visible at prefix position
25. Host layer 4 from the captured N64 layer-3 activation versus host layer 4
from the host-chain layer-3 activation has max error **0.071289**, RMSE
**0.0007959**, and two values over 0.01 at p25/c260 and p25/c507. Its target-
position max is **0.001478**. Comparing N64 layer 4 with the host chain through
layer 4 gives max error **0.071289** (RMSE **0.0007958**) and a p36 max of
**0.001454**. These metrics do not establish per-channel amplification, and
pairwise maxima/RMSE values must not be subtracted to assign per-layer error.

## Ares timing and buffer accounting

The instrumented stages totaled **979,939,530 guest ticks**, or **20.90538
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
| Instrumented stages | 979,939,530 ticks (20.90538 guest-counter s) |

The measured stages include 26,542,032 ticks to read the pack and 4,115,125
ticks to copy the matrix codes. The 56,832 KV-state bytes are included in the
FP32 activation accounting, not an additional allocation. Tracked memory omits
allocator overhead, RSPQ command storage, stack, code, and other runtime
allocations.

## Reproduction artifacts

- ROM: `tensor64-smol-layer4-captured-input-g64-2026-10-02.z64`
- Raw Ares log: `ares-v148-smol-layer4-captured-input-g64-8m-2026-10-02.log`
- ROM SHA-256: `40e7ab9480b669c0156aa93b64c461031bb0d7c52c16a7affaa10c0efd026b8a`
- Log SHA-256: `ebf75a1561c5a4b8d4f28ed7b6aa1b5c12a1819c0b351cfd5d820b1c14dd199f`
- Captured N64 layer-4 output SHA-256: `77646de7aaed86b14798ce1b571bbd59ac98a0ab99e0f3a8722bb8ad23c432dd`
- Accuracy-comparison JSON SHA-256: `e5149395804dfbf9ea15e2f03d3259248345680ebf782cf2eebf02e50dabb2ee`
- Augmented validation pack SHA-256: `8649b73e5475abaf70d5452c9479edc82ec03e41f6b749c818476b327b5e4237`
- The exact N64 layer-3 input, host-chain input, host references, captured
  output, and comparison JSON are under the NVM
  `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/`
  directory.

The temporary layer-4 Ares process was closed after `T64BENCH,DONE`; the
user-owned prompt-demo Ares process was left running. Machine-wide CPU remained
well below the 70% ceiling during the probe.

## Next gate

Layer 5 has since run from the captured N64 layer-4 activation; see the
[layer-5 Ares report](ares-v148-smol-layer5-captured-input-g64-8m-2026-10-02.md).
Continue with layer 6 using the captured N64 layer-5 activation and an
independent host-chain activation. Preserve same-input and host-chain
comparisons. After the block path reaches the final layer, the remaining
end-to-end work still includes final RMSNorm, tied vocabulary projection,
token choice, the official tokenizer/chat template, an autoregressive loop,
and weight-movement accounting.
