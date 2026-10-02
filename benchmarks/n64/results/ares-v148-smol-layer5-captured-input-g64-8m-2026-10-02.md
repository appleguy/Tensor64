# SmolLM2 layer-5 causal-prefix probe on Ares — 2026-10-02

## Result

Ares v148 ran layer 5 of the pinned `HuggingFaceTB/SmolLM2-135M-Instruct`
groupwise affine INT4 checkpoint for all 37 positions of the fixed chat prompt
`In 1945 Japan`. The input was the complete 37 × 576 FP32 activation matrix
captured from the N64 layer-4 run. The emulator emitted 444 activation chunks;
all 21,312 values were finite.

Against the host FP32 oracle using the **same captured input**, the N64 layer
output has max absolute error **0.0005183**, RMSE **0.00005601**, no values over
0.01, and target-position (p36) max error **0.0003673**. This is one
layer-level emulator comparison, not full-model inference or a physical
console result.

The separate host input-path comparison remains visible at prefix position
25. Host layer 5 from the captured N64 layer-4 activation versus host layer 5
from the host-chain layer-4 activation has max error **0.071167**, RMSE
**0.0008572**, and two values over 0.01 at p25/c260 and p25/c507. The signed
path differences there are -0.013245 and +0.071167. Its target-position max is
**0.001744**. Comparing N64 layer 5 with the host chain through layer 5 gives
max error **0.071106** (RMSE **0.0008572**) and a p36 max of **0.001760**.
These metrics do not establish per-channel amplification, and pairwise
maxima/RMSE values must not be subtracted to assign per-layer error.

## Ares timing and buffer accounting

The instrumented stages totaled **980,030,595 guest ticks**, or **20.90732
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
| Instrumented stages | 980,030,595 ticks (20.90732 guest-counter s) |

The measured stages include 26,542,032 ticks to read the pack and 4,115,125
ticks to copy the matrix codes. The 56,832 KV-state bytes are included in the
FP32 activation accounting, not an additional allocation. Tracked memory omits
allocator overhead, RSPQ command storage, stack, code, and other runtime
allocations.

## Reproduction artifacts

- ROM: `tensor64-smol-layer5-captured-input-g64-2026-10-02.z64`
- Raw Ares log: `ares-v148-smol-layer5-captured-input-g64-8m-2026-10-02.log`
- ROM SHA-256: `222a1389669b190c8e3db7b6f2cc8bf71503c7c321d99c042cd94090f95212c4`
- Log SHA-256: `80d1a4b5f2974d9ce1acd2a14faaf52cb97d998aea993e2c4b8e72ecec9ef182`
- Captured N64 layer-5 output SHA-256: `ff7bcc44768e2eea40854bf87cbc0623d6129bfa89ad5601dc368829bad6c0e4`
- Accuracy-comparison JSON SHA-256: `c15658291b2e995af9e1cb3aed714e278977259378807b67865f15aada0f92e9`
- Augmented validation pack SHA-256: `dcdfca83d00cf76095f19c60701945f9fd93101f3eb7d7e8a47284e99254255e`
- The exact N64 layer-4 input, host-chain input, host references, captured
  output, and comparison JSON are under the NVM
  `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/`
  directory.

The temporary layer-5 Ares process was closed after `T64BENCH,DONE`; the
user-owned prompt-demo Ares process was left running. Machine-wide CPU remained
well below the 70% ceiling during the probe.

## Next gate

Continue with layer 6 using the captured N64 layer-5 activation and an
independent host-chain activation. Preserve same-input and host-chain
comparisons. After the block path reaches the final layer, the remaining
end-to-end work still includes final RMSNorm, tied vocabulary projection,
token choice, the official tokenizer/chat template, an autoregressive loop,
and weight-movement accounting.
