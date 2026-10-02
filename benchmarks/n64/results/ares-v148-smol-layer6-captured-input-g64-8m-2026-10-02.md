# SmolLM2 layer-6 causal-prefix probe on Ares — 2026-10-02

## Result

Ares v148 ran layer 6 of the pinned `HuggingFaceTB/SmolLM2-135M-Instruct`
groupwise affine INT4 checkpoint for all 37 positions of the fixed chat prompt
`In 1945 Japan`. The input was the complete 37 × 576 FP32 activation matrix
captured from the N64 layer-5 run. The emulator emitted 444 activation chunks;
all 21,312 values were finite.

Against the host FP32 oracle using the **same captured input**, the N64 layer
output has max absolute error **0.0004770**, RMSE **0.00007987**, no values over
0.01, and target-position (p36) max error **0.0001509**. This is one
layer-level emulator comparison, not full-model inference or a physical
console result.

The separate host input-path comparison remains visible at prefix position
25. Host layer 6 from the captured N64 layer-5 activation versus host layer 6
from the host-chain layer-5 activation has max error **0.069489**, RMSE
**0.0009326**, and two values over 0.01 at p25/c260 and p25/c507. The signed
path differences there are -0.012695 and +0.069489. Its target-position max is
**0.002354**. Comparing N64 layer 6 with the host chain through layer 6 gives
max error **0.069489** (RMSE **0.0009321**) and a p36 max of **0.002313**.
These metrics do not establish per-channel amplification, and pairwise
maxima/RMSE values must not be subtracted to assign per-layer error.

## Ares timing and buffer accounting

The instrumented stages totaled **979,936,885 guest ticks**, or **20.90532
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
| Instrumented stages | 979,936,885 ticks (20.90532 guest-counter s) |

The measured stages include 26,542,032 ticks to read the pack and 4,115,125
ticks to copy the matrix codes. The 56,832 KV-state bytes are included in FP32
activation accounting, not an additional allocation. Tracked memory omits
allocator overhead, RSPQ command storage, stack, code, and other runtime
allocations.

## Reproduction artifacts

- ROM: `tensor64-smol-layer6-captured-input-g64-2026-10-02.z64`
- Raw Ares log: `ares-v148-smol-layer6-captured-input-g64-8m-2026-10-02.log`
- ROM SHA-256: `2cc15bdbff6fcec5e1724cd413a615102e17f8dafb8c78f52541617df7d0126b`
- Log SHA-256: `f236db62931aee023ee7297bd6cc236ddd658dae9b8a4958d69af2c7f3ae0498`
- Captured N64 layer-6 output SHA-256: `866cd4166ee1a64f6b44eebc1a4bf32f3283abeea9abed9d4f2c345284d2b357`
- Accuracy-comparison JSON SHA-256: `eec98097cdf53ee97327da2db41cfdb12793195ce0c05959cc6432857e27b974`
- Augmented validation pack SHA-256: `8ca18cd2bef5a78cc65c74aa0792a28c70b5c4d2edef1906a45016a45dc6c3e2`
- The exact N64 layer-5 input, host-chain input, host references, captured
  output, and comparison JSON are under the NVM
  `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/`
  directory.

The temporary layer-6 Ares process was closed after `T64BENCH,DONE`; the
user-owned prompt-demo Ares process was left running. Machine-wide CPU remained
well below the 70% ceiling during the probe.

## Next gate

Continue with layer 7 using the captured N64 layer-6 activation and an
independent host-chain activation. Preserve same-input and host-chain
comparisons. After the block path reaches the final layer, the remaining
end-to-end work still includes final RMSNorm, tied vocabulary projection,
token choice, the official tokenizer/chat template, an autoregressive loop,
and weight-movement accounting.
