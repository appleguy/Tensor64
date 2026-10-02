# SmolLM2 layer-2 causal prefix probe on Ares — 2026-10-02

## Result

Ares v148 ran the pinned SmolLM2-135M-Instruct affine groupwise INT4 layer-2
block over the full 37-position fixture `In 1945 Japan`. Its input is the
37 × 576 FP32 activation matrix captured from the N64 layer-1 run, not a
host-generated substitute. The output was exported after the measured region
and contains 21,312 finite FP32 values.

For a same-input comparison, the host arithmetic oracle ran layer 2 from the
exact N64-produced layer-1 activations. Across all 37 positions, the N64 output
has maximum absolute difference **0.006226**, RMSE **0.0000610**, and zero
values over 0.01. At the final prompt position (36), the maximum absolute
difference is **0.000103**.

The separate host-chain comparison exposes inherited input sensitivity: host
layer 2 started from the N64 layer-1 activations differs from host layer 2
started from the host two-layer chain by at most **0.065125** (RMSE
**0.000606**), with two values over 0.01 at prefix position 25. Both occur in
channel 260 or 507:

| Prefix position / channel | Layer-1 host-path input difference | Host layer-2 output from N64 input | Host layer-2 output from host chain | Path difference | N64 layer-2 output from N64 input |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25 / 260 | 0.00005913 | -68.645309 | -68.632790 | 0.012520 | -68.646545 |
| 25 / 507 | 0.00077820 | 461.445129 | 461.380005 | 0.065125 | 461.451355 |

The N64-versus-host same-input errors at those coordinates are 0.001236 and
0.006226, respectively. Comparing the N64 layer-2 output to the host
three-layer chain gives a maximum of **0.071350** (RMSE **0.000639**), again
with the same two values over 0.01 at position 25. At the final target
position (36), the maximum absolute difference is **0.000974**. These pairwise
maxima/RMSEs are descriptive; subtracting them cannot isolate a layer's
contribution. Investigate the position-25 outliers before treating the entire
prefix as validated or advancing an accuracy claim.

A targeted GPT-6.1 Sol review at Low concluded that the data show small
same-input layer-2 implementation error plus numerical sensitivity to the
upstream input path, not a demonstrated correctness defect. The two input
deltas shown above do not establish per-channel amplification: layer 2 mixes
channels and positions. This remains a bounded emulator observation, not a
release-acceptance decision. The smallest useful follow-up is a host-only
higher-precision layer-2 replay from both exact input matrices, preserving the
packed weights and quantization boundaries; report signed differences at the
two coordinates, global max/RMSE, and target-position max. If the path
difference persists, it strengthens the input-sensitivity explanation; if it
changes materially, host arithmetic sensitivity also contributes.

## Ares timing and buffer accounting

The layer-2 instrumented stages totaled **979,814,165 guest ticks**, or
**20.903 guest-counter seconds** at 46.875 MHz. This is one layer, not
full-model prefill or generated-token latency. The accumulated counter includes
the pack read and matrix-code copy, but is not host elapsed time.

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
| Instrumented stages | 979,814,165 ticks (20.903 guest-counter s) |

The 56,832 KV-state bytes are included in FP32 activation accounting, not an
additional allocation. Tracked memory omits allocator overhead, RSPQ command
storage, code, stack, and other runtime allocations; it is not a full-model
memory proof. The ROM-filesystem probe does not model EverDrive X7 or
SummerCart64 transfer rates.

## Reproduction artifacts

- ROM: `tensor64-smol-layer2-captured-input-g64-2026-10-02.z64`
- Raw Ares log: `ares-v148-smol-layer2-captured-input-g64-8m-2026-10-02.log`
- N64 layer-1 input: `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/smol-layer1-output-from-n64-f32.bin`
- N64 layer-2 output and three-layer comparison JSON are in the same NVM `n64-layer-probe/` directory.
- ROM SHA-256: `63e4a6eb9f3dfe0d563ce1aa6d05b72357aa69d7177739017aec51435fb79211`
- Log SHA-256: `b27eb03084eca6911b4ae23d8704cbde0b878d78c2fd46926d8282db303b57d8`
- N64 output SHA-256: `01337364e1c32daea363caf830f25e2f96c8dc31002248953a15a05036b553fa`
- Three-layer comparison JSON SHA-256: `0f7ca6cd7166aecceeaa1f755b7e8324e768c1b2aa47c97420611c88cc96702a`
- Pinned checkpoint: `HuggingFaceTB/SmolLM2-135M-Instruct`, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.

The one-layer Ares runner started for this probe was closed after `DONE`; the
user-owned prompt-demo Ares process was left running. The latest system CPU
sample during the probe was below 26% busy.

## Next gate

The higher-precision host replay is complete; its methodology and findings
are in the [FP64 replay report](host-fp64-smol-layer2-input-sensitivity-2026-10-02.md).
Layers 3–5 have since run from captured N64 activations; see the
[layer-3 Ares report](ares-v148-smol-layer3-captured-input-g64-8m-2026-10-02.md)
and the [layer-4](ares-v148-smol-layer4-captured-input-g64-8m-2026-10-02.md)
and [layer-5](ares-v148-smol-layer5-captured-input-g64-8m-2026-10-02.md) Ares reports.
Continue with layer 6 while preserving same-input and chained-host
comparisons. Ultimately the N64 path still needs all 30 blocks, final RMSNorm,
tied-vocabulary logits, token selection, the official tokenizer/chat
template, an autoregressive loop, and end-to-end timing.
