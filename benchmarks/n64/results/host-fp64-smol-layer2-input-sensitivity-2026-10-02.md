# FP64 host replay of the SmolLM2 layer-2 input paths — 2026-10-02

## Result

The layer-2 block was replayed on the host in FP64 from the two exact FP32
input matrices used by the previous Ares and host-chain runs. Both pack files
were checked for identical layer geometry, INT4 codes, affine scales and
biases, and RMSNorm weights. The output remains a diagnostic reference for the
pinned groupwise INT4 model, not an unquantized-model reference.

The N64-input versus host-chain-input discrepancy persists in the FP64 replay.
The signed differences are `N64-input path - host-chain input path`:

| Comparison | p25/c260 | p25/c507 | Full-prefix max | RMSE | p36 max |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 host replay | -0.012520 | +0.065125 | 0.065125 | 0.0006055 | 0.0009440 |
| FP64 host replay | -0.013364 | +0.069625 | 0.069625 | 0.0006303 | 0.001022 |

The higher-precision replay modestly increases the path difference. FP64
versus FP32 host output differs by at most 0.004455 (RMSE 0.0001717) for the
N64 input and 0.0008589 (RMSE 0.00005677) for the host-chain input. Against
the same N64 input, N64 layer 2 versus the FP64 host result has max error
0.004455, RMSE 0.0001709, and a p36 max of 0.0001481. The existing FP32
same-input N64 comparison remains the separate result in the [Ares layer-2
report](ares-v148-smol-layer2-captured-input-g64-8m-2026-10-02.md).

This supports the conclusion that the p25 difference survives a higher-
precision host evaluation. It does not identify a cause or establish that the
two displayed input channels cause output amplification: attention and linear
projections mix positions and channels. Do not subtract max/RMSE values across
comparisons.

## Precision contract and limits

The replay promotes the exact FP32 inputs and stored FP32 affine values to
FP64, preserves the packed INT4 weights, and retains the same seven
per-vector symmetric INT16 quantization boundaries with max-absolute scaling
and ties-to-even rounding. It recomputes activation scales and INT16 codes in
FP64, so those codes can differ from the FP32/N64 path. The attention and
projection reductions also use NumPy vectorized reductions/matrix products,
not the FP32 oracle's serial accumulation. This is therefore a higher-
precision host replay with the same quantization locations, not an experiment
that freezes every quantized intermediate and isolates FP32 rounding alone.

GPT-6.1 Sol at Low found no input or packed-weight substitution in the
implementation and endorsed the cautious interpretation above. No higher
reasoning or Astra review is indicated for this diagnostic.

## Reproduction and artifacts

Run from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python3 benchmarks/n64/reference_smol_layer_precision.py \
  --n64-input-pack eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/smol-layer2-from-n64-base.bin \
  --hostchain-input-pack eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/smol-layer2-from-hostchain-base.bin \
  --n64-layer2-output eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/smol-layer2-output-from-n64-f32.bin \
  --fp32-host-from-n64 eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/smol-layer2-output-host-from-n64-f32.bin \
  --fp32-host-from-hostchain eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/smol-layer2-output-host-from-hostchain-f32.bin \
  --output-dir eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/precision-replay
```

The JSON manifest is `eval_outputs/open_checkpoints/evaluations/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/n64-layer-probe/precision-replay/smol-layer2-fp64-host-replay.json` (SHA-256 `ea1efaf3d6ff952b1fd76e31bc6364a5ef86b144df628b6e5d2964b1aa7f527e`). The two FP64 activation matrices are saved beside it on NVM.

## Next gate

Layer 3 has now run from the captured N64 layer-2 output; see the [layer-3
Ares report](ares-v148-smol-layer3-captured-input-g64-8m-2026-10-02.md).
Layers 4 and 5 have since been measured with the same N64-input versus
host-chain comparison; see their [layer-4](ares-v148-smol-layer4-captured-input-g64-8m-2026-10-02.md)
and [layer-5](ares-v148-smol-layer5-captured-input-g64-8m-2026-10-02.md) reports.
Continue with layer 6.
