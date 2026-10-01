# Dense-GQA host/Ares numerical trace, positions 0–56

**Date:** 2026-10-01
**Purpose:** localize the selected full-logit discrepancy between the NumPy pack reference and the N64 C decoder. This is a diagnostic trace, not a timed run or a canonical floating-point contract.

## Setup and trace integrity

- Native macOS/arm64 host; Ares v148; 4 MiB RDRAM, no Expansion Pak.
- libdragon `e356bf3`, GCC 16.2.0, frozen dense-GQA seed-42 INT8 v2 pack (2,003,024 B; 56 tensors).
- Model pack SHA-256: `d4c4d1724b521b4d7686201404e4d888555dadebc6bd8ab0977b3578d58a0b3b`.
- Prompt text `In 1945 Japan`, fixed token IDs `[41, 78, 4362, 1405]`; 100 greedy output tokens.
- Target route: CPU INT8 non-readout projections and direct compact-INT8 RSP readout. Numeric tracing is enabled only for decoder positions 0–56. The capture is excluded from performance comparisons.
- Host and target traces each contain 14,592 events and 1,460,739 scalar values over positions 0–56. The event order matches exactly, with no missing events or values. The target log contains the DONE marker, 100 decode-token records, and no Ares warnings.
- The traced target IDs match the 100 IDs from the original host reference. The two host-only sensitivity variants below also match the same target IDs 100/100.

## First observed differences

In the original NumPy reference comparison, Q and K traces match before the first bit-level difference: position 0, layer 0, `attention.scores.head1`. That one-value score differs by `2.9802322387695312e-08` (`0.21683436632156372` host versus `0.21683433651924133` target). The magnitude and location are consistent with a difference in FP32 reduction/rounding, but do not prove its cause.

No activation quantization-code mismatch is observed through position 55. The first is at target trace position 56 (the report's generated output ordinal 53), layer 4, FFN gate projection input index 107:

| Quantity | Host NumPy | N64 C target |
|---|---:|---:|
| FP32 projection input | −1.2839022874832153 | −1.283902883529663 |
| Dynamic scale | 0.020542439073324203 | 0.020542440935969353 |
| Input divided by scale | −62.49999237060547 | −62.50001525878906 |
| Quantized code | −62 | −63 |

This is a near-half quantization boundary. It demonstrates that a small FP32 difference can change a dynamic-INT8 code on this trajectory; it does not establish that this single crossing causes the later full-logit error.

## Host-only sensitivity runs

The variants change only the host reference's reduction order; the same captured N64 trace is the comparison target.

| Host mode | First FP32 trace mismatch | First activation-code mismatch |
|---|---|---|
| NumPy attention and RMSNorm reductions | position 0, layer 0 `attention.scores.head1`, max error 2.98e-8 | position 56, layer 4 FFN gate, input 107: −62 vs −63 |
| Sequential scalar attention reductions | position 0 `ffn_input`, max error 2.38e-7 | still position 56, layer 4 FFN gate, input 107: −62 vs −63 |
| Sequential scalar attention and RMSNorm reductions | position 0 `ffn_product`, max error 1.49e-8 | position 24, layer 6 readout embedding, input 49: 0 vs 1 around +0.5 |

These sensitivity changes move the first observed mismatch rather than establish a canonical path. All three host runs still generate the same 100 IDs as the target. The scalar variants are diagnostic experiments, not fixes or evidence that one reduction order is the desired reference.

## Gate interpretation and next experiment

Keep three results separate:

1. **Execution and token parity:** passes for this fixed prompt and 100-token trajectory.
2. **Full-logit parity:** fails the carried-forward provisional `1e-5` maximum-absolute-error criterion; the selected dense vectors previously reached `0.067192078` error at intermediate outputs despite exact greedy IDs.
3. **Canonical numerical parity:** unresolved. The project has not yet designated whether its primary comparison should follow the NumPy implementation, the compiled C decoder, or an explicit operation-by-operation math contract.

A focused GPT-6.1 Sol Medium review recommends describing this as “numerical-path divergence, with the first observed dynamic-INT8 code divergence at a near-half quantization boundary.” Do not relax the tolerance after observing the discrepancy. Astra is not needed for this bounded finding.

The next discriminating experiment is a **native arm64 host harness for the same C decoder math**, using the frozen pack and fixed input-token prefix. Make the math choices explicit: FP32 intermediate stores, activation rounding, reduction order, compiler contraction, and math functions. Compare three paths—NumPy host, native host C, and Ares C—at the first divergent intermediates and quantization codes. If native C agrees with Ares, the current gap is primarily NumPy-versus-C behavior; if it does not, investigate MIPS compiler/runtime versus arm64-host differences. Neither outcome alone selects the production math contract.

## Artifacts and hashes

| Artifact | SHA-256 |
|---|---|
| [Ares v148 target log, gzip](ares-v148-native-macos-arm64-model-decoder-dense-gqa-numeric-trace-0-56-seed42-3word-4m-2026-10-01.log.gz) | `1716a06128adc2c129710a8e17a9f1d44d44cb28ed51dbe73f21dbf4ffc35aef` |
| [NumPy host trace, gzip](tensor64-model-decoder-host-reference-dense-seed42-3word-numeric-trace-0-56-2026-10-01.json.gz) | `0d8e06720421204060e990a689faa9f54d0af80ff37dcfe5ced4403afd924076` |
| [Scalar-attention host trace, gzip](tensor64-model-decoder-host-reference-dense-seed42-3word-scalar-attention-trace-0-56-2026-10-01.json.gz) | `71d10d374b99705328ba04bfc23484df90b7bc42428b65ba58037af748bebe9d` |
| [Scalar-attention + scalar-RMSNorm host trace, gzip](tensor64-model-decoder-host-reference-dense-seed42-3word-scalar-fp32-trace-0-56-2026-10-01.json.gz) | `f3a768bd1bcfdee5fbfa6655cbbee934a94027ace8bf215a806fe5dd2b5c0ce7` |
| [Numeric-trace ROM](tensor64-bench-model-decoder-dense-gqa-numeric-trace-0-56-seed42-3word-2026-10-01.z64) | `21f0424946dbe4610988c05bf91f5b53626d045030bd75245bd1ee1363452b6f` |
| [NumPy comparison JSON](tensor64-model-decoder-dense-gqa-numeric-trace-comparison-0-56-2026-10-01.json) | `0f41ad6b073217bb8c14c16dcbf4abb6481e8ea9e714614199be4df8de48a0fd` |
| [Scalar-attention comparison JSON](tensor64-model-decoder-dense-gqa-scalar-attention-trace-comparison-0-56-2026-10-01.json) | `535fc6684ff32b00bae26b3418deae8ad4bf8c3ee4e69a1d09eac4e8a8d1771d` |
| [Scalar-FP32 comparison JSON](tensor64-model-decoder-dense-gqa-scalar-fp32-trace-comparison-0-56-2026-10-01.json) | `8b736db367a9bde17f4108749e822c07e485d9da091afc483f7993582e44416d` |

## Reproduction

From the repository root, with native libdragon installed and `N64_INST` set:

```sh
make -C benchmarks/n64 clean
make -C benchmarks/n64 \
  MODEL_WEIGHTS_FILE=results/tensor64-model-dense-seed0042-int8-pack-v2-2026-10-01.bin \
  MODEL_NUMERIC_TRACE=1 \
  MODEL_NUMERIC_TRACE_POSITION_START=0 \
  MODEL_NUMERIC_TRACE_POSITION_END=56 \
  MODEL_RSP=1 MODEL_RSP_STAGED_NON_READOUT=0 MODEL_RSP_DIRECT_READOUT=1 \
  MODEL_PROFILE=0
```

The host reference command for the NumPy trace is:

```sh
.venv/bin/python experiments/miniature/n64_decode_reference.py \
  --pack benchmarks/n64/results/tensor64-model-dense-seed0042-int8-pack-v2-2026-10-01.bin \
  --prompt-ids 41 78 4362 1405 \
  --max-new-tokens 100 \
  --trace-positions $(seq 0 56) \
  --output benchmarks/n64/results/tensor64-model-decoder-host-reference-dense-seed42-3word-numeric-trace-0-56-2026-10-01.json
```

For the two sensitivity references, add `--scalar-attention-reductions`, and for the scalar-FP32 variant also add `--scalar-rms-norm`. Run the resulting ROM with Ares v148 and a 4 MiB RDRAM map, then compare a reference and target log (plain or gzip-compressed):

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  benchmarks/n64/results/tensor64-bench-model-decoder-dense-gqa-numeric-trace-0-56-seed42-3word-2026-10-01.z64 \
  > /tmp/tensor64-dense-numeric-trace.log 2>&1
.venv/bin/python benchmarks/n64/compare_model_numeric_trace.py \
  --host benchmarks/n64/results/tensor64-model-decoder-host-reference-dense-seed42-3word-numeric-trace-0-56-2026-10-01.json.gz \
  --target-log /tmp/tensor64-dense-numeric-trace.log \
  --output /tmp/tensor64-dense-numeric-trace-comparison.json
```

The trace build's log is intentionally enormous. The committed compressed logs and references are sufficient to repeat the comparison without retaining the uncompressed copies.
