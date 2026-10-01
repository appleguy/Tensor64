# Native arm64 C dense-GQA replay comparison

**Date:** 2026-10-01

**Purpose:** compare the production C decoder math on native macOS/arm64 with the existing NumPy reference and Ares v148 trace. This is a numerical diagnostic, not a timing result or a selected math contract.

## Setup

The harness reuses `model_decoder.c` and `model_residency.c` with a small native host shim. It loads the same dense-GQA seed-42 INT8 pack (SHA-256 `d4c4d1724b521b4d7686201404e4d888555dadebc6bd8ab0977b3578d58a0b3b`), uses explicit big-endian FP32 pack decoding, and replays the prompt IDs `[41, 78, 4362, 1405]` plus the frozen generated-token prefix through positions 0–56. Each prediction is recorded, but generated tokens are not fed back; this keeps all three builds on identical inputs. The native environment reports round-to-nearest, `FPCR=0`, and flush-to-zero disabled.

Three `-O2` builds were compared:

| Variant | Floating-point options | FMA instructions in inspected decoder assembly |
|---|---|---:|
| `strict-no-contract` | `-fno-fast-math -ffp-contract=off` | 0 |
| `strict-contract` | `-fno-fast-math -ffp-contract=on` | 55 |
| `target-fast-no-contract` | `-ffast-math -ftrapping-math -fno-associative-math -ffp-contract=off` | 0 |

The last option set is exploratory. Clang warns that `-ffp-contract=off` overrides part of `-ffast-math`, and that `-INFINITY` is undefined under those fast-math assumptions; it is not a recommended production build configuration.

## Results

All three builds produced the same 14,592 ordered trace events and 1,460,739 values as Ares and NumPy over positions 0–56. Each reported 54/54 matching next-token IDs against the frozen reference prefix. Because predictions are not fed back, this verifies the prefix replay and does not establish free-running generation parity.

All 357,504 dynamic-INT8 activation codes match Ares exactly in every build. Against NumPy, each build differs in 130 codes across 11 projection events, all at position 56. The first is layer-4 FFN gate input 107, where the scaled values lie on opposite sides of −62.5 and round to −62 versus −63. The code agreement with Ares does not imply FP32 parity.

| C build | First observed C/Ares FP32 difference | Interpretation |
|---|---|---|
| `strict-no-contract` | Position 0, layer 0, `ffn_product[28]`; one ULP | Inputs to the traced SwiGLU boundary and earlier attention trace values match; the completed trace does not split the `expf`/sigmoid/SiLU operations. |
| `target-fast-no-contract` | Same `ffn_product[28]` difference | Same first divergence as the no-contraction strict build on this fixture. |
| `strict-contract` | Position 0, layer 0, `attention.scores.head1[0]`; one ULP | The contracted result matches NumPy's value where Ares has the adjacent FP32 value. This implicates contraction as a sufficient way to reproduce that host-side value, but does not prove NumPy used FMA or identify the N64 instruction sequence. |

The whole-trace comparisons still contain many later FP32 differences. Therefore these first-difference observations localize divergence but do not establish a complete numerical explanation or resolve the dense full-logit failure. The position-0 p0 host-only FFN substep traces are also preserved in [`native-c-dense-gqa-ffn-substep-p0-seed42-2026-10-01/`](native-c-dense-gqa-ffn-substep-p0-seed42-2026-10-01/). A corresponding complete Ares p0 substep capture is not available: the attempted Ares runs were interrupted before a `DONE` marker, so their temporary logs and ROMs were discarded.

## Reproduction and artifacts

Run the full fixed-prefix native C comparison on native macOS/arm64:

```sh
./.venv/bin/python benchmarks/n64/run_native_model_c_trace.py
```

The script builds the three variants, captures compressed trace logs, records compiler/FP-environment and assembly details, and writes comparisons against the reference and Ares. The completed full comparison is in [`native-c-dense-gqa-trace-0-56-seed42-2026-10-01/`](native-c-dense-gqa-trace-0-56-seed42-2026-10-01/). The runner is [`run_native_model_c_trace.py`](../run_native_model_c_trace.py); its host compatibility layer is in [`host/`](../host/).

The bounded host-only p0 scalar trace was produced with:

```sh
./.venv/bin/python benchmarks/n64/run_native_model_c_trace.py \
  --substep-only --trace-end 0 --skip-numpy --skip-ares \
  --output-dir benchmarks/n64/results/native-c-dense-gqa-ffn-substep-p0-seed42-2026-10-01
```

## Next discriminating step

Build and run a trace-only Ares ROM for position 0 with the same gate/up and `expf` → denominator → sigmoid → SiLU → product markers. Confirm the Ares log reaches `DONE`, then compare its FP32 marker bits directly with the preserved host p0 traces. This will tell whether the first difference is already in `expf` for identical inputs or appears later in the scalar arithmetic. Until that bounded capture is complete, treat the `ffn_product` divergence as localized only to the instrumented substep chain. Do not change the numerical contract or infer physical N64 performance from these results.
