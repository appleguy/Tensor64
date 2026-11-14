# First-token value, KV and attention investigation

At token 0 and decoder step 0, the dominant contributor to the earlier
**0.0189566538 max / 0.0037388720 mean** C-versus-checkpoint-QAT projected
attention difference is the C path's value KV int8 quantization, for this
captured input. A controlled intervention replaces the stored/attention values
with the same C value projection before KV quantization, while keeping the
same integer output projection: the output changes by **0.0190899372 max /
0.0037597607 mean**. The unquantized-value intervention leaves a **0.0009674132
max / 0.0002208509 mean** difference against the saved QAT output. These are
counterfactual measurements; maxima need not occur at the same coordinate,
and contributions are not an additive decomposition.

The input is the saved first-token C normalized vector, with the saved C
query and key projections and a reset state at position zero. The probe calls
the actual archived host decoder's private `gemv_with_quant`, `rope`,
`store_kv`, `attention`, and `linear` functions and CPU backend. Its value and
projected attention outputs both reproduce the earlier full decoder trace
byte-for-byte. Export files, checkpoint/export binding, reconstructed full
weights, architecture and the earlier trace receipt were checked before the run.

An independent NumPy reconstruction decodes the exported V and O INT4/Q15
matrices, preserves Q13 activation rounding and group sums, signed per-tile
floor and integer Q6 accumulation, and reconstructs per-head KV int8 codes,
scales, singleton attention weight codes, value dot products and float32
outputs. All **19 captured component arrays** match C byte-for-byte, including
both projection activation codes, scales, Q6 accumulators and outputs, KV
codes and scales, and attention intermediate values. The two query groups
repeat each of the two 64-element value heads four times. The singleton model
is specific to position zero: finite scores give a softmax weight of one.

| Comparison | Max absolute | Mean absolute |
| --- | ---: | ---: |
| C value vs saved QAT value | 0.0002143886 | 0.0000639768 |
| C integer vs float value GEMV, identical normalized input | 0.0002143811 | 0.0000639726 |
| KV int8 dequantized value vs original C value | 0.0026952624 | 0.0012313321 |
| C attention vs simple KV dequantization | 0.0000000298 | 0.00000000084 |
| C output: KV/attention vs original values, same integer O | 0.0190899372 | 0.0037597607 |
| C integer vs float O, identical quantized attention | 0.0003404617 | 0.0000645019 |
| Original C vs saved QAT projected attention | 0.0189566538 | 0.0037388720 |

The first large change is already present at KV rounding, before the final
attention scaling. Float GEMV controls use the same dequantized exported
weights and inputs with a CPU PyTorch single-vector operation. Expected
arithmetic differences include C activation Q13 quantization, Q15-scaled
integer GEMV and floor per tile, KV int8 rounding, attention weight
quantization, and float operation/reduction order. The float controls are not
the original full-prompt QAT operation.

The result does not establish parity, full-trajectory behavior, or a bound for
other tokens, histories or weights. No later-position softmax/history behavior
was exercised. Although the earlier trace receipt, metrics, initial routes and
host anchors are verified, its raw intermediates were not individually hashed
at original capture; this run records their hashes after that verification.
The checked-in [receipt](value_attention_result.json) records source, input,
weight, section, checkpoint and export pins, compiler flags and software
versions. Private intermediate vectors and the complete receipt are under
`/Volumes/NVM/Tensor64-Private/working/b-wza2-value-20261113-v3/`. The
successful CPU run exited zero under a 120-second process-group watchdog;
no run remains active. Checkpoint and exported assets were read only.

The seven tests in [test_value_attention_reference.py](test_value_attention_reference.py)
and [test_query_reference.py](test_query_reference.py) cover head mapping,
zero/floor behavior, signed nearest-even ties, INT4 layout, negative floor and
invalid inputs. [verify_value_attention.py](verify_value_attention.py) checks
the recorded source/input pins, byte comparisons, trace anchors and metrics.

Reproduce with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/compare_value_attention.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --trace /Volumes/NVM/Tensor64-Private/working/b-wza2-trace-first-20261113-v4 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 120
```

Next, instrument a later prompt position using the actual preceding KV
history and matched input, and compare softmax and accumulated value dots
before output projection. That would test whether the same KV effect persists
when attention has multiple positions, without assuming a matched trajectory.
