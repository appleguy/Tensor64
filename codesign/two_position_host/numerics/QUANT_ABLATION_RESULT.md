# Same-history query, key and value quantization

For the captured QAT first-layer attention at prompt position 7, query, key
and value quantization were independently enabled on the **same post-RoPE
query and eight-position K/V history**. With attention evaluated in a common
float64 reference, key-only and value-only quantization each changed the
512-element attention output by about **0.0052 maximum**. Query-only
quantization changed it by **0.0000577 maximum**. The value-only change had
the larger mean effect.

| Enabled input quantization | Output vs unquantized, max absolute | Mean absolute |
| --- | ---: | ---: |
| Query | 0.00005769 | 0.00000278 |
| Key | 0.00518417 | 0.00036276 |
| Value | 0.00519844 | 0.00173129 |
| Query + key | 0.00516660 | 0.00036230 |
| Query + value | 0.00519843 | 0.00173138 |
| Key + value | 0.00519832 | 0.00182555 |
| Query + key + value | 0.00519831 | 0.00182537 |

The float64 reference uses C-style per-head Q13 query quantization and
per-head, per-position int8 K/V quantization, including float32 scales,
nearest-even rounding and float32 dequantization. For each of the eight
combinations, it computes float64 scores, softmax and weighted values. These
are controlled **quantize/dequantize counterfactuals**, not eight modes of the
C decoder. The baseline uses the original captured QAT inputs. It differs
from the actual captured QAT SDPA output by **6.1677e-7 max / 4.1450e-8
mean**, reflecting the different arithmetic and reduction path.

The actual archived C decoder was also given those same post-RoPE inputs. It
stored all eight K/V positions via its real KV store and executed its real
integer attention. An independent reference matched C byte-for-byte for K/V
codes and scales, query codes and scales, key dots, attention weight codes and
scales, value dots and attention output. The C output differs from the fully
quantized float64 control by **0.00003123 max / 0.00000323 mean**, and from
the unquantized float64 baseline by **0.00519984 max / 0.00182528 mean**.
The full C path additionally uses integer dot products, float32 scaling, its
deterministic exponential, and quantized attention weights.

Interactions were computed as **vector finite differences**, then summarized
by absolute magnitude. For example, the K–V interaction is
`out(K,V) - out(K) - out(V) + out(none)`. Their maximum / mean magnitudes are:

| Interaction | Max absolute | Mean absolute |
| --- | ---: | ---: |
| Query–key | 0.0000009115 | 0.0000000564 |
| Query–value | 0.0000002375 | 0.0000000218 |
| Key–value | 0.0000259013 | 0.0000031395 |
| Query–key–value | 0.0000000054 | 0.0000000005 |

The maxima in these tables may occur at different coordinates and are not
additive. The decomposition is specific to this input and reference
arithmetic. It does not claim full checkpoint/runtime parity or that the real
C and QAT histories were equal. It also does not include projection,
normalization, routing, later positions or output projection. The experiment
isolates quantization applied to the *QAT* history; it is not a replay of a
C-generated pre-quantization history.

The input vectors were saved from the prior full-prompt QAT forward; their
hashes, original capture receipt, checkpoint/export/architecture/prompt/bank
pins and source hashes are checked before use. The prior host replay and its
anchors were reverified. [The receipt](quant_ablation_result.json) records
all artifact hashes, component counts, metrics, compiler flags and versions.
The CPU-only run completed in 1.43 seconds under a 120-second process-group
watchdog; no run remains active. Original checkpoint, bank and assets were read
only. Private outputs are at
`/Volumes/NVM/Tensor64-Private/working/b-wza2-ablation-20261113-v2/`.

Fourteen focused unit tests passed, including signed rounding ties, grouping,
zero input, invalid shapes, and the factorial finite-difference identity.
[verify_quant_ablation.py](verify_quant_ablation.py) checks pins and C/reference
bytes and recomputes every variant, interaction and metric. Reproduce the run
with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/quant_ablation.py \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --prior /Volumes/NVM/Tensor64-Private/working/b-wza2-later-20261113-v2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 120
```

The next useful test is the same factorial analysis on a captured **C
pre-quantization** history at this and additional prompt positions, then
measure the downstream output projection and trajectory sensitivity. That
would test whether these magnitudes persist for actual runtime inputs.
