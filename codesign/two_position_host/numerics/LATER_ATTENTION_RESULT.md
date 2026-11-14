# Later prompt position: attention and real KV history

A bounded CPU replay compared the first layer, first recurrent pass at prompt
position 7, token **294**, with its actual preceding seven cached positions.
The shared prompt prefix was `[0, 5, 4820, 449, 3355, 299, 2060, 294]`.
The host was reset and replayed sequentially; it stored K/V on each layer's
first recurrent pass, as the decoder normally does. The QAT model ran the full
same 128-token prompt, and its actual first attention call's post-RoPE Q, K, V
and SDPA output were captured. Identical tokens do not imply identical hidden
states or KV caches: both sides' actual states had already diverged.

An independent NumPy reconstruction consumed the captured C query and actual
8-position K/V int8 cache and scales. It matched **every captured element
exactly** at Q13 codes and scale, integer key dots, float scores, deterministic
exponentials, normalized probabilities, weighted value scales, attention
weight codes, integer value dots, and final attention output. The host run
also reproduced both previously pinned T75 output and CRC anchors. Its private
instrumented copy only records state and intermediate values; original sources
and assets were read only.

| Measurement | Max absolute | Mean absolute |
| --- | ---: | ---: |
| Post-RoPE C query vs QAT query | 0.00034662 | 0.00006453 |
| Dequantized C keys vs QAT keys, 8 positions | 0.02881217 | 0.01056494 |
| Dequantized C values vs QAT values, 8 positions | 0.00837907 | 0.00251627 |
| C scores vs QAT recomputed scores | 0.04409790 | 0.00995475 |
| C probabilities vs QAT recomputed probabilities | 0.00419070 | 0.00042966 |
| C attention vs actual QAT SDPA output | 0.00520277 | 0.00181985 |
| C scores vs float control on C dequantized inputs | 0.00000191 | 0.00000030 |
| C probabilities vs float control on C dequantized inputs | 0.00000012 | 0.000000011 |
| C attention vs float control on C dequantized inputs | 0.00003242 | 0.00000304 |

The QAT probability and score rows are **recomputed** from captured Q/K in
PyTorch; the fused SDPA operation does not expose its internal probabilities.
The separately recomputed QAT attention differs from the actual SDPA output by
at most **5.3644e-7** (mean **4.4312e-8**). The C-input float control holds
Q13-dequantized queries and int8-dequantized K/V fixed, and computes float
scores, softmax and value sums. It isolates arithmetic after those inputs; it
cannot establish how much query or KV quantization contributed upstream.

A separate float64 swap control varies probabilities and values from the two
captures while holding the other fixed. With C values fixed, swapping in the
recomputed QAT probabilities changes output by **0.00523150 max / 0.00035894
mean**. With C probabilities fixed, swapping in QAT values changes output by
**0.00520118 max / 0.00173021 mean**. Both matter here; the value swap has the
larger mean, while each can affect some individual coordinates substantially.
These are counterfactuals on already-different states, and maxima are not
additive. They do not establish that int8 rounding alone caused the differences.

C intentionally quantizes query and KV inputs, performs integer key/value dots,
uses its deterministic float32 exponential, rounds attention weights, and uses
float32 epilogues. QAT uses floating-point projections and SDPA on its own
history; reduction order and softmax implementation can also differ. This
single layer, recurrent pass and position does not establish decoder parity,
matched internal state, other history lengths, or generated-token behavior.
The K/V used by later recurrent passes are reused from the first pass; this
experiment does not test those later queries.

The successful CPU-only run completed in 64.47 seconds under a 240-second
process-group watchdog; no run remains active. It verified checkpoint/export
binding, asset manifest hashes, reconstructed full weights and experts, prior
source pins, and original host anchors. [The receipt](later_attention_result.json)
records source, asset, prompt, captured data and reference hashes, compiler
flags and software versions; [the swap receipt](later_mix_result.json) binds
its controls to that result. Private data and instrumented source are at
`/Volumes/NVM/Tensor64-Private/working/b-wza2-later-20261113-v2/`.

Ten focused unit tests passed across the attention and prior projection
references. [verify_later_attention.py](verify_later_attention.py) independently
reconstructed the C path and checked source, asset, capture and reference hashes,
host anchors and all reported metrics. The float64 swap control can be rerun
with [later_mix_control.py](later_mix_control.py).

Reproduce with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/later_attention.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 240
```

A useful next test is to feed the same saved pre-quantization Q/K/V history to
both paths, separately enabling query quantization, key quantization and value
quantization before softmax. That would isolate those upstream contributions at
this position without assuming the captured C and QAT states are equal.
