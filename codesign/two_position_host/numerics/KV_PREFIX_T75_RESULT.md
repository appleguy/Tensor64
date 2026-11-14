# KV-only prefix logits and T75 selection

The preserved real prompt prefix is `[0, 5, 4820, 449, 3355, 299, 2060,
294]`. Starting from reset, the archived host C decoder sequentially consumed
those eight tokens, including its real KV and route history, and produced
16,384 logits and signed integer rank-head Q6 accumulators at position 7.
The recovered checkpoint evaluated the same prefix with ordinary QAT, an
identity KV-hook control, and KV-only fake quantization. C and all three
checkpoint paths had the same input tokens and ten expert IDs at every prefix
position. Routing gates and numerical KV values were not required or established to be
equal; the captured final hidden states differ. The route/history guard found no mismatch; comparison is
suppressed if a token or route mismatch is found.

The T75 comparison observes exactly the eight prompt IDs in each sampler seen
set. It calls the archived integer T75 sampler on actual C Q6. For each
checkpoint path it applies the archived C final normalization, activation
quantization and integer rank head to the checkpoint's captured pre-final-norm
hidden vector, then runs the same C sampler and seen history. Those checkpoint
selections are **C-head hybrids**, not ordinary QAT sampling or checkpoint Q6.
At this one selection:

| Path | T75 selected token |
| --- | ---: |
| Actual host C | 2044 |
| C-head identity on host hidden | 2044 |
| Ordinary QAT body + C head | 2044 |
| Identity-hook QAT body + C head | 2044 |
| KV-only QAT body + C head | 2044 |

No token divergence was observed in this single decision, and no generated
token was committed or compared afterward. The comparison does not establish
free-running trajectory parity. This eight-token prompt-prefix seen set is
separate from the earlier 128-token T75 trajectory; its selection is not a
replacement for that longer comparison.

| Position-7 error against host C | Ordinary max | KV-only max | Ordinary mean | KV-only mean |
| --- | ---: | ---: | ---: | ---: |
| Actual checkpoint float logits | 0.04902983 | 0.02948618 | 0.01062840 | 0.00452962 |
| C-head hybrid logits | 0.04915905 | 0.03051233 | 0.01056597 | 0.00458193 |
| Pre-final-norm hidden | 0.83197021 | 0.58331299 | 0.08191370 | 0.04622361 |
| C-head Q6 integers | 7945 | 2367 | 1856.25702 | 413.21820 |

KV-only moved each of these reported mean and max metrics closer to C for this
one prompt position. These observations are not a training or model-quality
result and do not imply general improvement, equal internal states, or full
runtime equivalence. The integer Q6 metrics are raw differences: the head's
dynamic activation scale can differ between paths, so they are not normalized
logit errors.

The identity hook produced byte-identical checkpoint hidden vectors, logits,
and expert IDs to ordinary QAT. The C head fed the actual host C hidden state
reproduced its hidden vector, integer accumulators, logits, complete seen set
and winner exactly. An independent signed-int64 implementation reconstructed
all sampler seen bits, repetition factors, scores, lowest-ID tie breaking and
winners. Previous pinned checkpoint logits, route captures, C prefix attention
and query captures all matched. The instrumented host replay also reproduced
the earlier separate 128-token C T75/CRC anchors; that replay was an anchor
control, not an aligned model comparison beyond the eight-token prefix.

Thirteen focused CPU tests passed, including token and route divergence, seen
history rejection, signed scores, ties and KV identity. The bounded run exited
successfully in 75.29 seconds under a 240-second process-group watchdog; no
run remains active. Checkpoint and bank hashes were rechecked afterward. All
raw outputs and instrumented C sources remain in the private directory
`/Volumes/NVM/Tensor64-Private/working/b-wza2-kv-prefix-t75-20261113-v1/`.
[The receipt](kv_prefix_t75_result.json) pins source, input, capture, compiler,
flags and versions; [the verifier](verify_kv_prefix_t75.py) rechecks the
captures, alignment, identity controls, metrics and independent T75 rankings.

Run the focused checks from repository root:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD:$PWD/codesign/two_position_host/numerics" \
/opt/homebrew/bin/python3.11 -m unittest -v test_kv_prefix_t75 test_kv_c_compare test_kv_only_qat
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 \
  codesign/two_position_host/numerics/verify_kv_prefix_t75.py
```

To reproduce the bounded replay with a fresh private output path:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/kv_prefix_t75.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 240
```
