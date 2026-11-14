# KV-only checkpoint attention against host C

A bounded CPU replay compared actual first-layer, first-recurrent-pass host C
attention outputs with the ordinary recovered checkpoint and the same
checkpoint with the explicit KV-only fake-quant context enabled. The real
prompt prefix was `[0, 5, 4820, 449, 3355, 299, 2060, 294]`. C reset its
state and processed the complete prompt sequentially; the checkpoint evaluated
the eight-token prefix causally. Each reported position includes its actual
preceding token history. Both checkpoint runs and C used the same 10 expert
IDs at every position 0–7; the guard found no route or token mismatch. The
code stops reporting before the first mismatch, including a mismatch in either
checkpoint path, and rejects missing or malformed captures. Gates and numerical
states were not asserted equal. In particular, each path has its **own** KV
cache values, so this is matched token and route history, not identical
numerical KV state or an identical-input arithmetic control.

The table compares each 512-element attention output before output projection
with the actual corresponding C attention output. `mean` and `max` are
absolute error against C; lower means closer for that metric at that position.

| Position | Token | Ordinary mean | KV-only mean | Ordinary max | KV-only max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.001228764 | 0.000052698 | 0.002668992 | 0.005068988 |
| 1 | 5 | 0.001230303 | 0.000010721 | 0.003356144 | 0.002427056 |
| 2 | 4820 | 0.003045053 | 0.000124310 | 0.008203983 | 0.015528619 |
| 3 | 449 | 0.002103150 | 0.000078165 | 0.011694640 | 0.005091310 |
| 4 | 3355 | 0.003293131 | 0.000132311 | 0.016479731 | 0.014358640 |
| 5 | 299 | 0.001705072 | 0.000057452 | 0.006490611 | 0.001794115 |
| 6 | 2060 | 0.003231080 | 0.000151459 | 0.008367807 | 0.016388983 |
| 7 | 294 | 0.001819855 | 0.000062820 | 0.005202770 | 0.001283512 |

KV-only has lower mean absolute error at all eight positions, but higher
maximum absolute error at positions 0, 2 and 6. These are observations about
this prompt and boundary, not a quality result or a general causal claim. C
also quantizes query and attention weights and uses integer reductions and its
own softmax; checkpoint SDPA and projections differ. Equality of expert IDs
does not establish equality of routing gates or hidden states. No final C
logit comparison was made in this slice, and the evidence does not establish
full decoder parity or generation behavior.

The no-change control replaced only the hook's fake quantizer with identity:
attention outputs, full checkpoint logits, and route IDs were byte-identical to
the ordinary path. All three checkpoint logit arrays also matched their
independently pinned previous eight-token control hashes. The C replay
reproduced both earlier T75/CRC anchors; its position-7 query and attention
capture matched the earlier independent host capture byte for byte. All
changes to C source were observational and made in a private copy. The
checkpoint and bank hashes were rechecked after execution. The input/source
pins, all route IDs, full-precision per-position metrics, flags and software
versions are in [the receipt](kv_c_compare_result.json); raw captured arrays
and the executable remain private at
`/Volumes/NVM/Tensor64-Private/working/b-wza2-kv-c-20261113-v1/`.

The run completed under a process-group watchdog with CPU only. Ten focused
unit tests passed, including route/token perturbations, malformed capture and
source drift; [the independent verifier](verify_kv_c_compare.py) rechecks
source and capture hashes, the alignment guard, identity and every table
metric. No run remains active.

From repository root, run tests and verify the pinned private capture:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD:$PWD/codesign/two_position_host/numerics" \
/opt/homebrew/bin/python3.11 -m unittest -v test_kv_c_compare test_kv_only_qat
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 \
  codesign/two_position_host/numerics/verify_kv_c_compare.py
```

To reproduce, choose a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/kv_c_compare.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 240
```
