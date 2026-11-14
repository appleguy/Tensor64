# b-wza2: identical-input query GEMV and RMSNorm controls

On 2026-11-13, the archived host C kernel and an independent NumPy
reconstruction consumed the **same saved C-normalized first-token vector** and
the same exported first query matrix. Every captured item was byte-identical:
512 Q13 activation codes, eight activation group sums, the float scale, 512
Q6 accumulators, and 512 float outputs. The C component output also matched
the query vector saved from the actual host decoder trace. This is an exact
result for one input and one matrix on this host, not proof of a general ABI
or model parity.

The reconstruction independently parses the query code and Q15-scale
sections of the pinned big-endian weight blob, decodes INT4 tile nibbles,
rounds float32 Q13 activations to nearest-even, computes int64 dot products,
floors each signed scaled tile product separately by 512, sums to Q6, and
applies the float32 epilogue. Export asset hashes were checked against the
pinned manifest and the complete host weight blob was reconstructed from the
export and compared by hash. The test used the decoder's actual C CPU backend
and archived normalization/quantization and GEMV source, compiled with the
flags in the result receipt.

A separate one-vector PyTorch float GEMV control used the **same normalized
input** and dequantized exported INT4/Q15 weights. Relative to C, all 512
outputs differed; max absolute difference was **0.0004095733**, mean
**0.0000833482**. The maximum is at output 244 (C -0.3362992108, float
-0.3358896375). The earlier full-prompt QAT versus C query difference was
0.0004097521 maximum. The control supports the expected difference between
integer activation/GEMV and float GEMV in this case; it does not prove a
term-by-term causal decomposition. This one-vector float GEMV is not the
original full-prompt QAT operation and can use a different reduction shape.

For RMSNorm, the same saved 512-element input and the same exported 512-element
gamma were supplied to C and PyTorch. Their results reproduced the two saved
trace vectors byte-for-byte; C versus PyTorch differed at 502 elements, max
**1.1920929e-7**, mean **9.6142934e-9**. This rules out differing inputs or
norm weights as the source of this observed norm discrepancy; it does not
separate summation order from square-root implementation.

[query_result.json](query_result.json) and
[query_float_result.json](query_float_result.json) pin source, data, asset,
compiler and software hashes/versions. The saved trace receipt was matched to
the checked-in result and all 105 prior metrics and C anchors were verified;
the first trace did not independently record per-vector hashes, so its original
raw vectors are bound here by the prior metric/anchor checks and newly recorded
hashes, rather than a contemporaneous per-vector hash. The successful main run
exited 0 in 6.88 seconds under a 120-second process-group watchdog; a separate
float control completed in approximately one second without a preset deadline.
No GPU, emulator, console or server was used. Originals were read only. Raw
component data are private at
`/Volumes/NVM/Tensor64-Private/working/b-wza2-query-20261113-v2/`.
An earlier successful run lacked explicit per-file export-hash checks; the
final run added them and produced the same comparisons.

Tests: [test_query_reference.py](test_query_reference.py) checks nibble
placement, big-endian scales, nearest-even activation rounding, separate
negative-tile floor behavior and invalid inputs. [verify_query.py](verify_query.py)
checks source/input pins, all five byte comparisons, matching prior trace
outputs, and the RMSNorm metrics. Both passed.

Reproduce with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/compare_query.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --trace /Volumes/NVM/Tensor64-Private/working/b-wza2-trace-first-20261113-v4 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 120
```

A useful next action is an identical-input probe of the first value projection,
KV int8 quantization, and attention/output projection in order. The prior
trace's much larger 0.01896 maximum first appears between V projection and
projected attention output; that interval contains several differing operations
and needs separate controls before assigning a cause.
