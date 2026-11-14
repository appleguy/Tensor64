# Bounded KV-only C-head hybrid continuation

On the preserved real prompt prefix `[0, 5, 4820, 449, 3355, 299, 2060,
294]`, an interactive CPU host replay and the ordinary, identity-control and
KV-only checkpoint bodies agreed on three consecutive C T75 selections:

| Decision | Input token | Previously committed generated tokens | C and all C-head hybrids select |
| ---: | ---: | --- | ---: |
| 0 | 294 | `[]` | 2044 |
| 1 | 2044 | `[2044]` | 34 |
| 2 | 34 | `[2044, 34]` | 207 |

There was no selected-token or expert-ID mismatch within this bound. All ten
expert IDs matched for every prompt and generated input position through
position 9. The third winner was observed as a selection only: 207 was not
committed or fed back. A route/history mismatch suppresses the corresponding
head comparison; a selected-token mismatch is reported at the decision and
is not committed. The host process pauses after every selection and receives
permission to observe and feed it only after all checks pass. This permission
is an internal control-flow gate, not an external action or user approval.

Each path has a separately maintained generated-token list. The host sampler
observes each committed token once; each checkpoint C-head invocation rebuilds
its own sampler from the eight-token prompt and that path's list. Independent
checks reconstruct each seen bitset and the signed-int64 T75 score and
lowest-ID tie break. Both checkpoint and host identity controls were exact at
every compared step: the identity KV hook reproduced ordinary checkpoint
hidden states, logits and routes, and the C head fed the actual C hidden state
reproduced C Q6, logits, seen set and selection.

Checkpoint selections are **C-head hybrids**: C final normalization,
activation quantization, rank head and T75 sampler operate on checkpoint
pre-final-norm hidden vectors. They are not ordinary QAT sampling. Numerical
hidden states, KV values and routing gates are not established equal; matching
expert IDs does not imply state parity. No claim is made about model quality,
longer trajectories, other prompts or physical hardware.

For additional context, the actual checkpoint float-logit errors against host
C at each decision were:

| Decision | Ordinary mean / max absolute error | KV-only mean / max absolute error |
| ---: | ---: | ---: |
| 0 | 0.01062840 / 0.04902983 | 0.00452962 / 0.02948618 |
| 1 | 0.00993491 / 0.04815340 | 0.00634696 / 0.03122354 |
| 2 | 0.00472700 / 0.02336645 | 0.00245050 / 0.01107049 |

KV-only had lower mean and maximum error on these three outputs. This is a
bounded observation, not evidence of general improvement. The receipt also
records C-head logits, hidden and raw Q6 error; Q6 values have dynamic scales
and their differences are not normalized logit errors.

Step 0 reproduced every C prefix output, checkpoint hidden vector, full
checkpoint logits and routes pinned by the previous single-selection result.
The checkpoint and bank hashes were checked again after the run. Twelve
focused CPU tests passed, including independently maintained histories, seen
sets, signed scores, ties, route mismatches and prevention of divergent-token
commit. The [verifier](verify_kv_continuation.py) rechecks source and output
pins, per-path history files, seen bits, rankings, route guards, identity
controls, metrics and stopping state. The run completed in 61.89 seconds under
a 360-second process-group watchdog; no run remains active.

[The receipt](kv_continuation_result.json) pins inputs, source, compiler,
flags, versions and private artifacts. Raw arrays and generated instrumented
source are under
`/Volumes/NVM/Tensor64-Private/working/b-wza2-kv-continuation-20261113-v1/`.
No training, GPU or console was used.

From the repository root:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD:$PWD/codesign/two_position_host/numerics" \
/opt/homebrew/bin/python3.11 -m unittest -v test_kv_continuation test_kv_prefix_t75 test_kv_c_compare
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 \
  codesign/two_position_host/numerics/verify_kv_continuation.py
```

Reproduce the bounded experiment with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/kv_continuation.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 360
```
