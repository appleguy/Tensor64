# Existing trainable KV quantization in the checkpoint path

The ordinary recovered `t64cs_hybrid` QAT attention fake-quantizes weights,
but sends floating-point keys and values to SDPA; it does not call the
standalone `simulate_int8_kv` helper. A trainable, default-off alternative
already exists, so this slice tests it rather than adding a duplicate:
[`shared_c_qat`](../../numerics_v1/shared_qat_integration.py) installs an
attention hook, and [`kv_ste`](../../numerics_v1/shared_qat.py) fake-quantizes
each 64-element KV head independently at each position after RoPE. Later
recurrent passes reuse the first-pass quantized KV. The context requires weight
QAT to be enabled and also changes projections and FFNs; it is not a KV-only
switch. It leaves state-dict contents and the default attention path unchanged
when inactive.

The existing experimental `train_t64cs.py --g3-cuda-qat-export ...` path is a
separate default-off trainer mode. Its `g3_cuda_qat` context selects
`runtime_attention_reference`, which quantizes Q/K/V and the attention
reduction and uses SDPA as its gradient surrogate. This was inspected and its
reference was tested **on CPU only**. The CUDA path, throughput, training and
model quality were not tested. The runtime reference file's introductory
comment saying it is not connected to the trainer is stale relative to the
current `g3_cuda_qat` hook.

Against the pinned archived host C KV store, CPU tests compared both existing
quantizers on zero, signed nearest-even half ties, adjacent-to-tie values,
small values and random vectors. The shared-C quantizer also matched C codes,
scales and dequantized values for the saved real eight-position QAT history.
The G3 reference matched the actual C attention output exactly for that
history at position 7. Its Q/K/V gradients exactly matched the independently
computed SDPA surrogate gradients and were nonzero. Separately, the shared-C
`kv_ste` returned exactly the expected identity gradient; a tiny hybrid model's
loss propagated finite nonzero gradients to both K and V projection weights.
No optimizer step or training run was performed.

On the recovered checkpoint and the first eight prompt tokens, the existing
`shared_c_qat` context ran on CPU. The ordinary QAT output before and after
its use was byte-identical; state-dict keys, shapes and tensor version counters
were unchanged. Enabled versus ordinary output differed by **0.05637646 max /
0.00763103 mean** over 131,072 logits. This is a bundle of KV, projection and
FFN changes, not a KV-only causal measurement or parity result. The full
checkpoint and export binding were verified, and the checkpoint hash was
checked again after execution. The bounded run exited zero in 56.07 seconds
under a 180-second watchdog, with no active run remaining.

Limitations and gaps:

- `shared_c_qat` is eager CPU float32, requires `qat=True`, is slow, mutates
  model hooks temporarily, and rejects another installed attention hook. Its
  documentation forbids compiled or concurrent use; its context does not
  explicitly enforce the compiled-block restriction. The option is not a
  serialized checkpoint setting and must be explicitly re-enabled after load.
- The default-off G3 trainer mode requires CUDA, float32, Q15 INT4 and other
  configuration restrictions. Its CPU reference tests do not establish CUDA
  equivalence or training viability. It changes more than KV quantization.
- The unrelated `model.py` `simulate_int8_kv` helper is used by a different
  `T64Q1Attention.forward(simulate_n64=True)` path, not ordinary hybrid QAT.
  For a vector of `1e-9` it produces zero whereas the C-style quantizer is
  nonzero, and its gradient for that case is zero. It is not an equivalent
  substitute for the tested STE.
- These tests cover finite CPU float32 inputs, a few boundary cases, one real
  QAT history and one checkpoint prompt prefix. They do not prove all-input
  equivalence, full model parity, checkpoint quality, resumed optimization,
  later prompt positions or physical hardware behavior.

[Checkpoint receipt](existing_kv_checkpoint_result.json) and
[source pins](existing_kv_sources.json) record hashes and software versions.
Private checkpoint outputs are under
`/Volumes/NVM/Tensor64-Private/working/b-wza2-existing-kv-20261113-v1/`.
Twenty-four focused CPU tests passed. [verify_existing_kv.py](verify_existing_kv.py)
rechecks the pinned source, inputs, output hashes, default restoration and
checkpoint-control metrics. To rerun the tests from this directory:

```sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$PWD/../../..:$PWD" /opt/homebrew/bin/python3.11 -m unittest -v \
  test_existing_kv_qat test_existing_g3_kv_qat test_quant_ablation_reference \
  test_later_reference test_value_attention_reference test_query_reference
```

The checkpoint control is reproducible with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/existing_kv_checkpoint.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 180
```

A useful next step is an explicitly separate KV-only integration design if
an experiment needs to isolate training effects, including a reviewed way to
persist its mode on resume. Any future CUDA or training evaluation requires its
own authorization and validation.
