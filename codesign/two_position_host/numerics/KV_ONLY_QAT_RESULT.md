# Explicit KV-only CPU fake-quant hook

`kv_only_qat.py` supplies a separate, opt-in context for the eager
`T64CSHybrid` attention path. It preserves the existing Q/K/V/output
projection and FFN computations, applying the existing C-style `kv_ste` to
keys after rotary embedding and to values independently for each 64-element
head and token position. Existing recurrent KV sharing reuses the quantized
vectors. Inactive model code, parameters, state-dict keys and defaults are not
changed. Attention source is hash-guarded; conflicting attention/shared-C
hooks, compiled blocks, non-CPU or non-float32 parameters and incompatible
head sizes are rejected. The hook is not thread-safe and is not for model
sharing or concurrent forwards. Keep it active for backward and any activation
recomputation. Inputs must be finite CPU float32; mixed precision is unsupported.

The mode is explicit and its metadata protocol is **opt-in**, not wired into
any existing trainer or loader. An integrating trainer must call
`resume_mode(checkpoint, enabled=...)` before installing the context and
`mode.checkpoint(new_save_payload)` on *every* save. A missing field on an
existing checkpoint means off; an unknown field or conflicting resume raises.
A deliberate mode change requires `new_branch=True` and a new save payload
without the old conflicting mode field. The metadata records the selected
session mode only: it does not prove that every past forward used the hook,
that an optimizer resumed safely, or that the model was trained with it.
Existing loaders can ignore the field, and using `KVMode` or the context
without the protocol cannot enforce resume safety. No trainer flag, optimizer
state handling, automatic persistence, or checkpoint migration was added.

The focused CPU suite compares outputs from the hook itself against the pinned
compiled host C cache on captured model vectors. It also compares the same
`kv_ste` against C codes/scales/dequantized values for zero, nearest-even ties,
adjacent values, small values, random vectors, and the previously saved real
QAT history. The straight-through input gradient is exactly identity; a tiny
hybrid graph has finite nonzero gradients to both K and V weights. With the KV
operation replaced by identity, full model outputs are exactly equal to the
ordinary path for all combinations of QAT on/off, recurrent KV sharing on/off,
and head gating on/off. Context cleanup, conflicts, mode serialization and
resume rejection are tested. These are finite test cases, not universal
numerical equivalence or a training experiment.

To run the focused tests, from repository root:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD:$PWD/codesign/two_position_host/numerics" \
/opt/homebrew/bin/python3.11 -m unittest -v test_kv_only_qat test_existing_kv_qat
```

The recovered checkpoint control is a forward-only, eight-token CPU evaluation;
it verifies the checkpoint/export binding and checks the checkpoint hash again.
The identity control exercises the copied attention path with no KV numerical
change, and the enabled control changes KV only. It does not establish
full C decoder, generated token, training, optimizer, GPU or hardware parity.
The outputs stay in a private directory. Run the control with the arguments in
`EXISTING_KV_QAT_RESULT.md`, replacing the script with `kv_only_checkpoint.py`
and choosing a fresh private output directory. The committed receipt and
`verify_kv_only.py` pin and recheck the bounded results.

The pinned control used prompt IDs `[0, 5, 4820, 449, 3355, 299, 2060,
294]` and produced 131,072 logits. Ordinary, identity-control, and restored
outputs had identical SHA-256 hashes. Enabled versus ordinary differed at
131,070 logits, with max absolute difference `0.06169414520263672` and mean
absolute difference `0.007451592943122476`. These are effects on QAT logits,
not a C decoder comparison. State-dict keys, shapes and tensor version counters
were unchanged. The run completed in 56.67 s under the 180 s watchdog; no run
remains active. The 13 focused tests passed.

[Receipt and source/asset pins](kv_only_checkpoint_result.json) include the C
source and compiler flags, checkpoint, export, bank and prompt hashes. To
recheck the private artifact hashes and metrics from repository root:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 \
  codesign/two_position_host/numerics/verify_kv_only.py
```

Before any training use, integrate and test the metadata protocol in a specific
trainer's save/resume paths, including optimizer state and explicit branch
provenance, and validate the desired supported device and precision. This
bounded CPU slice makes no claim about those integrations.
