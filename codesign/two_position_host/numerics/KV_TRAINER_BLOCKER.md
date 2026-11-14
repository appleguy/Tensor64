# KV-only trainer integration: blocked in numerics-only scope

Historical note: this describes commit `d8e4db87`. The subsequent authorized
stock-trainer integration supersedes the blocker; see `KV_TRAINER_INTEGRATION.md`.
The source and test hashes in the old receipt identify that historical revision.

The existing eager CPU KV-only hook is **not safely usable through the stock
`train_t64cs.py` save/resume path**. No trainer integration was added. The
requested real integration requires editing the trainer entrypoint, outside
the previously specified numerics-only work scope. In particular:

- The trainer has no KV-only option and never installs `kv_only_qat`; its
  `checkpoint_payload` does not write `b_wza2_kv_qat_mode`.
- `load_resume_checkpoint` returns the first readable checkpoint without
  interpreting that field. The caller restores model and optimizer state
  without checking it. The test demonstrates that this real loader accepts
  both an enabled mode and an unrecognized mode; the stock trainer source has
  no reference to the KV mode or hook. An enabled checkpoint passed to the
  stock trainer could therefore continue with the hook silently off.
- The prior `resume_mode` and `KVMode.checkpoint` helpers reject conflicts only
  **when a caller explicitly invokes them**. An external metadata wrapper or
  a test-only trainer cannot make the unmodified stock entrypoint fail closed.
  Claiming that the mode is persisted and enforced by that trainer would be
  incorrect.

CPU precision itself is not the blocker: `bf16_autocast` is a no-op on CPU.
The hook still requires an eager, single-process CPU float32 model with
64-element heads and no conflicting attention optimizations or compilation.
CUDA, distributed execution, mixed precision and activation recomputation
have not been validated for this hook. No trainer configuration, checkpoint,
model default, external asset or unrelated file was changed.

A synthetic CPU unit test used the trainer's real `atomic_save` and
`load_resume_checkpoint` utilities, the existing mode helper and a small
hybrid model. It ran two deterministic AdamW updates, interrupting the second
arm after the first update, saving model, optimizer, RNG and KV mode, and
restoring those fields manually. Resumed and uninterrupted second-update loss,
model tensors and optimizer state were byte-identical; both K and V projection
weights received finite nonzero gradients. The companion test demonstrates
that the stock loader itself accepts the marked or unknown mode, while the
manual helper rejects a conflicting/unknown mode. This is an optimizer unit
test, **not a run of the real trainer or an end-to-end trainer resume test**.
The checkpoint used was temporary synthetic data, not the recovered checkpoint.

Sixteen focused CPU tests passed, including the new three tests, the identity
and gradient controls, and the existing pinned C KV quantization boundary and
real-history checks. [The receipt](kv_trainer_blocker_result.json) pins source,
software versions and the private test log. No training run, GPU or console was
used, and no run remains active.

A safe future trainer change needs to:

1. Add an explicit default-off option, rejecting unsupported devices,
   compilation, distributed modes, conflicting optimization hooks and other
   unvalidated execution paths before any model forward.
2. Validate the mode from every resume or fork source **before** model and
   optimizer state are restored or a forward occurs. A missing legacy field
   means off; unknown or conflicting modes must fail closed. An intentional
   transition needs an explicit branch with separate output and recorded
   parent provenance, never an implicit resume.
3. Include the selected mode in every checkpoint payload and cover resumable,
   periodic, final, branch, temporary and previous-generation recovery paths.
   Preserve default execution and legacy checkpoint behavior, including any
   deliberately unchanged default checkpoint schema.
4. Keep the context active for every relevant forward and backward, including
   validation and any recomputation, with reliable exception cleanup. Test a
   real CPU trainer save/resume with model, optimizer, RNG and sampler state,
   mode conflict/unknown-mode rejection, default behavior and fork handling.
   No such trainer-level test has been run here.

From repository root, reproduce the focused tests:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD:$PWD/codesign/two_position_host/numerics" \
/opt/homebrew/bin/python3.11 -m unittest -v test_kv_trainer_blocker test_kv_only_qat test_existing_kv_qat
```
