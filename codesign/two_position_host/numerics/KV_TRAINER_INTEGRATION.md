# Stock trainer KV-only QAT integration

`train_t64cs.py --kv-only-qat --device cpu` enables the existing eager CPU
KV-only STE hook. The flag defaults off. It changes K and V after RoPE and
before SDPA; it does not enable the shared-C projection/FFN/router/head hook.
The hook stays installed for training, backward and evaluation and is removed
on normal exit or exception. Ordinary weight QAT remains separately controlled
by the trainer's existing options and schedule.

An enabled checkpoint carries `b_wza2_kv_qat_mode=c_int8_kv_ste_v1` and
`b_wza2_kv_qat_binding` in every payload, including model-only saves. The
binding pins the trainer, hook, quantizer, model and hybrid source files, PyTorch version,
architecture and parsed training options (excluding operational log/checkpoint
controls and output directory). Resume checks both before restoring weights or
optimizer. Missing mode means legacy off; unknown, mismatched or missing
bindings fail. Off saves retain the old checkpoint schema and default run-meta
arguments. E3's historical default resume contract does not gain the new flag.

The enabled path permits fresh runs and same-configuration continuation only.
Mode-changing branches, pretrained/legacy checkpoint conversion, optimizer reset,
rewarm, G2B/E3/replay/corpus-v2 special modes, DDP, GPU, compile, record-only
and conflicting kernel overrides are rejected. Enabled `--no-resume` requires
an empty output directory. The implementation requires CPU float32 parameters,
64-element KV heads and the exact supported ordinary attention source. It does
not validate corpus contents by hash: paths and options are bound, while callers
remain responsible for immutable inputs. Other loaders do not automatically
honor this metadata. The stock loader itself remains a generic reader; enforcement
is in the trainer before state restoration.

CPU verification on 2026-11-13 used Python 3.11.18, PyTorch 2.1.1 and NumPy
1.24.4. The 21 focused tests passed, including:

- The actual trainer on a synthetic 128-wide, two-loop, shared-KV model. A
  three-step uninterrupted run and a pause after step one followed by resume
  had exactly equal logged losses, model tensors and AdamW state; the enabled
  hook was called, the final and resumable checkpoints carried the mode, and
  changed LR, source binding, mode, unknown modes and unsupported options were
  rejected. This is a test fixture, not a production training run.
- Off mode made no KV quantizer calls and kept the legacy metadata schema;
  existing default trainer tests passed. The isolated hook tests check exact
  off identity, cleanup, and nonzero finite K/V gradients.
- Independently compiled, source-pinned archived C cache quantization agreed
  exactly with fake-quant codes, scales and dequantization on zero, ties,
  boundaries and captured history; STE gradients and limitations were tested.
  This does not establish full-decoder or quality parity.

Source SHA256 pins:

- trainer `ce316f5b34c522bb2730c15485c39133aaecf969ea234b43db1c8e33a6f8f374`
- trainer test `3c4163097e29b3e8250e2236186dea54870df3012d90a31605e89d36ea67e647`
- KV hook `e70a1ec1f1868671369f782f0590ff1a1d1590e27f619e84af83f8d9b9869e63`
- quantizer `69bab14e121f59d08ec2e337df132662cf47ded48dbfd21b9262124da6e195b0`
- model `1e9c1da633669605c86206407860637e7e511869a2f9bff31a7b77df8dca02c3`
- hybrid `a6d22b74da80c122748e32fbda2a340f47cc1f9545c203b4bfc6012d089c6a0f`
- private test log `/Volumes/NVM/Tensor64-Private/working/b-wza2-kv-stock-integration-tests-20261113.log`, SHA256 `f73da3463c7183eda5d96322fefb8cea22c5185bae6656a34b60e5b0093863a5`

Reproduce from the repository root (the C test checks its prior asset pins):

```sh
TMPDIR=/Volumes/NVM/Tensor64-Private/working CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD:$PWD/codesign/two_position_host/numerics" \
/opt/homebrew/bin/python3.11 -m unittest -v \
  experiments.t64_quality.test_train_t64cs_kv_only_qat \
  experiments.t64_quality.test_train_t64cs_accum_ramp_v1 \
  test_kv_trainer_blocker test_kv_only_qat test_existing_kv_qat
```
