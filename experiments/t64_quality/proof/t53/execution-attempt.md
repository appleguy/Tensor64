# QAT GPU execution attempt and continuation

HOST / UNCLEAN. No GPU timing result exists yet.

Training granted the first task-owned GPU0 lease through T-54. Revalidation
found the exact RTX 4090 idle, no compute process on its UUID, approximately
191 GiB free host RAM, and approximately 680 GiB free on E:. The recorded
holder, token and expiry matched the grant. GPU1/GPU2 and services were untouched.

The first launcher setup could not create a directory through the private-assets
SMB path and started no Python process. Execution files were then placed on
local E:, preserving a source archive from `2700813f` and the prepared recipe.

Arm A exited after 2.48 seconds at `torch.cuda.reset_peak_memory_stats(cuda:0)`
with `RuntimeError: Invalid device argument`. This happens before model creation,
warmup or timed updates. The benchmark had not initialized CUDA before invoking
the peak-memory reset. Explicit `torch.cuda.init()` now precedes that reset.
Default FP32 quantization arithmetic and the matched A/B settings are unchanged.
The fix still needs a GPU execution check.

The owned Python process exited; the launcher verified no compute application
on GPU0 before releasing its canonical lease. The old grant is no longer usable.
T-54 was reopened with Training for fresh admission and a new task-owned token;
T-53 retains that first-class dependency. No other GPU, console operation,
model swap, service restart or paid resource was used.

All nine focused CPU tests passed after restoring the missing `tokenizers`
dependency in the existing NVM CPU venv with `uv pip` from PyPI. The initial
test run's two trainer subcases failed only because that dependency was absent.
The rerun covers the benchmark receipt path and the existing Q15 numeric and
trainer contracts; it does not exercise CUDA initialization.

Raw failure and launch receipts remain under
`E:\Tensor64\runs\t53-qat-benchmark` on WRX80. NVM copies, the pinned source
archive, SHA-256 manifests and execution scripts are retained under
`/Volumes/NVM/Tensor64-Private/t53-qat-benchmark` and
`/Volumes/NVM/AI_Agent_Runtime/tmp/t53-wake-triage`.

Resume with source `2700813f` plus only this harness initialization fix in both
arms. Take a usable renewed T-54 grant, revalidate device/process/host readiness,
run A and B with 3 warmups and 50 timed updates each, and release through the
same canonical protocol. Only a measured median B/A greater than 1.10 justifies
Q15 Triton work; coordinate any additional slot first. Post the actual A/B table
on T-53 and SCO-869. The eager synthetic comparison does not establish compiled
training throughput or data/model quality.

Inherited UNCLEAN residuals: 178 train / 4 validation legacy locked-evaluation
hits unresolved; 297 train / 2 selection lexical candidates excluded without
independent disposition; semantic, near-duplicate, source-family and SFT all-turn
scans incomplete. This benchmark opens no TRAIN, DEV, EVAL or lockbox files.
