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
The renewed GPU attempt below verifies that initialization now completes.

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

## Renewed attempt: backward-pass memory failure

The renewed T-54 grant passed immediate holder/token/expiry, GPU UUID,
compute-process and host-reserve checks. With source `2700813f` plus the
`8e8341df` harness fix, arm A created the model and reached its first backward
pass. It then failed with CUDA OOM requesting 512 MiB. The exception reported
18.46 GiB allocated by PyTorch and 4.24 GiB reserved but unallocated. Its
impossible WDDM process-memory figure is not used as a measurement.

This attempt lasted 21.13 seconds and completed zero warmup or timed optimizer
updates. Arm B did not start. The owned process exited, GPU0 was verified clear,
and the renewed lease was released. The first initialization failure is fixed;
memory fit of the requested B32/S256/accum16 recipe is now the observed obstacle.
No inference about Q15 slowdown or kernel need follows from this failure.

T-54 was reopened for a bounded allocator retry, preserving the same shape,
seed, optimizer and optimization/compile settings in both arms. The private
launcher now records and sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
in both arms. PyTorch describes this experimental allocator setting as reducing
unusable allocation slices; it does not guarantee this workload will fit.
Source: [PyTorch 2.14 CUDA memory management](https://docs.pytorch.org/docs/2.14/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf).
The allocator retry outcome is recorded below. Do not silently substitute a
smaller batch, smaller tables, a different optimizer or another GPU.

## Common allocator retry: driver failure

The third T-54 grant passed immediate physical GPU0, holder/token and host
checks. Its shared lease row omitted expiry; the launcher used the exact expiry
from Training's saved grant comment, retained that comment reference in the
admission receipt, and bounded execution by that expiry and the combined budget.

At the same B32/S256/accum16 settings with `expandable_segments:True`, arm A
failed in its first backward with `CUDA driver error: device not ready`.
No warmup or timed optimizer update completed. B was not launched. Total launcher
elapsed was 18.61 seconds, which is not an optimizer-update measurement.
This error does not isolate a driver/allocator cause or prove another OOM.
The preceding default-allocator OOM still establishes an unresolved memory-fit
obstacle for the requested B32 recipe.

The owned process exited, GPU0 was verified clear, and the holder/token was
released through the shared protocol. A separate post-release snapshot showed
0 MiB allocated and 0% utilization on GPU0. GPU1/GPU2 services were preserved.
Raw receipts: `E:\Tensor64\runs\t53-qat-benchmark\ab-20261106T124105Z`.
Durable NVM copy: `/Volumes/NVM/Tensor64-Private/t53-qat-benchmark/allocator-attempt-receipts.tar`.
The private `SHA256SUMS` covers this archive and its launcher.

| Arm | Median optimizer update | Timed updates | Observed state |
| --- | ---: | ---: | --- |
| A: FP32 + Triton qat_fast | unmeasured | 0 | B32 default allocator OOM; expandable allocator driver failure |
| B: Q15 shared helper | unmeasured | 0 | Not launched after A failure |
| C: Q15 Triton | not applicable | 0 | Conditional on measured B/A > 1.10 |

## Next matched recipe and execution cursor

The B32 fit/runtime blocker was explicitly reported on T-54 before preparing
any smaller-shape substitute. A separately labelled B8/S256/accum64 comparison
is now prepared, preserving 512 sequences per optimizer update and the complete
G2-B architecture. Both arms retain seed 1996, BF16 autocast, static MoE, AdamW,
QAT on, `qat_fast` and `compile=off`. Both explicitly use
`expandable_segments:False`; no allocator-fit claim follows. This is not a B32
result or a compiled training-throughput result. No smaller shape has run yet.

Training coordinates each new bounded slot through T-54. The `run-ab-b8.ps1`
first runs separate A/B fit/time probes (one warmup and one observed update
each). Probe values cannot satisfy the >=50-update requirement or trigger
kernel work. It projects the full pair as 53 times the sum of probe update
times plus a 90-second process-start reserve. Only if that fits the remaining
lease and 895-second combined launcher budget does it launch fresh A/B
processes with three warmups and 50 timed updates each. Fit failure or an
excessive projection stops the attempt and releases the lease with a concrete
receipt. This is a conservative launch heuristic, not a runtime guarantee.

The launcher has passed a native PowerShell 7 syntax check. The first B8
admission attempt and its expiry-parser fix are recorded below. On a newly verified grant, populate
`/Volumes/NVM/AI_Agent_Runtime/tmp/t53-wake-triage/execution-grant.json` with
its GPU UUID, holder, token, expiry, source comment and `recipe=B8-S256-A64`,
then execute `run-ab-b8.ps1` through `wrxps`. Revalidate before each process
and release on completion/failure. Do not reuse any released token. Source
remains `2700813f` plus only the `8e8341df` CUDA initialization fix.

Only a measured median B/A greater than 1.10 from the full matched pair justifies
Q15 Triton work; coordinate any additional slot first. Publish actual medians
and sample counts on T-53 and SCO-869. No Q15 kernel, alternate GPU, console
action, model/service restart or paid resource has been used.

## B8 admission attempt: expiry-parser failure before Python

The B8 grant was recorded with an explicit lease-row expiry and a matching
execution-grant file. The launcher rejected their parsed expiry comparison
before Python start, completing in 0.127 seconds. There was no Python PID,
fit probe, warmup, timed update or GPU compute. GPU0 was verified clear and
the matching holder/token was released. The raw directory contains only
`failure.txt`; the root `active-run.json` records release and failure.

Read-only reproduction on native PowerShell isolated the launcher defect:
`ConvertFrom-Json` turns an ISO UTC timestamp into `System.DateTime`.
`[DateTimeOffset]::Parse($expectedGrant.expiresUtc)` coerces that object through
culture-dependent text. For the recorded grant it produced `13:29:21-08:00`
instead of `13:29:21.636207+00:00`, losing UTC kind and fractional ticks.
The grant writer was not shown to be defective. A direct cast,
`[DateTimeOffset]$expectedGrant.expiresUtc`, exactly matched parsing the original
JSON timestamp with `ConvertFrom-Json -DateKind String`. This was verified
without a GPU operation, followed by a passing PowerShell 7 syntax check.

The fixed launcher is versioned alongside this receipt as `run-ab-b8.ps1`.
It also saves the raw grant and row before validation, requires explicit
lease-row expiry and includes both parsed expiry values in a mismatch error.
Holder, token, UUID and expiry checks remain required. The earlier common
allocator GPU attempt completed and released within its genuine grant window;
this new attempt performed no GPU compute. No expired grant was used for GPU work.

Raw admission-failure receipt:
`E:\Tensor64\runs\t53-qat-benchmark\ab-20261106T130251Z`.
NVM archive: `/Volumes/NVM/Tensor64-Private/t53-qat-benchmark/b8-admission-attempt-receipts.tar`.
The preserving-cast reproduction and fixed launcher are retained with that
file group and added to `SHA256SUMS`. Training was sent the verified root cause;
T-54 is reopened for a fresh token because the previous token was released.
Use the fixed launcher with the next usable grant. Recipe and GPU-time budget
are unchanged. Both acceptance medians remain unmeasured with zero samples;
the B8 memory-fit question has not yet been exercised.

Inherited UNCLEAN residuals: 178 train / 4 validation legacy locked-evaluation
hits unresolved; 297 train / 2 selection lexical candidates excluded without
independent disposition; semantic, near-duplicate, source-family and SFT all-turn
scans incomplete. This benchmark opens no TRAIN, DEV, EVAL or lockbox files.
