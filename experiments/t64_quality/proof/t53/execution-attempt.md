# QAT GPU execution attempt and continuation

HOST / UNCLEAN. A/B/C each completed 50 timed updates after three warmups;
full CUDA bit parity passed, the Q15 integration is landed, and GPU0 is released.
The entries below preserve the preceding failed attempts.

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
no B8 memory-fit question was exercised in that admission attempt.

## B8 fit/time probes completed; full pair requires a longer grant

The replacement grant passed the fixed exact-expiry comparison and fresh
per-process GPU0/host admission. Each B8/S256/accum64 arm completed one warmup
optimizer update followed by one observed update, with full G2-B tables,
seed 1996, BF16, static MoE, AdamW, QAT on, `qat_fast`, `compile=off` and
`expandable_segments:False` in both arms. The saved receipts identify RTX 4090,
compute capability 8.9, torch 2.14.1+cu126 and CUDA 12.6. No source or arithmetic
change was introduced for these probes.

| Planning probe only | Observed optimizer update | Observations after one warmup | Peak torch allocated memory |
| --- | ---: | ---: | ---: |
| A: FP32 + Triton qat_fast | 8.36657 s | 1 | 17.853 GB |
| B: Q15 shared helper | 9.40399 s | 1 | 17.870 GB |

Memory units are decimal GB (`max_memory_allocated / 1e9`), not GiB, and do not
include allocator reservation or all driver allocations. These short probes
are fit/planning evidence only. They do not establish steady-state medians,
satisfy the >=50-update acceptance criterion, or justify Q15 Triton work.
Full-pair acceptance samples remain 0/0. This is a separately labelled B8
comparison; the B32 memory-fit/runtime obstacle remains unresolved.

The next per-process idle/clear check rejected admission before either full
arm launched. Its exact failed metric was not saved, so neither contention nor
rolling utilization is established as the cause. Both owned processes had
exited; the matching token was released after verifying no GPU0 compute app.
A separate final snapshot showed GPU0 at 0 MiB and 0% utilization. Total launcher
elapsed was 65.58 seconds. The archived failure message is
`GPU0 is not idle and clear`, not a projection failure.

Independently, the recorded probe values project
`53 * (8366.57 + 9403.99) / 1000 + 90 = 1031.83968` seconds (17.2 minutes),
including the planned process-start reserve. This exceeds the 895-second
launcher cap even before accounting for the completed probes. Repeating that
15-minute grant is not an adequate plan for the full measurement.

Raw run: `E:\Tensor64\runs\t53-qat-benchmark\ab-20261106T132956Z`.
Private group: `/Volumes/NVM/Tensor64-Private/t53-qat-benchmark/b8-probe-attempt-receipts.tar`,
individual probe JSON receipts, `b8-probe-summary.json` and the extended
`SHA256SUMS`. The summary's projection is computed after the run from the saved
probe values; it was not used as the observed failure reason.

### Full-pair continuation

T-54 is reopened to coordinate an explicit 20-minute maximum for the full
matched pair, rather than silently extending the existing cap. No longer grant
has been used. If the cap must remain 15 minutes, that is a concrete budget
blocker. Training owns slot admission and the new grant; this assignee retains
execution and release ownership.

`run-full-ab-b8.ps1` is prepared alongside this receipt. It requires a new
grant with `recipe=B8-S256-A64`, `executionMode=full-ab` and
`maxCombinedSeconds=1200`, plus the matching canonical holder/token/expiry.
It does not repeat the short probes. Fresh A/B processes each use three
warmups and 50 timed updates. The combined hard stop is 1195 seconds, also
bounded by actual lease expiry; the saved probe projection must fit before A
can launch. It saves the raw GPU readiness values before rejecting admission.
A fixed three-second pause precedes each fresh check; idle/clear requirements
are unchanged. Failure stops only the owned benchmark process and retains the
same clear/holder/token checks for release.

The long pair is prepared for supervised background execution, without keeping
an SSH session open. `launch-full-b8.ps1` invokes `launch-detached-b8.ps1`, which
discovers the actual native PS7 executable and starts
`supervise-full-b8.ps1` through native CIM process creation. The supervisor
requires the authenticated launcher's Windows SID, keeps stdout/stderr
separate, writes durable running/completed/failed state on local E:, and calls
the bounded full-pair launcher. A harmless detached smoke process completed
after SSH exit under the same owner; no GPU operation was performed. Native
PowerShell syntax checks passed. The full background benchmark is not yet run.

After a usable longer grant: execute the prepared `launch-full-b8.ps1` through
`wrxps`, verify the actual supervisor is running, and schedule a bounded
Paperclip completion check for the expected finish. Do not claim a monitor
exists until its API response confirms a non-null next check. On continuation,
inspect supervisor state, active receipt, release and the two 50-update JSON
receipts before computing the median ratio. Only the full measured B/A >1.10
can trigger Q15 kernel implementation and another coordinated GPU slot.

Inherited UNCLEAN residuals: 178 train / 4 validation legacy locked-evaluation
hits unresolved; 297 train / 2 selection lexical candidates excluded without
independent disposition; semantic, near-duplicate, source-family and SFT all-turn
scans incomplete. This benchmark opens no TRAIN, DEV, EVAL or lockbox files.

### Grant 6: full pair launched, completion pending

Training granted the explicit 1200-second combined maximum through T-54, with
a 1195-second launcher hard stop. Grant 6 expires at
`2026-11-06T14:26:48.624217Z`; the canonical holder is `T-53/t54-q15-bench`.
The grant authorizes the separately labelled B8/S256/accum64 full pair with the
same pinned source, common settings and three warmups plus 50 timed updates
per fresh process. It does not change the unresolved original B32 fit result.

The prepared native launch chain started at `2026-11-06T14:02:21Z`. Its
supervisor PID is 86000, and arm A's Python PID is 89668. A subsequent independent
SSH invocation verified the same supervisor PID alive, matching authenticated
Windows owner, and the child process after the launch SSH connection exited.
Arm A's saved fresh admission passed exact GPU0 UUID, holder/token/expiry,
idle/clear process checks and host readiness (183.3 GiB host RAM free).
The later GPU0 snapshot showed 18,448 MiB used and 57% utilization while A ran;
that snapshot is running-state evidence, not a timing result.

Raw run directory:
`E:\Tensor64\runs\t53-qat-benchmark\full-ab-b8-20261106T140221Z`.
The supervisor records durable state and separate stdout/stderr on local E:.
The core launcher performs per-arm fresh admission, enforces its combined
hard stop and lease expiry, and attempts canonical release only after its
owned process exits and GPU0 is proven clear. Release has not been claimed
while the run is active.

A persisted Paperclip `external_service` monitor was accepted for this issue:
next check `2026-11-06T14:23:21Z`, timeout `2026-11-06T14:32:21Z`, maximum two
attempts. The write response confirmed a non-null `monitorNextCheckAt`, agent
assignment, no user assignee and `in_progress`. This is a scheduled completion
check, not continuous observation. The native supervisor independently bounds
GPU execution even if the check is delayed.

Grant, launch verification, monitor request/response and checksums are retained
in `/Volumes/NVM/Tensor64-Private/t53-qat-benchmark` as the `full-b8-launch`
group. On the monitor wake, inspect `full-b8-supervisor-state.json`,
`active-run.json`, the exact canonical lease row and both per-arm receipts.
Require 50 valid timed samples per arm before reporting medians or deciding
whether B/A exceeds 1.10. No Q15 kernel is authorized by the short probes.

### Full B8 A/B completed; conditional kernel work triggered

Both fresh processes completed three warmups followed by 50 timed optimizer
updates. Each sample is positive and finite; recomputing the middle-pair median
reconciles the display receipts (B's display rounds to 9384.43 ms).

| Arm | Median optimizer update | Timed updates | Peak torch allocated |
| --- | ---: | ---: | ---: |
| A: FP32 + Triton qat_fast | 8.263990 s | 50 | 17.853 GB |
| B: Q15 shared helper | 9.384435 s | 50 | 17.871 GB |
| C: Q15 Triton | pending qualification and measurement | 0 | pending |

`B/A = 1.1355816016`: the helper is 13.56% slower. This measured full-pair
result, rather than the earlier single observations, triggers the conditional
Q15 Triton implementation. Both arms used the same complete G2-B architecture,
B8/S256/accum64, 131072 tokens/update, seed1996, BF16 autocast, static MoE,
AdamW, QAT on, `qat_fast`, compile off, `expandable_segments:False`, pinned
2700813f plus only 8e8341df, and PyTorch 2.14.1+cu126 on the GPU0 RTX4090.
Peak memory is allocated bytes divided by 1e9, excluding reservation/driver
allocations. This labelled B8 result does not resolve original B32 fit or
measure candidate compiled training throughput.

Source review corrects an earlier preparation note: these invocations omit
stats deferral, so `collect_stats=True` remains enabled on every microbatch.
Both arms include their normal telemetry at that cadence. The kernel must
preserve Q15 clamp/evaluation counts, rather than obtain speed by dropping
telemetry. The benchmark-preparation note is corrected accordingly.

The supervisor completed without a failure in 972.365 seconds, inside the
coordinated 1200-second cap and before expiry. Both child processes exited.
The final active receipt records canonical release, the exact token's row is
free, and an independent completion snapshot shows GPU0 at 0 MiB / 0% with no
compute application on its UUID. The completed-run Paperclip monitor is cleared.
Raw run remains `full-ab-b8-20261106T140221Z` under the WRX result root.
Private `full-b8-attempt-receipts.tar`, both full JSON receipts,
`full-b8-completion.json` and `SHA256SUMS-full-b8-results` retain all samples,
launches, admissions, supervisor output and release evidence. The A/B table is
posted on this issue and SCO-869 (G2-B run design).

### Q15 candidate: CPU-checked, CUDA qualification pending

`triton_q15.py` adds isolated 2D and stacked-expert kernels. It computes codes
against the FP32 source scale and dequantizes with the rounded, bounded Q15
scale, returns FP32 like the shared helper, and has an identity STE. Enabled
telemetry records the same rounded-scale evaluations and upper clamp counts;
disabled telemetry adds no count buffer. The legacy FP32 kernels and arithmetic
are unchanged. This candidate is not wired into `qat_fast` before CUDA parity.

The new numerical suite passed three CPU test groups: 116 individual cases and
120530688 elements, including all eligible tile-quantized matrices from the
regenerated frozen-fixture source (state hash `2a1db4fbcc52`, matching the
accepted frozen fixture), random FP32/FP16/BF16 weights, strided/partial-column
and stacked layouts, near-zero values, scale/code ties, clamp edges, exact
output bits, telemetry counts and identity gradients. CPU fallback parity does
not prove the Triton CUDA implementation. Receipt:
`/Volumes/NVM/Tensor64-Private/t53-qat-benchmark/q15-cpu-qualification.json`.

`qualify-q15.ps1` is prepared for a fresh task-owned grant with
`executionMode=q15-qualification-c`, `recipe=B8-S256-A64` and a coordinated
1200-second combined maximum. Its native PS7 syntax check passed. It verifies
the candidate overlay hash, exact GPU0/holder/token/expiry and current device,
process and host readiness before running the CUDA numerical suite, bounded
to 180 seconds. On failure it stops only its own process and releases only
after GPU0-clear and matching ownership checks. On success it retains the
same live grant for immediate integration and arm C, recording slot start
time for the remaining combined budget. It has not run on GPU.

Next: Training coordinates the new slot through T-54 (GPU0 benchmark slot).
This assignee executes the prepared CUDA qualification. Only after its actual
bit-exact PASS: wire both Q15 quantizers into the model-local `qat_fast` path,
preserve telemetry and static expert dispatch, run focused integration checks,
and measure a fresh arm C with the identical B8 recipe, three warmups and 50
timed updates. Bound C by the remaining combined cap and lease expiry, then
prove release and publish its receipt. If qualification fails, correct that
specific numerical defect and coordinate renewal; do not claim qualification
or silently keep an expired/released token. No new GPU or spend occurred in
the CPU preparation phase. HOST / UNCLEAN residuals remain as above.

### Grant 7: partial CUDA pass; frozen-fixture bundle repaired

Fresh exact GPU0, holder/token/expiry, process and host checks passed. The
bounded CUDA suite completed both boundary and random-layout groups: 23 cases
passed exact output bits, telemetry and identity gradients. The frozen-fixture
group then errored before weight comparison because the execution archive did
not contain its `scripts` dependencies. This is an incomplete qualification,
not a numerical failure or permission to wire the candidate. Arm C did not
launch. The owned Python process exited; the matching lease was released after
GPU0-clear verification. Independent final snapshot: 0 MiB / 0%, holder free.
The slot elapsed 9.490 seconds. Raw receipt is
`E:\Tensor64\runs\t53-qat-benchmark\q15-qualification-20261106T145138Z`.
Private `grant7-qualification-receipts.tar` and
`SHA256SUMS-grant7-qualification` preserve the original overlay, admission,
partial test receipt, stderr and release state.

The repaired bundle includes the four fixture/export helper scripts and the
accepted fixture JSON from the pinned 2700813f baseline. A CPU-only execution
of that exact archive on Windows exposed a second portability issue: seed1996
regeneration produced state prefix `45b512f7dbcc`, whereas the accepted source
state prefix is `2a1db4fbcc52`. No GPU was used for this check and no numerical
contract was relaxed. Regenerating with a seed is not a portable frozen input.

Commit 210b73b7 adds `package-q15.zsh`, which builds from an explicit committed
candidate, includes the frozen-fixture dependencies, and verifies the exact
staged tree on CPU. It saves the matching source state once on the Mac. The
test CLI accepts that plain state dictionary with `weights_only=True` and
checks the accepted source-state hash after strict loading. CUDA qualification
now requires this frozen input instead of regenerating it. The launcher
checks the transferred file hash, copies it to local E: storage, checks the
fixture dependencies before GPU use and records a specific child failure.
Kernel arithmetic and model wiring are unchanged.

All three groups / 116 cases pass from the repaired execution archive on both
Mac and WRX80 CPU; WRX verification explicitly hides CUDA. Both receipts bind
the accepted frozen state hash. Native PS7 syntax validation also passes.
The candidate remains CUDA-incomplete and unwired. Fixed overlay, frozen
state, both CPU receipts, manifest, launcher and per-file hashes are preserved
in the private `fixture-bundle-fix` group.

Next: T-54 (GPU0 benchmark slot) must issue a fresh qualification/C grant;
Grant 7 is released and cannot be reused. Run the fixed qualifier on the
hash-pinned overlay and transferred frozen state. Only after all 116 CUDA
cases pass: integrate the model-local Q15 path, preserve telemetry/static
dispatch, then measure C with the same B8/S256/accum64, seed1996, BF16, AdamW,
qat_fast, eager, allocator False, 3-warmup/50-update recipe. Count qualification
and integration elapsed time against the coordinated combined cap and lease
expiry; release if they cannot fit. A/B remain 8.263990 s and 9.384435 s over
50 updates each (+13.56%). No other GPU, console action, service/model change,
kernel wiring or spend occurred. HOST / UNCLEAN residuals remain unchanged.

### Grant 8: insufficient usable time at admission

The first live clock check found less than 700 seconds remaining in Grant 8.
The unchanged qualifier then stopped at its minimum-time guard before Python
creation: exact admission retained 626.475 seconds until the explicit expiry.
The row and file expiry agree; the failure is remaining time, not serialization.
No CUDA test, warmup or arm C launched. Overlay and frozen-input hashes passed.
The matching token was released after proving GPU0 clear; an independent final
snapshot shows 0 MiB / 0%, no compute app on GPU0, and canonical holder free.
The admission-only attempt elapsed 2.990 seconds. Raw local receipt:
`E:\Tensor64\runs\t53-qat-benchmark\q15-qualification-20261106T152851Z`.

The per-attempt local slot receipt is valid. The reused shared slot cursor
contained concatenated previous/current JSON objects, so evidence collection
used the unique local receipt instead. The qualifier now publishes the shared
cursor by UTF-8 temporary-file replacement and validates its parsed token,
receipt path and release state. Native PS7 syntax and a harmless repeated
replacement/readback check on that shared filesystem pass. No quantizer,
fixture, benchmark recipe, lease check or execution cap changed.

Private `grant8-admission-receipts.tar` and `SHA256SUMS-grant8-admission`
preserve the original shared cursor, exact grant/row/time/device admission,
local slot receipt, independent release snapshot and cursor check. The fixed
qualifier is published with this note. A/B and numerical-qualification state
are unchanged: 50-update medians 8.263990 s / 9.384435 s (+13.56%); 23 prior
CUDA cases pass, all 116 CPU cases pass on both hosts, full CUDA fixture parity
and arm C remain pending, and the candidate remains unwired.

T-54 (GPU0 benchmark slot) is reopened to coordinate a fresh grant usable at
execution. Request a 60-minute wall-clock lease window, or an already-supported
canonical activation-at-claim mechanism if preferable, to absorb handoff delay;
keep maxCombinedSeconds=1200 and the 1195-second hard stop unchanged. This is a
request to Training, not an extension or lease claimed by this assignee. The
released Grant 8 cannot be reused. On a usable explicit grant: revalidate and
run the fixed qualifier, then integrate/measure C only after full CUDA parity,
within the remaining cap and expiry. No other GPU, console/service/model
action, kernel wiring or spend occurred. HOST / UNCLEAN residuals remain.

### Grant 9: full CUDA parity and model-local integration

The replacement grant provides a 60-minute wall-clock handoff window while
retaining the coordinated 1200-second combined cap and 1195-second hard stop.
Exact GPU0 UUID, current holder/token/expiry, compute processes and host reserves
passed admission. Qualification began at the saved slot's UTC instant, which
also anchors integration and arm C's remaining budget.

All three CUDA groups passed: 116 cases and 120,530,688 compared elements,
including the transferred accepted frozen source weights, random FP32/FP16/BF16
tiles, strided and stacked layouts, partial columns, near-zero, scale/code ties
and clamp edges. The test compares exact FP32 output bits, telemetry tile/clamp
counts and identity STE gradients. Supported CUDA calls prohibit the helper
fallback. Disabled telemetry preserves output and records no counts.
The accepted fixture-state hash prefix is `2a1db4fbcc52`. The qualified kernel
arithmetic is unchanged from candidate 210b73b7. Stack: torch 2.14.1+cu126.

Commit 07e663ba wires the qualified 2D and stacked quantizers only for a model
configured with Q15 plus `qat_fast`. It keeps that model's shared telemetry
object and the existing cache/static expert dispatch. The pool recognizes its
Q15 optimized stacked quantizer instead of replacing it with the helper.
The default FP32 branch retains its arithmetic. Focused CPU checks passed for
model logits, all parameter gradients, enabled clamp telemetry, actual 2D and
stacked dispatch, per-model isolation, legacy FP32 identity and the benchmark
receipt path (four test methods).

Arm C uses an immutable extraction of the A/B baseline 2700813f plus harness
8e8341df, the exact qualified candidate overlay and an integration-only overlay
from 07e663ba. The two integration source files were unchanged between the A/B
baseline and the preceding main commit. Each archive is hash-verified before
execution. No moving checkout or unrelated change enters arm C.
`run-c-b8.ps1` repeats native process/device/host/lease admission and uses the
same B8/S256/accum64, seed1996, BF16, AdamW, QAT, `qat_fast`, static MoE,
compile=off, allocator False, three warmups and 50 timed optimizer updates.
Its timeout uses the qualification-start clock, remaining lease time and a
bounded foreground wait. Its finally block kills only an owned process if
needed, proves GPU0 has no compute app, releases only the matching canonical
holder/token and verifies the release readback. Native PS7 syntax passed.

Qualification raw receipt:
`E:\Tensor64\runs\t53-qat-benchmark\q15-qualification-20261106T155207Z`.
Arm C raw receipt directory:
`E:\Tensor64\runs\t53-qat-benchmark\C-q15-triton-b8-20261106T155741Z`.
At launch, the foreground process owned completion and release. Its terminal
result is recorded below.
Resume triage applied the scoped grant wake; unrelated next-message prediction
receipt captures do not change the assignment. No other GPU, console,
service/model restart or spend occurred. HOST / UNCLEAN residuals remain.

### Final matched B8 result and release

| Arm | Median optimizer update | Timed updates | Peak torch allocated, decimal GB |
| --- | ---: | ---: | ---: |
| A: FP32 + Triton `qat_fast` | 8.263988 s | 50 | 17.853 |
| B: Q15 shared PyTorch helper | 9.384435 s | 50 | 17.871 |
| C: qualified Q15 Triton | 8.367698 s | 50 | 17.852 |

These are conventional middle-pair medians recomputed from the full-precision
per-update JSONL samples, excluding each arm's three warmups. The receipt JSON
also contains rounded sample values; its display medians differ only at the
sub-millisecond rounding scale. All raw streams have exactly 53 consecutive
updates, exactly three warmups and 50 positive finite timed samples. Complete
recipe metadata, architecture, device/stack, flags and warmup/timing settings
match across all three arms. Mode is FP32 in A and Q15 in B/C.

B/A is 1.135582: the helper costs 13.56% more optimizer-update time, triggering
the conditional kernel work. C/A is 1.012550: qualified Q15 Triton is 1.25%
above A and takes 10.83% less time than B. B and C also report the same final
loss and gradient norm at their saved four-decimal precision; numerical
qualification rests on the separate exact-bit suite, not those rounded scalars.

The C process exited successfully. Qualification, integration and C consumed
793.563 seconds from the saved qualification-start instant, below the unchanged
1195-second hard stop and the lease expiry. Canonical release matched the
holder/token and read back `free`. A separate final device/process/lease
snapshot confirms GPU0 at 0 MiB and 0% utilization, no compute application on
its exact UUID, and holder free. No extra slot is held or requested.

The full G2-B architecture is unchanged, but this is the explicitly labelled
B8/S256/accum64 eager alternative. B32/S256/accum16 memory fit/runtime remains
unresolved. This does not establish the compiled candidate recipe, Runpod cost,
quality, or physical N64 throughput. The synthetic benchmark reads no
TRAIN/DEV/EVAL/lockbox data. All inherited UNCLEAN residuals remain.

Durable private group:
`/Volumes/NVM/Tensor64-Private/t53-qat-benchmark/grant9-qualified-c`.
It contains all CUDA qualification cases, exact admission, C raw JSON/JSONL,
stdout/stderr, completion, independent release, source integration archive,
grant, manifests and replay/validation scripts. `NOTE.md` explains the group
and its historical slot receipt. The parent contains
`grant9-qualified-c-receipts.tar`, `SHA256SUMS-grant9-qualified-c` and
`t53-qat-abc-summary.json`; the original A/B raw archive remains
`full-b8-attempt-receipts.tar` with its existing hash manifest. Small sanitized
summary: `abc-summary.json` beside this receipt. The integration is 07e663ba;
kernel arithmetic remains the qualified 210b73b7 candidate. Default FP32
arithmetic is unchanged. Task completion requires publishing this table on
T-53 (Q15 QAT cost benchmark) and SCO-869 (G2-B run design).
