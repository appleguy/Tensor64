# HIL service v1 — design, not an implementation

A runner accepts a pinned experiment, obtains the existing SC64 admission,
performs the experiment, retains raw evidence and publishes a result. This
file proposes the contract; neither the service, scheduler, v1 execution nor
G1 conversion exists in `hilplan` v0. No device operation is authorized by
this document. The original v0 schema remains a valid alternative in
`schemas/hil_manifest_v1.schema.json`; the v0 Go planner still only accepts v0.
Physical evidence is UNCLEAN, with residuals, never a clean-data claim.

## Manifest and sequence

The schema's two `examples` are illustrative: the first is an A/B/A design,
the second is the nightly candidate. All hashes except the nightly ROM are
synthetic pins, not runnable files. For v1 each arm has a unique ID and
SHA-256 pinned ROM, layout and configuration. `repetitions` counts **all**
executions including `warmup_discards`; the latter is the number of earliest
observations of that arm excluded from analysis, still retained as raw data.
`sequence.order` is one block, repeated `blocks` times; its seed is recorded
even for fixed order. `ABA` requires [A,B,A], `ABBA` [A,B,B,A], with distinct
A/B; `single` has one arm. For `interleaved`, freeze and store the expanded
seeded permutation of each declared order before admission, with the PRNG
algorithm/version and seed; never reconstruct a sequence from seed alone. The
order must include each arm, and the expanded per-arm counts must exactly match
`repetitions`. Reject duplicate IDs, unknown IDs, mismatched counts, discards
exhausting an arm, differing run and ticket IDs, missing files/digest mismatch,
or sequence/metric/capture requirements that cannot be satisfied. These are
semantic checks beyond JSON Schema. Resolve relative paths against the manifest
file. Freeze the expanded sequence, software revision, metric and units before
sim pre or hardware. First target is SCO-303 serial A versus overlap B, ABBA;
the real pins and primary metric must come from that experiment, not examples.

For a two-arm experiment define B-minus-A in the primary metric's units; report
direction separately. Within each block take every *adjacent unequal-arm*
contrast, oriented B−A, then average contrasts within the block. A/B/A has two
contrasts sharing B; ABBA has two separated by B/B, which is not a pair. Treat
the **block**, not each overlapping contrast, as the independent unit. After
warm-up, a block lacking either arm or all required adjacent contrasts is
incomplete and excluded with reason; no repair or re-pair across blocks. For
n-way, predeclare a reference arm in the configuration and apply the same rule
per reference/other pair; report each contrast and number of contributing
blocks. Report mean block delta and two-sided 95% Student-t CI using sample SD
of independent block deltas divided by sqrt(n); fewer than two complete blocks
means CI unavailable and no paired-effect pass. Small n or serially correlated
blocks makes this nominal CI uncertain; include raw contrasts, block IDs, order,
confidence method and residuals. Correctness, complete capture and any frozen
acceptance criterion are separate from statistical uncertainty.

## Admission and lifecycle

```text
VALIDATE -> SIM_PRE -> ADMIT -> PREFLIGHT -> [UPLOAD/READBACK -> QUIET/RUN
  -> CAPTURE] x sequence -> RELEASE -> SIM_POST -> SCORE -> ATTACH -> COMPLETE
                    | busy / human session -> SKIPPED (no device access)
                    | failure / signal -> RELEASE -> PARTIAL -> ATTACH
                    | crash -> OS closes flock -> reconciliation -> PARTIAL
```

A ticket is the live reservation whose `who` equals `run_id` and
`admission_ticket_id`, not a separate issuer (`tools/hilplan/README.md`).
Validate it immediately before and again after acquiring the lock, observing
older live reservations. Do not silently wait: refuse busy or uninspectable
state, including active human session, with a recorded reason; never preempt.
The standard one-shot acquisition **does not check reservations**
(`scripts/sc64_lock.py:325-330`), so the runner must implement the explicit v0
reservation policy, as `hilplan` does; calling `sc64_session(wait_timeout=0)`
alone is insufficient. Existing reservation writes and lock acquisition are
separate, not an atomic reservation transaction: rechecking narrows but cannot
eliminate a concurrent reservation-creation race with legacy clients. Resolve
that coordination gap before live deployment; do not describe this design as
already race-free or overwrite another user's reservation. `live_reservations`
removes expired or unreadable files (`scripts/sc64_lock.py:277-293`); use the
read-only, fail-closed inspection approach of `hilplan`, not that cleanup
function, to decide admission. The service creates/releases only its own
reservation using the existing helpers, never deletes or takes over another's.

The authoritative host must expose a trustworthy human-session-active signal;
until its source and race handling are integrated, skip rather than infer idle
from a free lock. Recheck the signal and ticket immediately before any live
action; a ticket is valid only while the current process holds the same flock,
the matching reservation is unexpired, and no earlier reservation/human
session conflicts. If validity is lost stop further device I/O, retain evidence,
release and mark partial. An admission receipt records acquisition/release UTC,
PID, host, reservation `who`, creation/expiry, and actual lock path; host and
heartbeat belong in a separate run receipt, not a changed lock-file format.
Heartbeat to the private run bundle every 10 seconds using atomic replace:
run ID, host, PID, process-start identity, state and UTC time. It is advisory,
not a lease and never overrides the kernel lock. No console traffic for a
heartbeat. Check elapsed time against reservation expiry; do not extend another
owner's reservation. Maximum reservation duration is 60 minutes
(`scripts/sc64_lock.py:31-32,302-314`).

The default lock is `/tmp/tensor64-sc64-supervisor.lock`, overridable via
`T64_SC64_LOCK_PATH`; reservation directory defaults to that path plus
`.reservations`, overridable with `T64_SC64_RESERVATION_DIR`
(`scripts/sc64_lock.py:21-23,31`). Each reservation is `<who>.json` and its
existing JSON has `who`, `created`, `expires` (epoch seconds), `expires_local`;
write via temp + replace (`scripts/sc64_lock.py:296-314`). The flock file holds
`pid`, `action`, `started` local ISO timestamp, with **no host or heartbeat**
(`scripts/sc64_lock.py:339-345,363-365,406-414`). It is not a lock merely
because the file or old JSON exists. `release_sc64_lock` truncates and unlocks
without unlinking (`scripts/sc64_lock.py:417-425`); never delete, replace, or
force-unlock its inode. `scripts/run_heldout_c_moe_v1_physical.py:64-66`
shows the existing session call. `sc64_session` acquires, cleans up after
preflight failure and releases on normal/exception/signal paths
(`scripts/sc64_lock.py:465-478,500-505,517-545`); SIGKILL/host crash relies on
OS descriptor closure, not finally. A stale heartbeat or dead/reused PID is a
diagnostic only; confirm host/process start and test kernel flock, never
preempt a held lock. Reconcile an abandoned run on restart as partial even if
its last persisted state was running; attach the logs. An OS-released flock is
not proof the console is safe or that a partial run passed.

Every device operation, including preflight, ROM upload, readback and capture,
requires the valid ticket and held session. The existing `sc64_session` runs
device preflight before yielding (`scripts/sc64_lock.py:465-474`), so an outer
check followed by an unmodified session call cannot perform the required
post-flock ticket check in time. Implement a compatible admission hook between
flock acquisition and preflight, or split acquisition/preflight while retaining
the same lock and cleanup protocol; until then no live runner is authorized by
this design. Use ROM readback and match the
expected hash/build ID before attribution. After upload/relaunch, host-quiet
timing; no SRAM, AUX, USB debug polling or other host chatter in the timed
window. Capture only after completion; preserve incomplete captures too.
Configure the resulting session for `wait_timeout=0, teardown_reboot=False`:
the existing default teardown can upload the park ROM and fall back to AUX
reboot (`scripts/sc64_lock.py:162-212,429-435,530-537`). On an error do not
automatically attempt RESET or power cycle. The `tensor64-sc64-loop` recovery
ladder permits a safe remote relaunch when USB and AUX are alive; with AUX dead,
request one human RESET, then a human power cycle only if still dead; stop after
that. An interrupted run remains partial regardless of later recovery. Never
trigger the existing automatic reboot watchdog as an implicit recovery path.

## Result, score and publication

Store `/Volumes/NVM/Tensor64-Private/working/hil/<run-id>/` with frozen
manifest, expanded sequence, source revision, admission/heartbeat and event
receipts, UTC host start/end and per-token arrival timestamps when applicable,
raw USB/capture/SRAM and ROM readback bytes, their SHA-256 manifest, simulation
pre/post inputs and outputs and hashes, per-arm/block metrics and `verdict.json`.
Record failed/missing files explicitly; write terminal state atomically. Sim is
separately labelled SIM and is never substituted for physical timing. Results
are `passed`, `failed`, `partial` or `skipped`; partial includes interruption,
missing required capture/readback or post-sim, and cannot become passed by
restarting the process. Keep UNCLEAN and the residual list in every report.

G1 is a distinct contract: `tools/g1score/README.md` requires
`t64.hil-manifest.v0` with five prompt records, token host timestamps,
`t64.g1score.capture.v1` and `t64.cpu-replay.v1`. The HIL planner manifest is
**not** that input. For a qualifying run, a future explicit adapter must emit
those actual inputs from pinned capture and replay, invoke
`g1score verify --manifest g1-manifest.json --capture capture-dir --replay replay.json --json`,
and preserve its unmodified `t64.g1score.result.v1` output as `g1score.json`
with SHA and exit code. The HIL verdict references that file; it must not invent
a g1score result or label a generic HIL verdict as that schema. Scalar or
missing-input runs are `not_applicable` / `unavailable`, never G1 PASS.

After release, create a concise Markdown index of bundle paths, hashes, states,
and verdict, with access-controlled paths to private raw data. Attach using the
existing CLI (create; use current revision with `--base-revision-id` on update):

```sh
pc issue document:put "$ISSUE_ID" hil-result --title "HIL result" --body-file "$BUNDLE/index.md"
pc issue comment "$ISSUE_ID" --body "HIL result: <run-id> <status>; see hil-result document."
```

Use a per-run document key in actual execution if multiple runs attach to one
issue; preserve existing documents and check CLI exit/read-back. A publication
failure leaves the bundle durable and run marked attachment-pending, not a
hardware rerun. Do not put raw private captures in an issue document.

## Nightly calibration and exceptions

Candidate from SCO-296: `benchmarks/n64/rsp_stopwatch_probe/rsp_stopwatch_probe.z64`,
SHA-256 `030cfcfb690b900835e65b0f7361a6240f57b8391633e12b220163a3f2dd5817`.
The historical capture's 108 samples passed its ROM/oracle checks; it is
UNCLEAN/unreviewed and the pipeline calibration itself failed, so this is a
known historically functioning control, not a validated simulator or a proven
current hardware health check (`codesign/event_sim/diagnosis_sco296_v1/DIAGNOSIS.md`,
`docs/research_notes/2026-10-29_tick_pipeline_score_v1.json`). Three complete
runs each night, same pinned ROM/config/sequence, fresh readback and admission;
no reuse of previous captures. The example pins a placeholder layout/config
and is not executable. **This ROM measures RSP Count wall time with no DMA in
the body (`benchmarks/n64/rsp_stopwatch_probe/main.c:127-146,160-162`); it does
not emit ms/token or PI rate.** Therefore the requested two-metric nightly is
not implementable with this candidate as-is. Before enabling the routine, bind
a proven calibration-set ROM or separately instrumented, validated new ROM
that emits both metrics, pin its bytes and simulator configuration, and update
this manifest. Do not manufacture either metric from stopwatch results.

The replacement control must define a fixed token workload and report completed
tokens, elapsed console ticks and the tick frequency used for conversion, plus
completed PI payload bytes and elapsed PI transfer ticks. Compute ms/token as
`1000 * token_ticks / tick_hz / completed_tokens` and PI rate as
`pi_bytes * tick_hz / pi_ticks`; reject zero counts or intervals, counter wrap
that cannot be resolved, missing telemetry, or changed workload/configuration.
The PI interval must describe the measured transfer window, not whole-token
time; record overlap separately. A synthetic iteration is not a token unless
the fixed workload actually performs the declared token operation. Pin the ROM,
workload, layout and config and retain the raw counters and conversion inputs.
Before selecting it as known-good, validate the ROM's output and PI byte count
against independent expected values, verify the clock conversion and ROM
readback, and preserve repeated physical captures with their residuals. A host
or emulator run can check parsing and arithmetic but cannot establish physical
timing. If the SCO-296 control cannot satisfy this contract, the new instrumented
ROM is a separate follow-on, not a silently re-labelled SCO-296 result.

For a suitable future ROM, use each night's median of three complete
measurements. Maintain a rolling baseline of the preceding 14 eligible nightly
medians, never including tonight; minimum seven independent eligible nights
before assessing drift. Baselines are per ROM/config/hardware/metric, reset on
any pin or environment change. Alert if ms/token rises >5% or PI bytes/s falls
>5% versus its baseline median; record baseline values, sample counts and
relative deviations. These are proposed operational thresholds, not measured
noise limits; retain the startup baseline as `insufficient_baseline`, not pass.
A correctness, readback, timeout or capture failure reports failure; busy or
human-active skips are logged privately with reason and do not update baseline.
No comment for a healthy or busy-skipped night; one issue comment on drift or
failure only. Do not trigger a wake loop or repeat an identical report.

Paperclip already provides routines with schedule triggers, concurrency policy,
run history and manual runs (`skills/paperclip/references/api-reference.md`,
Routines); use one routine assigned to the service seat and project, with a
nightly `schedule` trigger in Pacific time and no overlapping run. It creates
or wakes an ordinary issue execution that follows the identical admission path;
it does not reserve hardware in advance or create a separate scheduler. Verify
the installed trigger payload/time-zone and concurrency behavior before enabling;
this is design only and no routine was created. Skip and log if busy or the
human-session signal is active or unavailable. No auto power-on: arrange a
human-powered console session before admission when required.

## Proposed service exits

| Exit | Meaning |
| --- | --- |
| 0 | Complete, published, criteria passed |
| 1 | Complete but scored failure or drift |
| 2 | Invalid manifest, semantic contract or I/O; no hardware action |
| 3 | Busy, human-active or unsafe/uninspectable admission; skipped, no preemption |
| 4 | Ticket absent, expired or mismatched |
| 5 | Input missing |
| 6 | Input SHA mismatch |
| 7 | Interrupted/incomplete capture, readback, sim or run: partial |
| 8 | Complete bundle but attachment failed; retry attachment only |
| 9 | Complete nightly control, but insufficient baseline; unscored, not passed |

The 0–6 planner meanings derive from `tools/hilplan/README.md`; 7–9 are proposed
service additions. No exit code alone proves physical correctness. Record the
original failure separately if publication also fails.
