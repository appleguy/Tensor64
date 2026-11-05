# hilplan

`run` and `report` currently support **synthetic mock execution only**. The
physical SC64 transport, human-session signal, readback, live admission hook,
heartbeat and real nightly control are not implemented or enabled. T-18 must
validate a suitable ms/token and PI-rate ROM before live service work. Nothing
in a mock bundle measures console performance or constitutes G1 evidence.

For a v1 manifest with locally available SHA-pinned inputs and a matching,
unexpired **fixture** reservation, provide isolated fixture paths explicitly:

```sh
export T64_SC64_LOCK_PATH=/path/to/fixture/console.lock
export T64_SC64_RESERVATION_DIR=/path/to/fixture/reservations
hilplan run MANIFEST.json --mock MOCK.json --out NEW_RUN_DIR --issue T-17
hilplan report NEW_RUN_DIR
hilplan report NEW_RUN_DIR --post
```

The output directory must not already exist; absent `--out`, it is created
under `/Volumes/NVM/Tensor64-Private/working/hil/<run-id>`. Flags follow the
positional argument. `--mock` is mandatory and the default live lock is
rejected. The fixture has `{"values":[...],"fail_at":0}`: one synthetic
metric per ordered execution; optional `fail_at` is the 1-based execution on
which to inject failure. The schema examples use placeholder pins and need
real fixture files and matching hashes. `run` checks the ticket and hashes,
freezes the order, simulates pre, checks admission before and after a held
fixture flock, captures in order, releases, and simulates post. It does not
create or delete reservation files. Stale lock metadata is reported and left
untouched; a held kernel lock is never stolen. A killed process loses its flock
through OS closure; its unfinished bundle remains partial.

`report` verifies capture hashes and simulation outputs, writes `verdict.json`
and `index.md`, and prints a shell-quoted `pc issue document:put` command for a
per-run document key. `--post` executes it; the caller must have separately
authorized publication. Existing document updates, read-back, and retry
coordination are not implemented. Publication failure returns 8 without
rerunning the experiment. A/B/A and ABBA report adjacent B-minus-A contrasts,
block means and a 95% Student-t interval over independent complete blocks.
Warmup-affected blocks are excluded. Since v1 declares no acceptance
threshold, the paired result is **unscored**, not passed, even with a CI.
The first declared arm is A/reference; the second is B. Two-arm interleaved
sequences are frozen with the Go PRNG; n-way is rejected because the v1 schema
has no reference-arm field.

To exercise nightly logic on synthetic data, add `nightly` to the mock fixture:
`ms_per_token` and `pi_bytes_per_second` each hold three positive synthetic
samples, and `baseline_ms_per_token` and `baseline_pi_bytes_per_second` each
hold 7–14 preceding synthetic nightly medians. The mock values are injected,
not derived from stopwatch captures. Drift is >5% slower or >5% less PI
throughput. A healthy mock night prints/posts no report; a drift posts one
exception comment when `--post` is used, with a local receipt preventing an
ordinary repeated post. This receipt is not an atomic distributed deduplicator.
There is no persistent rolling baseline or scheduler in this slice.

Service report exits: 0 synthetic healthy; 1 drift/failure; 2 invalid input or
I/O; 3 busy/skipped; 4 missing/expired ticket; 5 missing pinned input; 6 digest
mismatch; 7 partial; 8 publication failed; 9 unscored or insufficient baseline.
`run` returns 0 when mock collection completes; run `report` for its verdict.

## Existing v0 dry-run

`hilplan dry-run MANIFEST.json` validates the manifest against the published
`codesign/schemas/hil_manifest_v0.schema.json`, verifies every declared input's
SHA-256, and samples the existing SC64 lock and reservation state. It does not
access the device or write the lock, reservations, inputs, or output paths.
Relative paths resolve against the manifest directory. Inputs must be regular
files; output paths describe future artifacts and are not expected to exist.

The manifest contains:

- `schema`: `t64.hilplan-manifest.v0`; `run_id` and `admission_ticket_id`: the
  same unique, per-run reservation name, 1–40 ASCII letters, digits, `.`, `_`
  or `-`.
- `rom` and `layout`: `{ "path": "...", "sha256": "..." }` for the ROM
  and deployment layout. `layout_format` is `deployment_layout_v1`.
  `artifacts` is an array of additional inputs in the same form. Every hash is
  a 64-digit SHA-256 hex string. The format label is a declaration: this tool
  checks layout bytes against the pin, not the layout's internal semantics.
- `ctx` and `repetitions`: positive integers. `expected_token_hashes` is a
  nonempty ordered array of SHA-256 hex strings.
- `capture_plan.sram_regions`: array of byte `{offset, length}` objects;
  `capture_plan.sim_pre` and `.sim_post`: booleans. Capture only after the
  guest's completion signal, outside the timed interval.
- `output_paths`: nonempty array of intended output paths. Use private storage
  for physical captures.
- `timing.clock_source`: `sc64_usb_arrival`; `timing.cp0_count_hz`: the
  explicitly chosen Count frequency in Hz. `timing.records` is initially
  empty; for each completed repetition append an object with its 1-based
  `repetition`, RFC 3339 `host_start` and `host_end`, and unsigned 32-bit
  `cp0_start` and `cp0_end`. Each host timestamp is the arrival time of the
  corresponding SC64 USB message containing that Count value. Preserve the raw
  capture too. The paired intervals and stated Count frequency permit a
  per-repetition residual calculation, subject to USB delay/jitter, timestamp
  resolution and Count wrap ambiguity. A complete result needs one record for
  each repetition; this planner does not calculate or assert the ≤2% G1
  condition. The instruction-level Tick residual is a separate measurement.
- `admission_receipt` is absent in a planned manifest. After a physical run,
  its runner records `lock_path`, `holder_pid`, `acquired_at` and `released_at`
  (RFC 3339 UTC), plus `reservation_who`, `reservation_created` and
  `reservation_expires` (the reservation's Unix epoch seconds). The `who`
  must equal `run_id`; release must follow acquisition and expiration must
  follow creation. The runner holds the exclusive `acquire_sc64_lock` flock
  throughout the run. This receipt records that run's admission; this tool
  validates its shape and ordering but cannot independently verify it.

The schema identifier is distinct from the existing `g1score`
`t64.hil-manifest.v0` prompt format; this planner's manifest is not a g1score
input and no automatic conversion is provided.

## Reservation and limitations

The existing `sc64_lock.py` format has a reservation `who`, `created`, and
`expires`, but **no separate admission-ticket or run-binding field**. For v0,
the ticket is the reservation's `who`, which must equal `run_id`; choose a
unique name for each run. A live matching reservation is required. An earlier
live reservation belonging to another name is busy; newer reservations do not
block the holder. This is stricter than the one-shot lock acquisition path.
There is no separate ticket issuer: the live reservation is the v0 ticket.
When it matches the run, no earlier live reservation belongs to another name,
the lock probe is free, and the other checks pass, the planner returns 0.

The default lock is `/tmp/tensor64-sc64-supervisor.lock`; the reservation
directory defaults to that path plus `.reservations`. The existing
`T64_SC64_LOCK_PATH` and `T64_SC64_RESERVATION_DIR` overrides are honored.
The check uses a nonblocking shared `flock`, not lock-file presence or PID
metadata. Expired reservation files are ignored, never removed. Malformed or
unreadable state fails closed. This is a point-in-time observation: state can
change immediately afterward, and a missing lock file is treated as unlocked.
Success does not hold a lock, reserve the console, establish device health,
or authorize a physical run. A real runner must still follow the existing SC64
session, fresh admission and readback protocols. Existing physical runners do
not yet write this manifest receipt; their integration is separate work.

Exit codes, first detected error wins:

| Code | Meaning |
| --- | --- |
| 0 | Manifest, artifacts, reservation and lock probe passed |
| 2 | Usage, invalid manifest/schema, or other I/O error |
| 3 | Lock held, earlier reservation, or console state cannot be inspected |
| 4 | Missing, expired, or mismatched reservation identity |
| 5 | Declared input artifact missing |
| 6 | Declared input artifact SHA-256 mismatch |

`schema.json` is the embedded copy for standalone execution; after editing the
published schema, copy it here. `go test ./...` verifies the copies are equal.
