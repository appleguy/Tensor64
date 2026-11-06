# T-18 Live HIL Contract (frozen)

Status: FROZEN for the first physical A/B/A via `hilplan run --live` and the nightly
SC64 bench routine. Changes after freeze require a new contract revision and a note in
the run bundle. Paperclip issue T-18 (handle `472844eb3573e9512ec997c1e6436567`).

## 1. Scope

- First physical A/B/A through `hilplan run --live`, bundle self-attached via
  `hilplan report --post`.
- Arms: known-delay fallback pair (SCO-303 arms blocked on T-68/SCO-292 P1).
  - `base`: `CALIBRATION_AUTORUN_DELAY_MS=0`
  - `delay`: `CALIBRATION_AUTORUN_DELAY_MS=1000`
  - Order A/B/A = base, delay, base; 1 block.
- Expected delta: delay arm slower by ~1000 ms; certified band per block
  `delta ∈ [700, 1300] ms`.
- Nightly bench: single control metric (section 6), pinned baseline, drift-only
  reporting, skip-when-busy.
- All results labeled **UNCLEAN** with residual list (section 10). Simulation never
  substitutes for physical timing.

## 2. Arm ROMs (pinned by SHA, not by path or git tracking)

Built at canonical commit `5ed7d5ec` (ancestor of run-time HEAD; the run-time HEAD is
recorded in the bundle and disclosed — build-vs-run commit difference is a residual,
not a gate failure).

| arm | path (canonical repo) | sha256 | rom_build_id | bytes |
|---|---|---|---|---|
| base | `benchmarks/n64/t18_ab_base_delay0.z64` | `25819d752dfc3f37a8e289db5487474415fa4cbcf4d2a6804f51b9e89e1dcbbd` | `t64rom1:25b87f26c089cb29ebdcf7e8` | 1,294,336 |
| delay | `benchmarks/n64/t18_ab_delay1000.z64` | `81094a3def28bb2d106350763038fcc66b1d31bcd6dcc8dbfb09e6ba98d8862a` | `t64rom1:f5271186cba6af87d9beec8b` | 1,294,336 |

Build recipe (deterministic, verified):
`MODEL_RESOURCE_OVERLAP=1 MODEL_HARDWARE_TELEMETRY=1 SC64_DEV_RELAUNCH=1
CALIBRATION_AUTORUN_DELAY_MS={0|1000} ROM_BUILD_ID=t64rom1:<24hex>`.
`SC64_DEV_RELAUNCH=1` is mandatory (bench.c calls `t64_crash_recovery_install()`
unconditionally in the overlap branch).

**Disclosure (residual):** the two arm ROMs differ by a mechanical 64-byte link shift
plus the delay constant; the runtime in-stream verification is the real certification.
Arm SHAs are pinned in the manifest and re-hashed at validation and report time.

## 3. Metric contract — A/B/A (frozen)

The arm ROMs are resource-overlap builds. Primary metric per arm observation:

- **value** = host wall-clock `t(DONE) − t(BOOT)` in ms, where both timestamps are the
  hilplan RFC3339Nano host stamps on the passively drained debug stream lines.
- **Direction:** delay arm must be slower (larger wall time) than base.
- **Per-block delta gate:** `delta(delay, base) ∈ [700, 1300] ms` for every block.
  All blocks in-band → in-band "certified" (exit 0); any out-of-band → "drift"
  (exit 1).

### Gate lines (exact, from `benchmarks/n64/bench.c` resource-overlap branch)

Per arm observation the stream must contain, in this order:

1. `META,rom_build_id=t64rom1:<24hex>` — precedes BOOT (hardware_telemetry.c:203-204).
   Must match the pinned arm build id.
2. BOOT = `T64LIVE,BOOT,usb=..,emu=..,recovery_kind=..,recovery_held=..`
   (bench.c:3186-3196).
3. delay arm only: `T64LIVE,CALIBRATION_AUTORUN_DELAY,ms=1000` (bench.c:3433).
   **Hard gate:** the base arm stream must NOT contain the string
   `CALIBRATION_AUTORUN_DELAY` at all.
4. `META,schema=16,kind=resource_overlap,overlap_revision=3,` (bench.c:3506-3509).
5. `STATUS,resource_overlap,passed` (bench.c:3522).
6. `T64BENCH,RESOURCE_OVERLAP_DONE,1` (bench.c:3524).
7. DONE = `T64BENCH,DONE` (bench.c:3526). If `T64BENCH,INCOMPLETE` appears instead,
   the observation is incomplete.

Tick corroboration (≈46,875,000 ±14,062,500 ticks) lives in SRAM binary
(`TICKS_READ` BE32 at live+28), not in the stream; it is best-effort from the capture
readback and disclosed as a residual when absent. It is not a gate.

### Timing discipline

During each observation window the host performs **zero** host-originated AUX/SRAM
commands. The debug stream is drained passively (host timestamping only). Completion is
observed via the stream (prior full run ≈ 67 s wall; default drain window 600 s).
On DONE the drain is terminated (SIGTERM; nonzero child rc expected and acceptable).

## 4. Transport (frozen)

- `--live` on `run` (mutually exclusive with `--mock`).
- hilplan never holds the console flock. It creates a reservation `who=<run_id>`
  (≤ 60 min) using the exact `sc64_lock.py` reservation format
  `{who, created, expires, expires_local}` (temp+replace), performs its own
  fail-closed read-only reservation inspection after creating (a fresh reservation
  never conflicts with itself), and releases it deferred on every exit path.
- Each device subprocess (`sc64_live.py upload/debug`, `sc64_capture.py`) acquires and
  releases the flock one-shot itself. All subprocesses get env
  `T64_SC64_RESERVATION_NAME=<run_id>` so any blocking reservation path honors it.
- Per-arm pipeline:
  1. Admission recheck (lock free + no conflicting live reservation; loss → partial).
  2. Heartbeat file: advisory, immediate write + 10 s ticker, atomic tmp+rename,
     contents run_id/host/pid/process-start/state/utc.
  3. `sc64_live.py upload <rom> --reboot --label <n>` (logged to `upload-<n>.log`).
  4. `sc64_live.py debug --seconds 600` — hilplan reads piped stdout, stamps each line
     `<RFC3339Nano> <line>` into `stream-<n>.log`, watches for the DONE gate.
  5. On DONE: SIGTERM the drain (nonzero rc expected). Window expiry without DONE →
     observation incomplete.
  6. `sc64_capture.py --rom --elf --build-flags --output-root <dest>/captures
     --label <n>` — bundle dir printed as last stdout line; hilplan records
     `captures/<bundle>/metadata.json` path + SHA. The report's file+SHA recheck then
     applies unchanged.
  7. Parse gates from `stream-<n>.log`.
- Guard preflight (before reservation): run `scripts/check_upstream_main_only.sh`
  itself; rc 2 (offline) → retry once with `T64_OFFLINE_PREFLIGHT=1` and record
  `guard_mode=offline` in run metadata (disclosed in bundle); any other failure aborts
  fail-closed. The offline env is propagated to subprocesses only when offline mode
  was used. Subprocesses pin HEAD + guard text into the capture, so offline mode is
  self-documenting in the bundle.
- No automatic RESET or power cycle. Recovery (remote relaunch, RESET, power cycle) is
  a human action.

## 5. Exit table (matches HIL_SERVICE_DESIGN.md)

0 complete+passed · 1 scored failure/drift · 2 invalid contract/IO · 3 busy/human-active
skipped · 4 ticket absent/expired/mismatch · 5 missing input · 6 SHA mismatch · 7
partial · 8 attachment failed (retry attachment only) · 9 insufficient baseline
unscored.

## 6. Nightly metric (frozen)

- Single control metric = **median of the non-`variant=3` `T64RSP,SAMPLE` tick
  values**, unit ticks, direction lower. Gate `T64RSP,DONE,ok=1`.
- Sample count (verified from `benchmarks/n64/rsp_stopwatch_probe/main.c`): 108 total
  SAMPLE lines = 12 variant=3 (4 fixtures × 3 phase-0) + **96 control samples**
  (4 fixtures × 2 arms × 3 lengths × ABBA{0,arm,arm,0}).
- Explicitly **not** labeled ms/token or PI rate.
- Verdict: mean of the three per-run values vs the pinned baseline median; > 5%
  worse → drift.
- 14-night rolling baseline is the long-term scheme only (median of three per night,
  min 7 eligible nights, never include tonight, reset on pin/env change).

## 7. Pinned baseline (frozen)

- Established once via `hilplan baseline pin <run-dir>` from a verified setup nightly
  run (live, complete, 3 observations, SHA recheck passed).
- Stored at `<hil-root>/baselines/<romsha256>.json` with values, median, source run.
- `report` auto-looks up the baseline for the bundle ROM SHA (or `--baseline`
  override). No baseline file → `insufficient_baseline`, exit 9, silent (no post).
- `pin` fails if the file already exists unless `--force`.

## 8. Admission and lock rules

- SC64/console only under the existing exclusive admission: reservation + per-call
  flock via the `sc64_live.py`/`sc64_capture.py` one-shot lock.
- hilplan never steals, releases, or edits another party's reservation; inspection is
  read-only and fail-closed.
- Zero lock leaks: after every run (complete, partial, or skipped) the console lock is
  free and no reservation owned by the run remains. This is an acceptance criterion
  checked after each physical run.

## 9. Nightly routine rules

- Paperclip routine, v1 nightly manifest (kind `single`, 3 blocks, order `[cal]`).
- Pacific time; skip with a logged reason when the console is busy or a human session
  is active (exit 3 path).
- Reports only on drift or failure (or skip reason); quiet on clean.
- No overlapping runs (single schedule, reservation enforced).

## 10. Residuals and labels

- All bundles UNCLEAN.
- Residual list per bundle: build-vs-run HEAD difference (ROMs pinned by SHA at
  `5ed7d5ec`), 64-byte inter-arm link shift, offline guard mode (when used), SRAM tick
  corroboration absent from stream (best-effort readback only), single-block A/B/A
  (no repeated blocks), host NTP-dependent wall-clock stamps (passive drain, no
  host-originated commands during window).
- Bundles stay private under `/Volumes/NVM/Tensor64-Private/working/hil/`; issue
  documents get `index.md` only.
