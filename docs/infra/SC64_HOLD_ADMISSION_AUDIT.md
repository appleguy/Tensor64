# SC64 hold admission audit (b-fqvur; incomplete)

This is an offline source audit, not a fence and not authorization to use the
console. The current operational hold remains in force until the owner confirms
the required physical power cycle. No change here releases or implements it.
Reviewed against local main 5e1315a06. This inventory is not a proof that all
entry points have been found.

## Existing admission and bypasses

* `scripts/sc64_lock.py`: `sc64_session` calls `acquire_sc64_lock`, then
  discovers the serial port and pings/identifies before yielding; its normal
  teardown uploads a park ROM or sends AUX reboot. The lock is exclusive
  ownership, not a hold check. Nested sessions reuse the process-global object.
  A fence must also account for teardown and concurrent threads, not just check
  immediately before the outer `yield`.
* `scripts/sc64_live.py` and `scripts/sc64_physical_harness.py` acquire the
  lock in their CLIs, but expose importable raw serial and deployer helpers.
  Callers can invoke helpers without those CLI gates. `scripts/sc64_capture.py`
  also acquires the lower-level lock directly. Numerous physical runners call
  the deployer directly; they need auditing at the actual call sites, not just
  by searching for `sc64_session` somewhere in the file.
* `scripts/sc64_aux_control.py` skips acquisition on `--no-lock` or the
  caller-controlled `T64_SC64_LOCK_HELD=1`. These are used by legitimate session
  subprocesses, but are also unverified bypasses for identify, reset and AUX.
* `scripts/setup_summercart64_macos.sh` exposes direct `usb-check` and
  `usb-update` paths, including firmware backup/update. `scripts/sc64_live.py`
  exposes cart reset, upload and other hardware operations. The official
  deployer, standalone serial/FTDI clients, older worktrees, copies of runners,
  and arbitrary programs can open the device without consulting repository code.
  Other hosts and physical operations are outside this repository's control.
* `benchmarks/n64/g3_champ16k_runtime_v1/sd_rows_card.py` USB modes initialize
  `SC64SD` inside a session even with `--dry-run`. That flag suppresses target
  sector writes; it is not offline, does not suppress preflight or teardown,
  and `--park` can upload a ROM. `usb-image` operates on an image; `device`
  mode can access a host block device and needs separate access control.
* `ops/sabi-sc64/cmd/sc64-run` inspects the flock for status and dispatches
  runners; its flock status is not an admission fence. Existing long-running
  processes and already-admitted nested sessions must be considered separately.

## Requirements for a real fence

Establish one host-wide trusted admission authority and durable hold state,
shared across worktrees, serial/FTDI and fleet runners, with serialized hold
transitions and admission through teardown. Missing, malformed, inaccessible or
ambiguous state must deny. Hold installation must have defined behavior for
already active work and concurrent/nested sessions; denial must precede device
discovery, deployer calls, preflight, and teardown. A release must require an
authenticated authorized operator's explicit confirmation of the actual owner
power cycle; a self-asserted environment variable or CLI flag is not proof.
Define the operator identity/credential and trusted state location with the
owner before provisioning; do not infer confirmation from the Bead or change
the live hold during development.

Route all in-repository hardware entry points through the authority, including
subprocess delegation without spoofable bypasses, reset and firmware paths.
Enforcement against arbitrary external tools, older checkouts and alternate
hosts requires OS/device access controls and/or a privileged broker and fleet
coordination; repository convention or a cooperative flock cannot enforce it.
Run offline tests with isolated state and mocked device/deployer for denial,
authorized/unauthorized release, errors, race ordering, nested sessions and
teardown. Do not call hardware read-only or `--dry-run` tests offline.
