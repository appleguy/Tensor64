# SC64 hold admission audit (b-fqvur; incomplete)

This is a **partial managed-scope patch**, not a universal fence and not
authorization to use the console. The current operational hold remains in force
until the owner confirms the required physical power cycle. Nothing here
provisions or changes live state. Reviewed against local main 5e1315a06; this
inventory is not a proof that all entry points have been found.

## Local patch and limits

`sc64_lock.acquire_sc64_lock` now holds a shared admission guard from before
fleet lease and device preflight through teardown and release. A hold transition
takes its exclusive guard and waits for already-admitted work to finish. Both
are host-local; a hold is effective when the transition commits, not when a
transition starts waiting. A denied/missing/invalid state fails closed, and
admission-lock contention is bounded by the remaining `wait_timeout`. Nested
same-thread sessions reuse the outer guard; cross-thread nesting is rejected.
Priority lease preemption is retained only when a separate immediate admission
check succeeds; it is intentionally suppressed while the hold is active, the
state is untrusted or a transition blocks that check.

The proposed fixed authority directory is `/var/db/tensor64/sc64`; its
ancestors, state, guard inode and owner public key must be root-owned and not
group/world writable. There is no runner environment override. Missing state
denies access; this patch deliberately contains no live provisioning. Hold
generations are random, and release requires a trusted-admin transition plus an
RSA/SHA-256 owner signature over canonical JSON containing exactly the current
generation, action `owner-confirmed-power-cycle`, and an evidence reference.
An old signature cannot be replayed for a new generation; changing the
generation or evidence invalidates it. The owner signing key and how the owner
verifies the physical event are operational trust dependencies. Root can
replace trust anchors or roll back state; host compromise and rollback are not
prevented. Do not use a receipt or provision a key until the lead/owner agrees
on custody and the real confirmation process.

The transition implementation is not a completed crash-durability protocol:
`os.replace` publishes the new state before directory `fsync`. An error or
interruption at that boundary can leave the transition outcome ambiguous,
including a published release despite an error return. This is an unresolved
fail-closed requirement, not production-ready release behavior.

The shared guard only protects callers using the modified lock module. It does
not yet fence the raw/no-lock, firmware, external or old-worktree paths listed
below. Those must remain subject to the existing manual hold. Legacy lock tests
that assume an admitted console need isolated test state and mocks; do not run
those tests against live state or a real console.

## Existing admission and bypasses

* `scripts/sc64_lock.py`: `sc64_session` calls `acquire_sc64_lock`, then
  discovers the serial port and pings/identifies before yielding; its normal
  teardown uploads a park ROM or sends AUX reboot. Previously the lock was
  exclusive ownership only; the new managed admission guard covers preflight,
  nested same-thread sessions and teardown.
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
