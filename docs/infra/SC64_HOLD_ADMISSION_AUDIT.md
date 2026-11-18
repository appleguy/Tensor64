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
Forked children cannot reuse or unwind a parent's session: they must not run
its teardown, release its fleet lease, or unlock its inherited descriptors.
An offline fork test covers a child created while another thread holds the
session-state mutex. This does not govern arbitrary raw device access in a
forked child, which still requires OS-level enforcement.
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

Transitions durably create a pending marker before replacing state. Admission
rejects any pending marker, including after a replacement or sync failure;
there is deliberately no automatic recovery. State is synced before marker
removal, which is the commit point. A failure to sync the directory after that
removal is treated as a committed transition: a crash may restore the marker,
which denies admission, or retain the committed state. This ordering is tested
with injected failures, not validated by a power-loss test. Failure to create
the initial marker means no transition has committed; in particular an attempted
new hold on an already released state cannot be guaranteed installed if storage
is unwritable. Manual operational hold remains necessary in that case.

The shared guard protects the modified lock module and the specific AUX, raw
serial and deployer helpers described below. It does not yet fence direct
deployer calls, firmware setup, external or old-worktree paths. Those must remain
subject to the existing manual hold. Legacy lock tests
that assume an admitted console need isolated test state and mocks; do not run
those tests against live state or a real console.

## Existing admission and bypasses

* `scripts/sc64_lock.py`: `sc64_session` calls `acquire_sc64_lock`, then
  discovers the serial port and pings/identifies before yielding; its normal
  teardown uploads a park ROM or sends AUX reboot. Previously the lock was
  exclusive ownership only; the new managed admission guard covers preflight,
  nested same-thread sessions and teardown.
* `scripts/sc64_live.py` and `scripts/sc64_physical_harness.py` acquire the
  lock in their CLIs. `sc64_live.py`'s `RawSC64Serial`, `deployer_list` and
  `deployer_cmd` also acquire an admission guard when called independently;
  these remain cooperative APIs, not an OS-level restriction. Other helper
  and direct-deployer call sites remain to be checked. `scripts/sc64_capture.py`
  also acquires the lower-level lock directly. Numerous physical runners call
  the deployer directly; they need auditing at the actual call sites, not just
  by searching for `sc64_session` somewhere in the file.
* `scripts/sc64_aux_control.py` skips a new exclusive device lock on `--no-lock`
  or `T64_SC64_LOCK_HELD=1` only when passed the direct parent's live lock file
  descriptor and matching owner metadata; it reuses the parent's inherited hold
  guard after checking the guard inode and state. Offline tests reject flags
  alone, a different device or guard inode, and a grandchild inheriting the
  descriptors; they exercise delegated teardown while a transition is waiting.
  This is
  cooperative delegation, not a hostile-process boundary: lock-path overrides,
  writable lock metadata and direct device access require OS/broker enforcement.
  Non-updated legacy callers using `--no-lock` without passing both descriptors
  now fail closed. Other independently acquired helper guards may still fail
  closed when a hold transition is waiting; this is not an OS broker.
* `scripts/setup_summercart64_macos.sh` exposes direct `usb-check` and
  `usb-update` paths, including firmware backup/update. `scripts/sc64_live.py`
  exposes cart reset, upload and other hardware operations. The official
  deployer, standalone serial/FTDI clients, older worktrees, copies of runners,
  and arbitrary programs can open the device without consulting repository code.
  Other hosts and physical operations are outside this repository's control.
* Concrete in-repository direct-call boundaries still needing conversion or
  explicit containment: `scripts/step0_console_sanity.py:discover_ports`,
  `scripts/run_engram_microbench_physical.py:discover_ports`, and
  `scripts/run_pi_timing_v2_write_physical.py:discover_ports` call deployer
  `list` directly. Their shown `main` paths call them inside a session, but
  calling those importable helpers separately bypasses that session. Likewise,
  `scripts/sc64_physical_harness.py:cmd_upload` and `cmd_capture` depend on the
  CLI acquiring its lock; importing them bypasses that CLI. Direct `subprocess`
  invocations in physical runners cannot be globally fenced by the Python
  helper changes. Treat these as an inventory of examples, not a complete
  allowlist of managed paths.
* `benchmarks/n64/g3_champ16k_runtime_v1/sd_rows_card.py` USB modes initialize
  `SC64SD` inside a session even with `--dry-run`. That flag suppresses target
  sector writes; it is not offline, does not suppress preflight or teardown,
  and `--park` can upload a ROM. `usb-image` operates on an image; `device`
  mode can access a host block device and needs separate access control.
* `ops/sabi-sc64/cmd/sc64-run` inspects the flock for status and dispatches
  runners; its flock status is not an admission fence. Existing long-running
  processes and already-admitted nested sessions must be considered separately.
* Pinned helper/dependency lists in `scripts/run_rdram_probe_physical.py`,
  `benchmarks/n64/synthetic_token_pipeline_v1/build.py`, and
  `benchmarks/n64/q6_integrated_probe/build_decoded_reuse.py` predate the new
  `sc64_hold.py` import. They need coordinated pin/receipt updates and offline
  regression testing before any such runner is used; existing frozen artifacts
  are not silently rewritten here.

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
