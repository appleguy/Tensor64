# Recovering observation after Mac driver loss

`recover_wsl_pair.py observe` attaches to an **existing** attempt and exact Linux
PID/start-time/process-group receipt. It never starts an export, panel, trainer
or new pair. First verify the live identity on W680 and the current allocation;
supply the unchanged original owner-source SHA and deadline. The Mac observer
checks the locked host-registry lease, holds an exclusive per-attempt lock, and
stops by the original deadline plus 900 seconds. It is a finite process, not a
service or reboot task.

The helper copied to WSL probes owner records, durable outbox events, logs and
mirror reports. A second finite Linux helper holds an exclusive lock and
requests the existing owner's `CANCEL` flag 60 seconds before its original
deadline, only while PID, start time and group still match. This leaves time
for the existing `run_owned` cancellation path to retire the stage group before
the outer `timeout` kills the Python owner. The helper does not signal a PID or
claim that cancellation proves quiescence. Its own identity, source SHA and
deadline are persisted in the attempt.

Completed arm mirrors are copied over the authenticated SSH connection into
private NVM and every report-bound file is rehashed. Interrupted copies are
preserved. Terminal attempt metadata/logs/outbox are copied and checked too.
Notifications use ordinary retry/dedup state; a crash between delivery and
state save can duplicate an alert. They report durable events, not an inferred
successful SSH exit. Both arm copies plus both success events are required for
`OUTPUTS_COPIED`; owner absence and an empty 3090 compute-app list are required
before either terminal report. Any other result remains incomplete. None of
these checks measures answer correctness.

Evidence/state is under private
`teacher19-wsl-canonical/recovery/ATTEMPT/`. Read `state.json` and the actual
process identity before restarting an observer. A second live observer is
rejected by its lock. The observer does **not** release/unfence a lease or
restart Sabi: Tensor64 lead reviews the terminal result and coordinates that
handoff with lead-lite.

The reboot recovery for `t19wsl03` binds the original source SHA
`bafa4a156a6e02ea520f27f7855a932d315f9dcbeea2d81783b419bd27e52ac1`,
PID 665, start ticks 5453, PGID 664, and deadline
`2026-11-14T09:40:15.051762Z`. These are historical identities, never a reusable
launch authorization.
