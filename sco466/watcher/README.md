# SCO-466 exception-only watcher

Read-only observer for the SCO-337 native-runner lane. It runs on a timer,
writes nothing but its own state/log files, and posts **only on a state change**
to SCO-435 (an unassigned issue, so a notice cannot wake anyone).

## What it looks at

| Detector | Source (read-only) | Fires when |
| --- | --- | --- |
| `acceptance-stall` | newest `acceptance-evidence/ACCEPT-*/cases.tsv` + `pc issue get/comments/runs` | an open case row has no material transition (issue update, comment, run activity) for `SCO466_STALL_SECONDS` (default 1800) and no run is `running` |
| `deploy-failed` | newest `pc-deploy-drain-*.json`, `pc-deploy-verified.json`, `cli/current` | a drain phase is left unfinished with no deploy process, or the installed CLI payload no longer matches the last verified deploy |
| `idle-queue` | `pc agent list`, `pc issue list --status in_progress/backlog` | an `opencode_local`/`paperclip_runner` agent is `ready`+`idle` while holding eligible work with no live run, no monitor and no blocker |
| `unbound-session` | active sessions from each `backends/*/server/shared-*.json` provider + `paperclip-opencode-session-recovery/*.json` journals | a non-idle provider session has no binding journal entry for `SCO466_UNBOUND_SECONDS` (default 180) of continuous observation |

Each observation carries its own fingerprint, which includes the offending
issue/run/attempt/session identity, so a changed identity is a new exception
while an unchanged one is suppressed twice over: locally in `runtime/state.json`
and again by the `pcc` posting key
(`sha256("sco466|<postSerial>|<sorted fingerprints>")`).

When an announced exception disappears for `SCO466_RESOLVE_AFTER` seconds
(default 900) the watcher posts one `progress` notice and drops the entry.

If any required source is unavailable the run logs `degraded:true` and posts
nothing at all - a missing source is never treated as "the exception cleared".

## Safety properties

- No inference, no model call, no Python: POSIX `sh` + `jq` + read-only CLI GETs.
- Never restarts Paperclip, redeploys, steers an agent or repairs anything.
- Only publishes to SCO-435 through `bin/pcc`; it never changes issue state.
- `pc`/`pcc` are invoked under `env -i`, so in-run `PAPERCLIP_*` agent variables
  never reach the CLIs.
- Provider credentials are read into a `curl` stdin config; they never appear in
  argv, output or logs.
- One run at a time via `flock`; a tick that collides with a running tick exits
  quietly.
- Every run appends exactly one JSON receipt line to `runtime/watcher.log`.

## Tests

`./test-sco466-watcher.sh` runs 3 positive, 3 negative, a suppressed-repeat and
a resolution fixture against fake `pc`/`pcc`/`curl` binaries and a frozen clock.
Nothing outside the temporary fixture directory is touched.
