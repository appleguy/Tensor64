# Herdr — can the persistent SESSION be renamed/replaced to `fleet`?

Investigation only, 2026-11-21T05:55Z, from inside pane `w9:p1` of session
`gas-city-wrx-herdr-single-20261120`. **Nothing was renamed, stopped, detached, deleted or
re-created.** Herdr 0.9.5, protocol 22.

## Verdict

There is **no rename primitive for a session**. `herdr session` supports only
`list | attach | stop | delete`; the session name is the state directory name
(`~/.config/herdr/sessions/<name>/`) plus the `--session <name>` selector and the
`HERDR_SESSION` value exported into every pane. "Renaming" therefore means stop → delete →
re-create, i.e. a migration, not a label edit.

The target name is **already taken by a running session**, so "replace the old fleet" is a
destructive swap, not a free rename.

## Live inventory (`herdr session list`)

| Session | Status | Socket | Notes |
|---|---|---|---|
| `default` | stopped | `~/.config/herdr/herdr.sock` | idle root session |
| `agent-delegate` | running | `…/agent-delegate/herdr.sock` | pid 4382 |
| **`fleet`** | **running** | `…/fleet/herdr.sock` | pid 4381 |
| `gas-city-wrx-herdr-single-20261120` | running | `…/gas-city-wrx-herdr-single-20261120/herdr.sock` | this session (GC) |
| `oc-grid` | stopped | — | socket file present, no server |
| `sco337-native` | symlink | → `fleet` | `ls -l` confirms `sco337-native -> fleet` |

## What the existing `fleet` session holds

- Workspace `wA` — label `Fleet · live agents`, 1 tab / 1 pane, focused.
- Tab `wA:t1` — label `Live fleet and subscriptions`.
- 0 recognized agents (`herdr agent list` → `agents 0`): a plain terminal pane, not an agent pane.
- `session-snapshots/`: **48** snapshots (this GC session has 6). `session delete` removes the
  whole directory, so those snapshots would be destroyed unless archived first.

## Collision and dependencies

`fleet` is not just a label — it is an **active routing target** for zagent tooling:

- `zagent/ops/fleet/herdr-acp`, `qwen_task.sh`, `local_job.sh`, `herdr_closeif_adopt.sh`
- `zagent/ops/host/root.yaml` (the process-compose root that also supervises Samba)
- `/Volumes/NVM/AI/Ops/bin/oc-delegate-managed`

If the GC session takes the name `fleet`, every one of those commands starts driving the
Tensor64/GC panes instead of the old delegate fleet. That is a behavioural change in the
fleet tooling, not a cosmetic rename.

Second dependency: `zagent/ops/fleet/herdr_claude_resume_hook.py` has
`HERDR_SESSIONS = ("claude", "agents")`. A session named `fleet` is **not** in that allowlist,
so the Claude seat-resume hook would stop firing for panes inside it.

GC-side references to the current name are confined to the workspace files
(`start.log`, `city.toml` and the `launch-*` wrappers) — `city.toml` only carries
`[session] provider = "herdr"`; the name is supplied at launch.

## Options (for lead review — none executed)

**A. Keep the current session name (recommended).** The GC panes already present as
workspace `agents` / tab `tensor64`. Cost: the owner sees a long session name in selectors.
No loss, no routing change, no hook regression.

**B. Migrate GC into a new `fleet` session.** Requires: archive the old `fleet` session
directory (48 snapshots) → `herdr session stop fleet` (kills `wA:t1`'s process) →
`herdr session delete fleet` → create `fleet` → relaunch every GC lane there, resuming
opencode sessions via `launch-* --session <id>`. Losses: the old fleet pane process and its
layout; all zagent `--session fleet` tooling silently retargets to GC; the Claude resume hook
stops applying unless its allowlist is extended to `fleet`.

**C. Rename by filesystem surgery** (copy the session dir, rewrite state, keep sockets).
Unsupported by Herdr; socket paths and pane PIDs are baked into live processes, so a running
session cannot be moved this way. Only viable stopped-and-rebuilt, which is option B with
more risk. Not recommended.

**Rollback for B:** stop the new `fleet` session, restore the archived `fleet` directory,
`herdr session attach fleet`; GC panes would then be relaunched under the old session name.

## Not changed

No session stopped, named, deleted, detached or moved; no pane, tab, workspace or agent
touched; `herdr server stop` deliberately not used. Read-only calls only:
`herdr session list`, `herdr --session fleet workspace|tab|agent list`, `herdr --skill`,
process listing, and file reads.
