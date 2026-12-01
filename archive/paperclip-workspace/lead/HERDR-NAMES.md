# Herdr naming record — workspace/tab/agent (owner-authorized UI rename)

Recorded 2026-11-21T05:22Z from inside my own Herdr pane by agent `tensor64`
(Gas City Studio `tensor64-lead`). Scope: my live agent + tab + the workspace that hosts me.
No panes closed, moved or split; no agent restarted; no other agent renamed or prompted;
no repo, Beads, GPU or service action.

## Environment (verified, not assumed)

- `HERDR_ENV=1`; `herdr 0.9.5` at `/opt/homebrew/bin/herdr`; `herdr status` → server running,
  endpoint compatible, socket `~/.config/herdr/sessions/gas-city-wrx-herdr-single-20261120/herdr.sock`.
- My injected caller context: `HERDR_WORKSPACE_ID=w7`, `HERDR_TAB_ID=w7:tF`, `HERDR_PANE_ID=w7:pF`;
  `herdr agent get w7:pF` → opencode session `ses_1a4cf397…`, terminal title
  `OC | Tensor64 lead orientation checkpoint` (this conversation).
- Command groups documented by `herdr --skill` + `herdr agent|tab|workspace`:
  `herdr agent rename <target> <name>|--clear`, `herdr tab rename <tab_id> <label>`,
  `herdr workspace rename <workspace_id> <label>`. Agent names must match
  `[a-z][a-z0-9_-]{0,31}` and be unique among live agents.

## Before

| Object | ID | Label / name |
|---|---|---|
| Workspace (mine) | `w7` | `gas-city-wrx-herdr-single-20261120` (long; 8 tabs, 8 panes) |
| Tab (mine) | `w7:tF` | `s-gcwhs2-372` |
| Agent (mine) | pane `w7:pF` | **unnamed** — none of the 12 live agents had a name |
| Other workspace | `w6` | `fleet` (4 tabs, 4 panes, UI-focused, first position) |

Uniqueness checked before mutating: `herdr agent list` showed `name = None` for all 12 agents,
so `tensor64` was free; no workspace was labelled `agents`; no tab was labelled `tensor64`.

## Commands run (exact, in this order)

```bash
herdr agent rename w7:pF tensor64       # ok -> name "tensor64"
herdr tab rename w7:tF tensor64         # ok -> label "tensor64"
herdr workspace rename w7 agents        # ok -> label "agents" (no "fleet-agents" fallback needed)
```

## After (verified by re-listing live state)

| Object | ID | Label / name |
|---|---|---|
| Workspace (mine) | `w7` (unchanged) | `agents` |
| Tab (mine) | `w7:tF` (unchanged) | `tensor64` |
| Agent (mine) | pane `w7:pF` | `tensor64` — `herdr agent get tensor64` resolves to
  `w7:pF` / `w7:tF` / `w7`, status `working` |
| Other workspace | `w6` | `fleet` — **distinct**, untouched |

IDs did not change; only labels/names did. `HERDR_PANE_ID`/`HERDR_TAB_ID`/`HERDR_WORKSPACE_ID`
still resolve as `w7` / `w7:tF` / `w7:pF`, so this pane's caller context is intact.

## Is the short `fleet` workspace distinct?

Yes. `w6` = label `fleet`, 4 tabs / 4 panes, currently UI-focused and numbered 1; `w7` = label
`agents`, 8 tabs / 8 panes, numbered 2, hosting this session. Different workspace IDs, different
panes, nothing shared. `fleet` is the only other workspace in this server session.

## Remaining names for the fleet lead (unchanged by me)

Workspace `agents` (`w7`) — tab label ↔ tab / pane ↔ agent (all agents unnamed):

| Tab | ID | Pane | Agent status / terminal title |
|---|---|---|---|
| `s-gcwhs2-372` → `tensor64` | `w7:tF` | `w7:pF` | `tensor64`, working — Tensor64 lead (mine) |
| `s-gcwhs2-83` | `w7:t1` | `w7:p1` | done — `GC-RESUME-4 recovery check` |
| `s-gcwhs2-250` | `w7:t8` | `w7:p8` | working — `Integration smoke test reply` |
| `s-gcwhs2-306` | `w7:tA` | `w7:pA` | done — `OpenCode` |
| `s-gcwhs2-323` | `w7:tB` | `w7:pB` | working — `Web ZFS dispatch incident` |
| `s-gcwhs2-327` | `w7:tC` | `w7:pC` | working — `AO agent identity incident` |
| `s-gcwhs2-334` | `w7:tD` | `w7:pD` | working — `Local inference resource contention` |
| `s-gcwhs2-277` | `w7:tE` | `w7:pE` | done — `STUDIO-DEEPSEEK-READY smoke test` |

Workspace `fleet` (`w6`) — distinct, untouched: tabs `s-gcwhs2-1` (`w6:t1`/`w6:p1`,
`WRX-HERDR-DEEPSEEK-OK smoke test`, done), `s-gcwhs2-59` (`w6:t2`/`w6:p2`,
`WRX-HERDR-SABI-OK pilot smoke test`, idle), `s-gcwhs2-75` (`w6:t3`/`w6:p3`,
`task_lifecycle.go orphan recovery ass…`, done), `s-gcwhs2-81` (`w6:t4`/`w6:p4`,
`isolated_db.go hazards for REVIEW-DB-3`, done). All four agents unnamed.

Notes for whoever finishes the naming pass:
- Agent names are the only Herdr-enforced-unique namespace; `tensor64` is now taken.
  Suggested non-colliding role names for the rest: `resume4`, `integration-smoke`, `zfs-dispatch`,
  `ao-identity`, `inference-contention`, `studio-smoke`, plus one for `s-gcwhs2-306`.
- Tab labels and workspace labels are free text (not enforced unique); avoid reusing `tensor64`
  or `agents`.
- Renaming does not disturb a working agent, move focus, or change pane/tab/workspace IDs.
- `herdr workspace close`, `tab close`, `pane move` and `agent start` were deliberately not used.

## Addendum — after the city drained sessions (2026-11-21T05:26Z)

The city reload drained the session set; this conversation was woken with the **same native
OpenCode session id** `ses_1a4cf397bcf844cebf0f4935fd300f38` but in **new Herdr objects**.
Everything above (`w7`/`w7:tF`/`w7:pF`, and the `w6`/`w7` layout table) is **historical**:
those workspaces no longer exist in this server session.

### Current live layout (whole server, verified)

| Object | ID | Label / name |
|---|---|---|
| Workspace (mine) | `w9` | `agents` (was `gas-city-wrx-herdr-single-20261120`) |
| Tab (mine) | `w9:t1` | `tensor64` (was `s-gcwhs2-372`) |
| Agent (mine) | pane `w9:p1` | `tensor64` |
| Other workspace | `w8` | `~` — not mine, untouched |

Live agent count in this server session: **1** (mine). `name` was `None` before this pass, so
`tensor64` was free; no workspace was labelled `agents`; no other tab existed. Nothing to collide with.

Exact chat location: workspace `w9` (`agents`) → tab `w9:t1` (`tensor64`) → pane `w9:p1`
(agent `tensor64`), opencode session `ses_1a4cf397bcf844cebf0f4935fd300f38`, terminal title
`OC | Tensor64 lead orientation checkpoint`, cwd
`/Volumes/NVM/AI_Agent_Runtime/workspaces/lead/gas-city-wrx-herdr-single-20261120`,
socket `~/.config/herdr/sessions/gas-city-wrx-herdr-single-20261120/herdr.sock`.

### Commands run (exact, in this order)

```bash
herdr agent rename w9:p1 tensor64        # ok -> name "tensor64"
herdr tab rename w9:t1 tensor64          # ok -> label "tensor64"
herdr workspace rename w9 agents         # ok -> label "agents"
```

Verified after: `herdr agent get tensor64` → `w9` / `w9:t1` / `w9:p1`, status `working`;
`herdr tab list --workspace w9` → one tab `w9:t1` label `tensor64`;
`herdr workspace list` → `w9 agents` (1 tab, 1 pane) and `w8 ~`;
`HERDR_WORKSPACE_ID`/`HERDR_TAB_ID`/`HERDR_PANE_ID` still print `w9`/`w9:t1`/`w9:p1`.
IDs unchanged by the rename; only labels/names changed.

No other lane, tab, pane, agent or workspace was renamed, started, restarted, moved or closed.
The eleven remaining GC lane names (`wrx-deepseek-1..4`, `wrx-sabi-1..4`, `flux-qwen-1`,
`studio-1`, `studio-2`) are **not applied**: those sessions were drained, no tabs exist for them
in this server session, so there is nothing to map onto and nothing was guessed.
