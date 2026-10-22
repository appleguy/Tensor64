# Co-design Lead swap: Claude Code (Sonnet 5.5 xhigh) -> Codex `gpt-6.1-sol` medium (plan v1, 2026-10-22 ~4:15 PM PDT)

Owner (verbatim, ~4:0x PM PDT 2026-10-22): "Codex brake should be cancelled / not exist. In fact, let's move you to be a Codex Sol 6.1 Medium job.
Do this carefully so nothing is lost or out of sync." + "You can update or modify the scripts as needed to support the Codex swap."
Authorizes: Codex spend for this Lead (re-read before launch), script changes under z-agent `ops/fleet`.

## Cutover steps (shadow first; one writer at a time)
1. **Prepare** (Claude, done in order): cursor owner-ask row; Claude memory copied to `/Volumes/NVM/Tensor64-Private/working/codesign_lead_memory/`
   (Codex does not load Claude memory); this plan; launcher `zagent_launch_codex_lead.sh` (z-agent `ops/fleet`).
2. **Shadow**: launch Codex (`codex --remote unix://`, `-m gpt-6.1-sol`, effort medium, no `-p lean`) in a new tab of workspace wA, Herdr name
   `t64-codesign-codex`. It reads the cursor, this plan and the memory copy, verifies live state, and writes `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/codex-shadow/READY.md`
   (what it understood, gaps, questions). **It writes no tracked file, dispatches nothing, sends no peer message** until told "go".
3. **Cutover** (Claude): final handoff commit (cursor + log), confirm no Claude-owned background task, `herdr agent rename` the Claude pane to
   `t64-codesign-claude-retired` and the Codex pane to `t64-codesign`, send "go" through zagent_peer.py, tell peers the new address.
4. **After**: Claude pane stays idle (not closed) until the owner confirms Codex works; rollback = rename back, Claude `--resume`. The Codex Lead
   reads `herdr agent read t64-codesign-claude-retired` once for stray messages sent to the old name.

## What a Codex Lead does differently (map from the Claude tool set)
| Claude Code | Codex Lead |
|---|---|
| `SendMessage` / `ListAgents` | `printf '%s' TEXT \| python3 /Volumes/NVM/AI_Coding_Projects/zagent/ops/fleet/zagent_peer.py NAME --stdin --from t64-codesign` (codex peers get `codex queue --thread`); `herdr agent list`; `herdr --session S agent read\|wait NAME`; never `herdr agent prompt`. Peers reach YOU the same way. |
| `AskUserQuestion` | selector if the Codex harness offers one (up to 4 questions); otherwise the same compact multiple-choice list in the reply, "(Recommended)" first. Never a prose question. |
| `Agent` / `Workflow` subagents | none; delegate with `zd send --auto <class>` (agy Flash, Qwen, ChatGPT within the cap of 2 threads); Codex dispatch is open (brake cancelled by owner). Claude workers still need `--owner-approved 'words'`. |
| Auto-memory | the copy in `Tensor64-Private/working/codesign_lead_memory/` (read MEMORY.md at restart; edit there) |
| `/goal` + Stop hook | none active (owner cleared it ~3:5x PM). Codex `/goal` or `herdr-goal self FILE` if the owner sets one. |
| `zagent-self-clear` | **Claude-only today.** Follow-up WP1 below. Until then: write cursor + log at ~60% of the context window and ask the owner (or zagent-lead) for a relaunch with `zagent_launch_codex_lead.sh`. |
| Claude Docs progress page | only when the owner asks; reports as HTML via `ops/tools/owner_report.py publish` (as for the panel report) |
| `PushNotification`, file cards | Moshi hooks in `~/.codex/hooks.json` already mirror state; for a file use an owner-report page link |
| `Bash` timeout wrappers | there is no `timeout` command on this Mac; use the harness timeout or `until CHECK; do sleep 5; done` |

Same for both: `~/.codex/AGENTS.md` is the same symlinked guidance file as `~/.claude/CLAUDE.md`; skills load from `~/.agents/skills` (all `z-agent-*`) and the repo `.agents/skills`;
repo `AGENTS.md`; the cursor, log and ledger in `docs/research_notes/`; the n64-research skills by path.

## Traps found while preparing
- The shell env of a Claude session can carry a stale `HERDR_PANE_ID` (mine said `w1:pJ`, the real pane is `wA:p1`); `zagent-self-clear` uses it. Resolve the pane with `herdr pane current`.
- Codex project trust is keyed by the resolved path; the existing entry is `/Volumes/NVM/AI Coding Projects/Tensor64`, the real path is `/Volumes/NVM/AI_Coding_Projects/Tensor64`. The launcher calls zd's `trust_codex_cwd` first.
- Console batch runners wait for a clean tracked tree: commit cursor/log edits at once (pathspec), never leave them dirty.

## Follow-up work packages (script changes the owner authorized)
- WP1 `zagent-self-clear.sh`: Codex branch (detect `codex` in the pane; write the restart prompt to the restart-prompts folder; exit the old codex, relaunch with the launcher keeping model, effort, tab label and Herdr name). Test on a throwaway Codex pane first.
- WP2 `zagent_relaunch_lead.py` / watchers: skip a pane whose agent is Codex instead of failing "no claude process".
- WP3 roster/watchers that assume Claude Leads (zagent-lead owns the list; asked 4:1x PM).
