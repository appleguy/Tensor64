# Coordination strategy v1 (draft for 04:00 run; owner review requested)

## Problem
Agents (Claude principal + Sonnet workers, Codex/Sol, Gemini, local Qwen/OpenCode via Herdr, other Claude sessions) currently signal only by editing the cursor or appending `*_DONE` markers. Nothing notifies the coordinator; decisions needing the owner are buried in prose; routing is ad hoc.

## Proposed mechanisms (smallest viable; reuse z-agent first)
1. **Coordinator inbox** — `docs/research_notes/COORDINATOR_INBOX.md`, append-only, one line per item:
   `- <UTC> | from:<agent> | type:{DONE,BLOCKED,DECISION,FYI} | <topic> | <note/commit link>`
   Every agent's handoff ends with "append one inbox line". The hourly coordinator check reads only new lines since its last cursor stamp. Replaces scattered markers over time (keep existing markers working).
2. **Owner decision queue** — `type:DECISION` lines are batched by the coordinator into one short multiple-choice check-in (AskUserQuestion / Moshi), at most a few times per day; default action stated so work continues if the owner is away.
3. **Routing table** — a single table (in z-agent `docs/COORDINATOR_PLAYBOOK.md`) mapping task type → service/model → budget class → verification required, e.g.:
   - mechanical log/summary/test-backed code → local Qwen 125B (CPU, WRX80) via Herdr/OpenCode, or Sonnet if latency matters;
   - implementation/audits/hardware runs → Sonnet;
   - deep RSP/systems, red-team → Sol (capped; bounded sub-goals);
   - breadth builds → Gemini Flash (must pass physical/parity gate);
   - architecture decisions → principal.
   The coordinator consults it before each dispatch; owner overrides priorities via the decision queue.
4. **Herdr automatic delegation** — use `herdr agent prompt` / `start` (z-agent-herdr skill) to dispatch inbox-driven tasks to local agents (OpenCode+Qwen) with the same handoff template; results return via the inbox. No new daemon: the hourly check is the scheduler.
5. **Leases** — one registry (owner, purpose, expiry) for SC64 console, WRX80 GPU queue admission, Mac/WRX80 heavy-model slots; reaper for expired leases/orphans. Several incidents today were lease problems.
6. **Budget ledger** — per service: remaining weekly budget / reset time, noted in the cursor's owners table so the coordinator routes away from exhausted services.

## Open questions for the owner
- Priority order of workstreams for the next phase (proposed: SFT data + teacher distillation → SFT pilot → N64 port of SFT'd model; kernels/Engram in parallel).
- Which external LLM services may be used as teachers/distillation sources, and with what budget (local Qwen/GLM only, or commercial too)?
- How often to be pinged for decisions (e.g. 2× daily batches vs immediately)?

## First increment (04:00)
Create the inbox file + one-line protocol in AGENTS.md/handoff template; seed it with known pending items (SFT agent's English-only SFT sets + L90c proposal; Engram parity mismatch; data-policy conflict; SOL5 status); add routing table + budget columns to the playbook; then ask the owner the open questions in one check-in.

## Addendum 2026-10-16 17:40Z — verified delegation channels (Mac Pro)
- Herdr: `herdr agent list|read|prompt|start --kind <agy|codex|gemini|...> --pane <id> -- <args>` works; owner added allow rules for `herdr agent/pane/tab/workspace` to Claude settings. Example: agy launched in `w4:p2` with `--dangerously-skip-permissions --remote-control`.
- Codex threads: not Herdr panes. Read-only status comes from `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl` (first line = session meta incl. id/cwd). Message a thread with `codex queue --thread <uuid|name> --message <text>` (queued for its next turn). Spends the owner's Codex usage → owner OK per message class.
- Prefer launching new Codex workers inside Herdr (`--kind codex`) so the coordinator can read/prompt them and Moshi can mirror them.
