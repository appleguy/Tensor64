# Tensor64 repository workflow

This file and the repository-root AGENTS.md are the authoritative operating instructions. Older handoffs and environment maps are historical snapshots; they do not authorize other branches, checkouts, or work paths.

## Local checkout

The single local-machine checkout is:

/Volumes/NVM/AI Coding Projects/Tensor64

Use that path for all local Tensor64 work. Do not create a second clone. The repository remote is origin (appleguy/Tensor64). Main is the only branch except leased agent worktrees (AGENTS.md, owner-approved 2026-10-22): branch `agent/<lane>-<task>` in a linked worktree carrying a `lease ...` lock reason.

## Required preflight

Start every repository operation by running this from the checkout root: ./scripts/check_upstream_main_only.sh

The check contacts origin and fails closed unless every local and origin branch other than main belongs to a leased agent worktree. On main it must run in the canonical checkout; in a leased worktree it checks that worktree's live lease, lease base ancestry and tracked cleanliness only. If the check fails or the network is unavailable, do not inspect, build, edit, test, fetch, commit, push, or otherwise operate on the repository until the invariant can be verified and restored.

After a successful preflight, do all ordinary work directly on main and push commits to origin/main. Do not create topic branches or additional clones; a parallel task uses a leased worktree, integrated by rebase + fast-forward and then removed.

## Narrow subagent exception

A subagent may use a temporary branch only if the user explicitly prioritizes that branch-based subtask. Its assignment must state that the changes are to be merged into main and the branch deleted before the subagent wraps up. The parent remains responsible for integration, verification, and branch removal. The exception does not permit a second checkout to remain.

## Enforcement limits

AGENTS.md and this document communicate the policy to Codex; they are instructions, not a security boundary. The preflight script provides a repeatable check but cannot prevent an operation that bypasses it. A user-level ~/.codex/AGENTS.md can communicate a default rule in Codex contexts that load it, but remains advisory. A user-level ~/.codex/hooks.json can define a synchronous PreToolUse policy hook that denies supported shell, file-edit, MCP, and local function calls. This is a stronger global guardrail, but local hooks must be reviewed and trusted, hook errors/timeouts may fail open, and some specialized tool paths can opt out. Enterprise-managed hooks can be pinned by policy for supported Codex workflows; operating-system or executor-level restrictions are needed for broader enforcement. We have not changed the machine-wide Codex configuration in this task.

## Local verification

The Mac toolchain is ~/.local/share/n64-toolchain; Ares is /Applications/ares.app. See docs/ENVIRONMENT_MAP_MAC_2026-10-03.md for host setup and docs/ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md for the evidence limits between Ares and a physical N64.
