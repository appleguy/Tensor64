# Tensor64 repository workflow

This file and the repository-root AGENTS.md are the authoritative operating instructions. Older handoffs and environment maps are historical snapshots; they do not authorize other branches, checkouts, or work paths.

## Local checkout

The canonical local-machine checkout is:

/Volumes/NVM/AI_Coding_Projects/Tensor64

Interactive seats use that checkout. Code lanes work in launcher-managed worktrees; do not create manual clones or worktrees (git-flow). The repository remote is origin (appleguy/Tensor64). Main is the only long-lived branch. The leased agent worktrees of 2026-10-22 (AGENTS.md) remain retired; launcher-managed lane worktrees do not revive that manual leasing process.

## Preflight (optional)

Run this from the checkout root when you want to see the repository state: ./scripts/check_upstream_main_only.sh

The check contacts origin and reports any local or origin branch other than main. It is a status check, not a gate: a failure or an unreachable origin never stops work. Fix a stray branch only if it is yours; keep other agents' branches, worktrees and dirty files.

Interactive edits on canonical main commit only their own paths. Code lanes commit in their assigned worktrees, and the launcher lands their changes on main. Push integrated commits to origin/main.

## Launcher-managed lanes

The launcher creates a temporary branch and worktree for each code lane. At the end of the pass it rebases, fast-forwards canonical main, runs the deploy hook, and removes the branch/worktree. A landing conflict returns to the lane for resolution. Preserve unresolved work and use the launcher's documented retention procedure when it cannot land; do not leave an unexplained branch or checkout. Manual worktrees require explicit owner direction.

## Enforcement limits

AGENTS.md and this document communicate the policy to Codex; they are instructions, not a security boundary. The preflight script provides a repeatable check but cannot prevent an operation that bypasses it. A user-level ~/.codex/AGENTS.md can communicate a default rule in Codex contexts that load it, but remains advisory. A user-level ~/.codex/hooks.json can define a synchronous PreToolUse policy hook that denies supported shell, file-edit, MCP, and local function calls. This is a stronger global guardrail, but local hooks must be reviewed and trusted, hook errors/timeouts may fail open, and some specialized tool paths can opt out. Enterprise-managed hooks can be pinned by policy for supported Codex workflows; operating-system or executor-level restrictions are needed for broader enforcement. We have not changed the machine-wide Codex configuration in this task.

## Local verification

The Mac toolchain is ~/.local/share/n64-toolchain; Ares is /Applications/ares.app. See docs/ENVIRONMENT_MAP_MAC_2026-10-03.md for host setup and docs/ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md for the evidence limits between Ares and a physical N64.
