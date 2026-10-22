---
name: physical-evidence
description: Use when analyzing, capturing, validating, or documenting actual Nintendo 64 SummerCart64 hardware runs and telemetry.
---
# Tensor64 physical evidence

Physical measurements are the timing authority; Ares traces and host tests are
NOT equivalent. Read `AGENTS.md`, `docs/CODESIGN_EXECUTION_CURSOR.md` and
`docs/PHYSICAL_N64_BENCHMARK_LADDER.md` first.

Use the Mac Pro single-writer physical controller, observe SC64 locking and
power-cycle requirements, and keep failed or incomplete runs distinguishable.
Do not touch a running capture without coordination. Before repository access
run `scripts/check_upstream_main_only.sh`.

Preserve raw save files, ROM/ELF hashes, toolchain versions, hardware revision,
UTC capture timestamp, extractor, parameters, console state and uncertainties.
Never infer physical timing from simulated or host results. Future private
capture payloads must not be committed to GitHub; historical tracked evidence
is a legacy exception, not permission to add more.

## Console session hygiene (MEASURED-PHYS, 2026-10-22)
- The main-only guard runs before every `scripts/sc64_live.py` helper, including the post-run SRAM read, not just at
  session start. A tracked edit in the canonical checkout or the authorized agent worktree, or local main ahead of
  origin, mid-session turns a guest `STATUS passed` into a strict FAIL with SRAM lost, and the next session fails at
  setup. The error says "isolated worktree" even when the dirty file is in canonical. Before a batch: commit + push,
  give workers no turn; batch scripts re-check `git status --untracked-files=no` in both trees per session.
  Evidence: A2 captures `20261022T134209Z_r2_D`, `20261022T140022Z_r1_P2` (heldout_x5_v6_a2moe).
- Keep such sessions as infrastructure FAILs in the results note; never re-score them from the USB log alone.
