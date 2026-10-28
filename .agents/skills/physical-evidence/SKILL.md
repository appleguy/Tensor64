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
- Since 203ef3d, `scripts/sc64_live.py` checks the main-only guard once at session start and pins helpers under
  `capture/pinned/` with `pin.json`. Mid-session repository changes no longer invalidate the SRAM read through that
  old per-helper guard. Before each new session, pin the exact ROM and every source or helper actually executed by
  that session to a committed revision or a captured byte digest. Stop on a dirty, unpinned run input. Dirty tracked
  files elsewhere in the shared main checkout do not block a pinned session; do not clean, stash, or commit another
  agent's edits to make the checkout globally clean. Never hold the console lock for Git work.
  The older per-helper policy lost A2 captures `20261022T134209Z_r2_D` and `20261022T140022Z_r1_P2`; retain them as
  infrastructure failures, not evidence of current helper behavior.
- Keep such sessions as infrastructure FAILs in the results note; never re-score them from the USB log alone.
- A strict replay mismatch can be an oracle-input defect: overlap WG/WU weights use 192-row RSP chunks, while the CPU
  replay needs original full-matrix tiling (296d6377). Preserve the original failure and raw SRAM; re-verify into a
  separate derived directory with the exact corrected input recorded. A derived PASS does not create a new capture
  or additional replication. See `docs/research_notes/2026-10-22_codesign_cutover_triage_v1.md`.
