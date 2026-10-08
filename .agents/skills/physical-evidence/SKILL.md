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
