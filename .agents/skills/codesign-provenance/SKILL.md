---
name: codesign-provenance
description: Use when calibrating Tensor64 codesign simulation, comparing workloads, training candidates, or evaluating held-out hardware correlation and result provenance.
---
# Tensor64 codesign provenance

Read `docs/CURRENT_PROGRAM_STATUS.md` and
`docs/CODESIGN_EXECUTION_CURSOR.md` before changing model assumptions.
Keep separate axes for physical-console measurements, Ares emulation, host
benchmarks, simulator predictions, and trained-model quality.

Record simulator code revision, calibration dataset asset IDs and digests,
feature-domain coverage, extrapolation flags, held-out validation, confidence
intervals, hardware source and numerical contract for every derived result.
Do not optimize to one workload or presume Falcon exact output for other
candidate architectures.

Private simulator runs belong under the Mac-owned asset store, not GitHub.
The public checkout may contain reproducible model code, aggregate analyses,
schemas and non-sensitive source references. Windows-native WRX80 executes
heavy compute to local scratch; Mac Pro owns repository and catalog writes.
