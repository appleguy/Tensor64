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

## Scoring and host-oracle numerics
- x5v6 timing is scored with `codesign/tools/score_sol10_v3_predictions_v1.session_metrics` (trace wall = mean of
  TOKEN_BEG periods 1-2), the metric of every frozen band. `window_ms/4` and SRAM ms/token are different metrics:
  report them apart, never against a band (A2 r1 P1: 955.628 vs 956.401 ms on the same capture).
- Host oracles compile `-fno-fast-math -ffp-contract=off` (`scripts/build_heldout_x5_v6.py`). Apple clang 21 -O2 fuses
  `s += w*x` into `fmadd` by default (MEASURED-HOST); the VR4300 has no FMA; Apple clang ignores `-ffloat-store`.
- An FP32 path that must match bit-for-bit (e.g. a router argmax) is exact by construction when weights are
  integer/2^k, inputs are clamped small integers and every partial sum stays below 2^24 in units of 2^-k.
- Guest/host mismatch with the right token but a different logits CRC: export the intermediate decisions (routes,
  margins, per-layer CRCs) after the timed window and compare by (position, layer) before guessing a cause.
