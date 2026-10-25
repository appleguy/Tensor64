# Red-first pytest receipt (2026-10-25, Mac Pro CPU only)

Scope: `audits/fastpi_capacity`, stdlib-only module/test directory, no event-simulator imports or `Tensor64-Private` reads. Python via existing repo `.venv` on PATH, invoked as `python3 -m pytest -q audits/fastpi_capacity`.

- RED stage A (before corrections): **6 failed, 2 passed** (`/tmp/t64fastpi-red-20261025.log`); corrected MB/MiB, strobe gain, MoE trunk double count, integrity check, unqualified binding and Engram delta.
- Interim after corrections: **9 passed**, then more independent RLS/overhead hypotheses were written.
- RED stage B (before RLS/overhead fixes): **3 failed, 9 passed** (`/tmp/t64fastpi-red2-20261025.log`).
- FINAL: **12 passed** (local `/tmp/t64fastpi-green-20261025.log`).

The red logs are host-local, not placed in Git. This receipt is the durable count and failure-name summary; the tracked tests define the reproducible assertions. No legacy `test_capacity.py` was run, because its calibration path reads forbidden private source captures and imports an unavailable simulator dependency.
