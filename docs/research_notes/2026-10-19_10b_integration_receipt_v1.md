# 10B integration receipt v1 — 2026-10-19 03:50 AM PDT

- Integration commit: `1424d83` (WIP; base `65458b8`).
- Status: STOPPED on the Part A test collection check; Parts B–D were not started. No WRX80 host, drive, queue, or GPU was accessed.
- Tests: 19 modules requested; 7 collection errors (`ModuleNotFoundError: No module named 'experiments'`); 0 tests executed; runner exit 2.
- Test runner: `/opt/anaconda3/bin/python3 -I -m pytest` (Python 3.11.7, pytest 7.4.0). The isolated interpreter did not expose the repo root for the test imports.
- Part B: simplewiki/facts L255 exposure, family shares, and general epochs: not computed. G1 train-view receipt: 4,261,668,118 tokens.
- Part C: target `E:\Tensor64\corpus-cache\g1\`; copy not run; SHA matches 0/0.
- Part D: GPU 0 smoke 0/200 steps; GPU use 0; tok/s and L255 baseline unavailable; losses at 1/100/200 unavailable; G1 validation NLL unavailable.
- Queue jobs appended: 0. Smoke output directories created: 0.
- Sync: integration commit `1424d83`, prior receipt `be8fa65`, and task amendment `c8cb16f` are on `origin/main`; unrelated active IFX changes were left untouched.
