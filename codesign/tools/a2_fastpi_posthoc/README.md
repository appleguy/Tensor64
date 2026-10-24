# A2 fast-PI p5 miss: post-hoc diagnostic scripts (t64-codesign 2026-10-23)

Read-only on captures; write no freeze. Used for plan note section 20 and commit e4370bb7.
- `measured_period_breakdown.py CAPTURE_DIR CASE`: per TOKEN_BEG period wall, PI busy (clipped), fence, RSP wait, ISR (MEASURED-PHYS trace).
- `sim_period_breakdown.py [token_end|pass_end]`: same per period from Tick re-run on the freeze inputs (SIM-TICK). token_end reproduces the v1 freeze means.
- `sim_pi_offsets.py CAPTURE_DIR [token_end|pass_end]`: PI DMA issue offsets from token start, SIM vs MEASURED.
Run the SIM ones from the repo root with `PYTHONPATH=.` (needs simpy; Private captures must be mounted).
