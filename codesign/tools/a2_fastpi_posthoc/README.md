# A2 fast-PI p5 miss: post-hoc diagnostic scripts (t64-codesign 2026-10-23)

Read-only on captures; write no freeze. Used for plan note section 20 and commit e4370bb7.
- `measured_period_breakdown.py CAPTURE_DIR CASE`: per TOKEN_BEG period wall, PI busy (clipped), fence, RSP wait, ISR (MEASURED-PHYS trace).
- `sim_period_breakdown.py [token_end|pass_end]`: same per period from Tick re-run on the freeze inputs (SIM-TICK). token_end reproduces the v1 freeze means.
- `sim_pi_offsets.py CAPTURE_DIR [token_end|pass_end]`: PI DMA issue offsets from token start, SIM vs MEASURED.
Run the SIM ones from the repo root with `PYTHONPATH=.` (needs simpy; Private captures must be mounted).
- `perfetto_a2.py CAPTURE_DIR CASE OUT.json [token_end|pass_end] [TOKEN_POSITION]`: one Perfetto trace (open at ui.perfetto.dev) with the Tick prediction (process SIM-TICK) beside the capture's own trace (process MEAS-PHYS), both clipped to one token period and shifted to 0 ms; prints the period gap and per-lane busy time. Module: `codesign/event_sim/perfetto_sim_vs_phys.py` (test: `test_perfetto_sim_vs_phys.py`). Lane caveat: measured stage/cache spans enclose their waits, so compare the CPU wait, RSP and PI lanes, not the CPU lane. Example (a2f_r1 p5_steady, token position 1): token_end SIM 931.03 vs MEAS-PHYS 907.59 ms (+23.44); pass_end 904.67 (-2.92); CPU wait 528.9 vs 528.7 ms, RSP 470.4 vs 471.2, PI 817.1 vs 823.5 (pass_end). Output goes to Private `working/heldout_x5_v6_a2moe/perfetto_sim_vs_phys_20261024/`.
