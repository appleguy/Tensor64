# Task: phase model v3 - generalize x5v5_phase_model_v2 to G groups x R loops (2026-10-21 09:5x PDT)

From `t64-codesign`. Pure Python, no hardware, no console. Do not edit `x5v5_phase_model_v2.py` or its test.
If a rule below cannot be met, stop and report.

## Why
X5 v6 ROMs (task `2026-10-21_task_x5v6_group_loop_roms_v1.md`, built in parallel by another worker) make the group count G
and loops per group R build parameters: builds g3l2 (control), g4l2, g3l3, g5l2, all F1344; cases `p5_steady` and
`p5_sd8_hold_steady`. I freeze predictions from this model before any v6 console run. v2 predicted X5 v5 at 31/31 interval
hits, largest residual -0.4% (`docs/research_notes/2026-10-20_x5v5_physical_results_v1.md`).

## Build `codesign/tools/x5v6_phase_model_v3.py` (+ `test_x5v6_phase_model_v3.py`)
Copy v2; same schedule semantics and the same frozen CALIB (x5 v4 captures), parameterized by G and R:
1. `LAYERS = 2G`, `PASSES = 2GR`, `ORDER = [(g, r, l) for g in range(G) for r in range(R) for l in range(2)]`, load
   `k = pos*2G + 2g + l`, slot `k % 3`, slot freed at the last pass (r == R-1) of its layer; L2-at-token-end logic becomes
   load `2G*t + 2` generally (state in the docstring which v2 rules were G/R-specific and how each generalizes).
2. Per-pass CPU constant for pass (g, r, l): v2 indexes `cpu_pass[p]` over 12 passes. In the calibration, loop-0 passes
   (first use after a DMA) are ~40.1 ms and loop-1 passes ~38.2 ms at F1344. Define `cpu_pass_class(r, l)` = median over the
   3 calibrated groups of the passes with that (r, l), with r >= 1 using the r = 1 value; the same for `asoft_pass`.
   Label that mapping HYPOTHESIS for r = 2 and for groups 3-4 in the output. For (G, R) = (3, 2) keep v2's per-index values
   so v3 reproduces v2 exactly.
3. `--predict --json OUT` emits, for each build x case: point ms (timed steady_ms and wall period), interval with v2's rule
   (point +/- max(2 x max in-sample |residual|, 1.5%)), deadline_hits list, per-token PI busy fraction, and whether the step
   is PI-bound or compute-bound; plus a short table on stdout.
4. Tests: (G, R) = (3, 2) reproduces v2's `--predict` output for the F1344 `p5_steady` and `p5_sd8_hold_steady` cases to
   1e-9; no deadlock and every load issued exactly once for all four builds; steady ms is monotone in G at fixed R and in R at
   fixed G; a PI-bound check (g4l2, g5l2 wall period >= 2G x dma_ms) and a compute-bound check (g3l3 wall period >= sum of
   its pass CPU constants + head).

## Deliverables
Model + tests (run them with anaconda `python3 -m pytest codesign/tools/test_x5v6_phase_model_v3.py` from the repo root),
`codesign/results/x5v6_phase_model_v3/predict_v1.json` (a symlink into the private store: write it, never stage it), and a receipt section at the top of the module docstring listing what
was generalized and every HYPOTHESIS label. Git: `bash scripts/check_upstream_main_only.sh` first; `git add` only your files,
`git commit -m "..." -- <paths>`, never `git add -A`; push to main.
