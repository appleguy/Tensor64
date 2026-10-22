# Event simulator increment 6: capacity what-if, first partial Pareto sweep (2026-10-22)

**STATUS: CONTINUE / BLOCKED AT THE TWO-CANDIDATE FREEZE.** This is a source- and prior-calibration-derived **SIM/ANALYTIC feasibility sweep**, not physical validation, and it deliberately **does not commit two frozen test ROM predictions** when the requested PI-bound fast-rate candidate does not exist inside the specified grid. Do not ask the owner to build from its unsupported flags.

## Regression and data integrity

- The code at `codesign/event_sim/capacity.py` re-simulates the previously frozen A (hold/sched), B (p5/hold/sched), C (P1G/P2G/P3p), SHAPE (both ROMs, all three cases), and PI-fast (all three cases) checkpoints. **19/19 re-derive with zero relative error**, substantially inside the pre-registered **0.1%** bound. The original frozen JSONs and SHA256SUMS remain unchanged. No new PI-fast console capture read.
- (G=6,R=2) is structurally extended from the source's same generic middle-group loop, with last-group final-head behavior separated; **HYPOTHESIS** for the unbuilt sixth group's PI transfer duration (reuses same layer size from group 4). Third-loop r2 uses the previously frozen r1 timing hypothesis.
- Source `scripts/build_heldout_x5_v6.py` supplies exact dense layer geometry **338,432 + 774×F bytes** for aligned FFN widths, with three ring slots, the 8,357,228 B stretch and 7,597,480 B strict RDRAM tiers. g5l2 F1344 reproduces the builder's layer 1,378,688 B, ROM 16,564,224 B, and RDRAM estimate 7,454,880 B exactly. General G/F high-water and image estimates are **ANALYTIC**, requiring builder check, not actual heap measurements. Each ROM's 64 MiB minus 128 KiB save cap and 1 MiB debug window at ROM 0x3800000 must pass the *real* post-build verifier; estimates do not assert that they did.
- For widths 1600/1792, **SIM-input HYPOTHESIS**: scale only last three FFN GEMV command durations per pass by F/1344 (INT4 GEMV rows×cols), scale FFN act/quant CPU work by element count. Retain fixed Q/K/V, attention, final head durations. The external ares-to-console profiler's finding 2 endorses **one large GEMV correction factor 1.03502**; F1344 durations already come from physical waited medians and include that factor, so the simulator **does not multiply it a second time**. No ares run exists at the requested unbuilt widths. PI busy follows builder bytes and the measured DOM1 fast/control tick ratio 0.76111502155.
- Data products: `codesign/event_sim/results/capacity_pareto_first_sweep_v1.csv` and `capacity_pareto_first_sweep_v1_summary.json`, with distinct labels for **SIM** dense timing and **ANALYTIC-only** MoE feasibility.

## First sweep and what is actually supported

Requested dense grid: (G=4,5,6), (R=2), (F=1344,1600,1792), PI multipliers (1.0,0.76111502), real-Engram hold policy. **18 dense rows**.

| Dense fast PI row | SIM p5 ms/token | SIM hold ms/token | SIM exposed PI fence wait | Stretch RDRAM estimate |
|---|---:|---:|---:|---|
| g4l2 F1344 | 666.344 | 707.667 | **0.000 ms** | fits |
| g4l2 F1600 | 732.199 | 780.562 | **0.000 ms** | fits |
| g4l2 F1792 | 781.340 | 795.082 | **0.000 ms** | **exceeds** |
| g5l2 F1344 | 822.460 | 863.807 | **0.000 ms** | fits |
| g5l2 F1600 | 904.766 | 953.131 | **0.000 ms** | fits |
| g5l2 F1792 | 966.201 | 979.960 | **0.000 ms** | **exceeds** |
| g6l2 F1344 | 978.526 | 1019.909 | **0.000 ms** | fits, beyond 1000 ms hold |
| g6l2 F1600 | 1077.282 | 1125.689 | **0.000 ms** | fits, beyond 1000 ms |
| g6l2 F1792 | 1151.012 | 1164.819 | **0.000 ms** | **exceeds** |

All numbers in the table are **SIM**, not measured console rates. "No exposed PI fence wait" diagnoses a compute-chain-bound schedule at fast PI in this event model; PI can be heavily utilized simultaneously without being the limiting critical-path resource. Current row uncertainty intervals are conservative **HYPOTHESIS bands** (±3% width extrapolation, +2% for G6, plus 0.213259 ms measured calibration residual), not calibrated confidence intervals. The CSV also contains total/active parameter counts, active PI bytes, PI busy/idle, RSP/CPU occupancy and strict-tier flags.

**MoE capacity-only rows:** The script calculates aligned INT4 expert bytes, router weights, active/top-k parameters, save/debug-window gap placement and estimated RDRAM. This produces **64 ANALYTIC-only feasible-cart shape/rate/top-k rows**, **without fabricated ms/token fields**. All are flagged *not presently buildable*. Existing runtime/builder conditions prohibit **real Engram + MoE**, implement A2 only for `--moe-e 10 --moe-shared 704 --moe-expert 640 --builds g5l2`, and implement **top-1 only**, so `E` sweeps and top-2 cannot truthfully inherit P3p event timing without changing and separately validating CPU/RSP scheduling. These constraints also mean the two currently requested custom-width rows cannot yet be built from an unmodified `scripts/build_heldout_x5_v6.py`.

## Stop condition and next smallest increment

**Freeze selection is currently impossible without changing the requested candidate set or implementing new source functionality:** all 9 fast-rate dense l2 rows have zero exposed PI fence wait, and unsupported MoE/width settings cannot serve as a truthful exact-flags physical test. It would invalidate the experiment to pick an ostensibly PI-bound row anyway. An additional **R=1** shape (source loop/stream policy, fewer CPU passes at the same PI bytes) is a plausible PI-bound fast-rate candidate to test *in a separately guarded next increment*, or a new model where PI traffic materially grows without proportional CPU work. Validate the new shape's op/PI issue order and builder support before freezing. The compute-bound dense width candidate g5l2 F1600 is identified, but **not frozen** because the required contrasting PI-bound test and exact builder support remain unresolved.

**No new capture scored, no console, no push, no canonical changes.**

STATUS: CONTINUE
