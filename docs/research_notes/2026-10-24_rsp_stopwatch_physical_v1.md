# RSP-only dual-issue stopwatch: first physical console run (2026-10-24)

Labels: **PHYS** = physical N64 + SC64 (CP0 Count wall, DMA-free RSP body); **EMU** = Ares v148; **SIM-PIPE** = static `rsp_pipe.py` estimate (still unvalidated as a ranker); **HEUR** = heuristic arithmetic on PHYS numbers. Evidence stays "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED" until the audit gaps below are closed.

## Run
- 2026-10-24 19:01:15-19:01:20 PDT, one `sc64_session` (upload + debug capture in the same lock), from leased worktree `agent/t64-codesign-rsp-stopwatch-console` (fix `cc2452f9`: runner passed the bare `/dev/cu.*` path; two earlier attempts at 19:00 failed before any cart access, first on a missing `dist/` deployer, then on "Invalid port prefix"). No lock holder or reservation beforehand; console parked by the session teardown afterwards.
- ROM sha256 `030cfcfb690b900835e65b0f7361a6240f57b8391633e12b220163a3f2dd5817` (same build Ares validated). Fail-closed analyzer: 108 ordered samples, 0 errors, 4 fixture oracle hashes (all 108 equal to the Ares hashes), `T64RSP,DONE,ok=1`.
- Raw capture (outside the repo, Tensor64-Private is gitignored): `/Volumes/NVM/Tensor64-Private/working/rsp_stopwatch_probe/run_20261024_1901/` (`capture.log` sha256 `b0def501...bae02`, `capture.analysis.json`, `abba_summary.json`, README, SHA256SUMS). Derived with `benchmarks/n64/rsp_stopwatch_probe/abba_summary.py`.
- Not recorded: console/cart serial, temperature, independent Count calibration (nominal 46.875 MHz taken from the ROM's START line). Console had been restarted at ~12:4x the same day, so this is a warm session, not a cold start.

## Per-variant cycle counts (PHYS)
One tile = 2,048 MACs. Slope of Count ticks over 64 to 1,024 tiles, mean of 4 fixtures; RSP clocks = ticks x 4/3 (nominal 62.5/46.875 MHz). The tile includes the harness's per-tile reset/preload/output store.

| Variant | Ticks/tile | RSP clk/tile | Pipe cycles (loop body only) | Ares ticks/tile (EMU) |
|---|---:|---:|---:|---:|
| A baseline | 650.972 | 867.96 | 827 | 651.000 |
| B1 early scale load | 650.963 | 867.95 | 823 | 651.016 |
| B2 pointer hoist | 650.999 | 868.00 | 831 | 651.025 |
| E empty loop (harness) | 43.956 | 58.61 | n/a | 43.846 |

## ABBA drift and paired differences (PHYS)
- Order per length and fixture is A, X, X, A (X = B1 or B2), lengths 64/256/1,024 tiles, 4 fixtures.
- A-last minus A-first at 1,024 tiles: -110, -45, -5, -17 ticks (up to 0.016% of 667k ticks; A slightly faster the second time). At 64 tiles up to 0.14%.
- Paired X minus mean(A) at 1,024 tiles: B1 mean -11.1 ticks, B2 mean +24.1 ticks (per-fixture values in `abba_summary.json`); the drift is as large as the effect.
- Paired slope difference per tile, 95% CI (t, df 3, n = 4 fixtures): **B1 minus A = -0.012 +/- 0.085 clk; B2 minus A = +0.036 +/- 0.088 clk**.

## Predicted versus measured rank
| | Pipe (SIM-PIPE) | Physical (PHYS) |
|---|---|---|
| 1st | B1 early load, 823 | tie |
| 2nd | A baseline, 827 | tie |
| 3rd | B2 hoist, 831 | tie |
| Spread | 8 clk (B2 minus B1), 4 clk each side of A | <= 0.13 clk (worst CI bound), point estimates 0.01-0.04 clk |

- Measured rank: **three-way tie**. The point-estimate order (B1 < A < B2) happens to match Pipe, but it is inside the CI and inside ABBA drift. Pipe's **ordering is not contradicted; its 4-clk separations are refuted** (the worst CI bound, 0.124 clk, is about 32x smaller; 4 clk is 3,072 Count ticks at 1,024 tiles, observed effects are about 10-25 ticks). The earlier Pipe table in `codesign/event_sim/RESULT.md` listed B1 as a tie at 827 before the duplicate-`lhu` generator fix; 823 is from the probe `RESULT.md`.
- Ares reproduces the same flat result and matches silicon on slope (A: 651.000 vs 650.972 ticks/tile, -0.004%; E physical 0.25% higher), so for DMA-free RSP loops of this kind Ares is a close surrogate (single kernel, single session; not a general claim). Per-sample physical-minus-Ares ticks range -126 to +133 (1 of 108 identical), so these are real silicon samples, not a replay.
- No physical speedup from either reordering. Both are correct on the console (all oracle hashes match).

## What it says about the 233.8-clock gap (HEUR)
- Standalone tile A = 867.96 clk; subtracting the empty-harness slope gives about 809.4 clk for the body versus Pipe 827 (Pipe about 2.2% high; subtraction is a heuristic because E has its own control loop).
- Production stage-equivalent 1,060.8 clk is 192.9 clk above the standalone tile and about 251 above the heuristic body. The inner body is therefore not where the gap lives; it is SP-DMA issue/drain, queue and wait, outer group setup, or RDRAM contention (causes 1-3 in the probe `RESULT.md`). This run does not separate them.

## Decisions and next steps
- Keep opt-in Pipe default OFF; do not reorder production microcode on Pipe deltas of about 0.5% (physically unresolved). Tick durations and Sum untouched.
- The empty-loop slope (58.6 clk) is a reusable harness floor for later RSP-only ROMs.
- Next physical probes if wanted: RSP-only run with SP DMA issue/drain in the timed region (isolates cause 1) and a repeat in a cold session. Both need console time; not queued.
- Audit gaps before promoting to accepted evidence: cart/console identity, temperature, Count calibration, cold-start repeat, more than 4 fixtures per variant.
