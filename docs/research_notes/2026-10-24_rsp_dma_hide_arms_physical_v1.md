# RSP DMA hide arms: does hiding the activation DMA or amortizing the output DMA shrink the cost? (two physical console runs, 2026-10-24)

Labels: **PHYS** = physical N64 + SC64 (CP0 Count wall, RSP-only ROM, UNREVIEWED); **EMU** = Ares v148 (DMA timing not authoritative); **SIM-PIPE** = static `rsp_pipe.py` instruction-path estimate, committed in `benchmarks/n64/rsp_dma_hide_probe/predictions_pipe.json` (commit 0fbef07e) before any console run; **HEUR** = arithmetic on PHYS numbers. Follows `2026-10-24_rsp_dma_stopwatch_physical_v1.md` (all production-style DMA 166.0 clk/tile, blocking activation 68.7).

## Answer (PHYS, mean of two sessions, clk of nominal 62.5 MHz RSP per 2,048-MAC tile)
- **Issuing the activation DMA async (one tile ahead) saves only 22.5 clk/tile (2.1% of the 1,060.8 production stage), not the 33.7 I expected and far from the 68.5 of removing it.** The async issue still costs 46.0 clk (Pipe 35). Removing the per-tile activation DMA entirely (activation resident in DMEM) is the larger lever: up to 68.5 clk (6.5%), already measured as the old `pfact - pf` difference.
- **Amortizing the output DMA over 8 tiles brings it from 46.2 to 9.2 clk/tile (-37.0, 3.5% of the stage)**, linear as expected (46.2/8 = 5.8 plus about 3.4 clk of counter and branch path). Production already amortizes it over K/64 groups, so this validates the arithmetic rather than offering a new saving.
- **The production-faithful DMA composite (async activation + 1 KiB weight prefetch + output per 8 tiles) is 118.1 clk/tile**, against Pipe 84.8 and Ares 91.8. With a blocking activation DMA instead it is about 138.3 (HEUR, additive). Either way the **unexplained residual of the 233.8-clk gap is now 55-76 clk/tile (24-32%)**, larger than the earlier 26.9-59.6 estimate because amortization shrank the DMA share. It is now the biggest single open cause and is not touched by any RSP-only DMA arm.

## Runs
- ROM `rsp_dma_hide_probe.z64` sha256 `c842454fb36819531dcb865bb924608f27ba6dd4f9161b83d787b59492cf9779`, probe commit 0fbef07e (branch `agent/t64-codesign-rsp-dma-hide-arms`, leased worktree). Nine arms in one ROM: the six from the previous probe (`nodma pf8 pf pfact pfout all`, re-measured) plus `pfhide` (pf + 128 B activation prefetch issued async into spare DMEM 0xc00, queued behind the 1 KiB weight prefetch, no pointer swap modeled), `pfout8` (pf + 128 B output DMA once per 8 tiles via an `s6` down-counter, counter cost inside the arm) and `prod` (pf + async activation + output per 8 tiles).
- Before any console use (all in the leased worktree): native host Q6 oracle PASS (2,432 rows); Ares 384 samples, 0 errors, 0 DMA proof failures, every new DMA verified (hidden activation read back from DMEM 0xc00, output in RDRAM); analyzer tests (3) pass; Pipe predictions committed.
- Console runs, both from the leased worktree, same ROM, no lock holder and no reservation beforehand, `check_upstream_main_only.sh` ok, console parked by session teardown after each: **19:21:36 PDT** and **19:22:15 PDT** (40 s apart, same console power session: warm, not cold). Each printed `PHYSICAL_CAPTURE_UNREVIEWED samples=384`, exit 0; the fail-closed analyzer passed (384 ordered samples, 0 errors, 0 DMA proof failures, identical oracle hashes `c58c6dfd 7a82998d 70bf21e1 326b4fe1`). Raw (outside the repo): `/Volumes/NVM/Tensor64-Private/working/rsp_dma_hide_probe/run_20261024_192136/` and `run_20261024_192215/` (log, analysis, README, SHA256SUMS).
- The two sessions agree on every cause within 0.15 clk (table below).

## Per-cause cost (PHYS clk/tile; both sessions, mean; 95% CI from 4 fixtures, worst of the two)
| Cause (arm difference) | S1 | S2 | Mean | CI | Pipe | Ares |
|---|---|---|---|---|---|---|
| Async activation issue: pfhide - pf | 45.97 | 45.97 | **46.0** | 0.12 | 35 | 38.1 |
| Saving, async vs blocking: pfact - pfhide | 22.52 | 22.50 | **22.5** | 0.10 | 0 | 13.0 |
| Amortized output: pfout8 - pf | 9.18 | 9.24 | **9.2** | 0.09 | 8.75 | 10.0 |
| Saving, per-8-tiles vs per-tile: pfout - pfout8 | 36.98 | 36.95 | **37.0** | 0.15 | 29.25 | 29.1 |
| **Production-faithful composite: prod - nodma** | 118.03 | 118.15 | **118.1** | 0.91 | 84.75 | 91.8 |
| Interaction: prod - pfhide - pfout8 + pf | 2.27 | 2.36 | **2.3** | 0.9 | 0 | -0.2 |
| (re-measured) all DMA per tile: all - nodma | 164.07 | 164.20 | 164.1 | 0.39 | 114 | 133.9 |
| (re-measured) blocking activation: pfact - pf | 68.49 | 68.48 | 68.5 | 0.08 | 35 | 51.1 |
| (re-measured) 1 KiB exposure: pf - pf8 | 16.34 | 16.30 | 16.3 | 0.12 | 0 | 0.0 |
| (re-measured) output per tile: pfout - pf | 46.16 | 46.19 | 46.2 | 0.11 | 38 | 39.0 |

Standalone no-DMA slope in this ROM: 867.06 clk/tile. ABBA drift (A last minus A first) is at most 96 ticks (0.014%) at 1,024 tiles; the 64-tile points show the same first-sample warm-up as before and slopes use medians.

## Pre-registered hypotheses (written in `predictions_pipe.json` before the runs)
- **H1: pfhide - pf within 35 +/- 10 (wait hidden, issue path paid). Narrowly refuted:** measured 45.97 (CI 0.12) is 0.97 clk above the window's upper end; Ares 38.1 sat inside it. The async issue costs 11.0 clk more than Pipe's instruction path; the cause is not isolated (candidates: the 128 B DMA queued behind the 1 KiB DMA, DMEM write contention with the vector loads).
- H2: pfhide - pf much greater than 45. **Not supported**: it sits at the boundary, not beyond it.
- **H3: pfout8 - pf near 45.2/8 plus the counter path, not 45.2. Supported:** 9.2 measured vs 8.75 Pipe vs 5.8 + counter path.
- Also wrong in the previous note's reasoning: the old physical prior implied about 33.7 clk saved (68.7 minus Pipe's 35-clk issue path); the measured saving is 22.5 because the async issue is itself 11 clk dearer than Pipe's path.

## Gap accounting (HEUR)
233.8 (Pipe 827 to production 1,060.8) = 40.1 (standalone tile 867.06 above Pipe) + DMA + residual:
| DMA model | DMA clk | Share of gap | Residual clk | Residual share |
|---|---|---|---|---|
| prod arm (async activation, output per 8 tiles) | 118.1 | 50.5% | **75.7** | 32.4% |
| blocking activation + output per 8 tiles (pfact 129.1 + pfout8-pf 9.2, additive; interaction unmeasured, prod's is +2.3) | 138.3 | 59.1% | **55.5** | 23.7% |
- The residual (7.1% of the production stage at 75.7) is outer group setup, RDRAM contention, and anything else in the production stage that no RSP-only arm runs. It is comparable to the single largest DMA piece (blocking activation 68.5) or larger.
- The standalone tile includes the empty-harness floor (58.6 clk); Pipe is about 2.2% high on the body (809.4 heuristic); neither changed.

## What this changes
- Tick/Pipe DMA terms should be PHYS-calibrated and labeled: async 128 B activation issue about 46 clk, blocking about 68.5, 1 KiB weight prefetch about 60.6-64.6 clk (placement-dependent, below), output once per 8 tiles about 9.2. Not applied here (Sum frozen; a Tick change needs its own commit and test run).
- Ranking of DMA-side levers for the production GEMV tile: activation resident in DMEM (no per-tile activation DMA) up to 68.5 clk, then async prefetch 22.5, then nothing from the output side. Residency needs the activation vector in DMEM (2 B per column: 2 KiB at K = 1,024; this harness has 1 KiB spare at 0xc00-0xfff, production layout may differ). Not tested on the console.
- The next-largest open cause is the 55-76 clk residual, not another DMA arm.
- No change to production microcode or defaults from this note.

## Audit gaps (evidence stays UNREVIEWED)
- **ROM-layout effect on absolute DMA cost:** the six old arms re-measured in this ROM differ from the previous ROM (c256b6d1) by up to 4.0 clk: 1 KiB exposure 16.3 vs 20.3, weight prefetch 60.6 vs 64.6, all DMA 164.1 vs 166.0, blocking activation 68.5 vs 68.7, output 46.2 vs 45.2 (each pair far outside the CIs; the no-DMA slope 867.06 vs 866.98 is unchanged). The host buffers sit at different RDRAM addresses (`dmem` 0x800243b0 vs 0x800232b0); that correlates but is not isolated. Treat absolute DMA costs as +/-2% (about 4 clk on a component) of placement uncertainty, and compare new arms only against the old arms of the same ROM, as the table does.
- Both runs are warm, 40 s apart, one console session: no cold-start repeat (needs an owner power cycle; gated). Cart/console identity, temperature and Count calibration not recorded.
- `pfhide` and `prod` model no pointer swap (a real double buffer needs at least 2 more instructions per tile); output period fixed at 8 tiles; one DMA geometry, fixed addresses, no CPU RDRAM traffic during the run; CP0 Count is wall time, not an RSP issue counter; 4 fixtures per arm, CIs across fixtures.

## Open follow-ups (not queued)
1. RDRAM placement sweep for the 1 KiB prefetch source (isolates the 4-clk layout effect; one ROM, several source offsets).
2. A probe aimed at the 55-76 clk residual: the group loop around the tile (setup/epilogue) and concurrent CPU RDRAM traffic.
3. Tick: encode the measured DMA terms (hold out `all` and `pfout`).
4. Cold-start repeat (owner power cycle).
