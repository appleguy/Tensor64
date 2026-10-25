# RSP GEMV tile with SP DMA in the timed region: two physical console runs (2026-10-24)

Labels: **PHYS** = physical N64 + SC64 (CP0 Count wall, RSP-only ROM, UNREVIEWED); **EMU** = Ares v148 (DMA timing not authoritative); **SIM-PIPE** = static `rsp_pipe.py` instruction-path estimate, pre-registered in `benchmarks/n64/rsp_dma_stopwatch_probe/predictions_pipe.json` before any console run (DMA engine/latency/contention not modeled); **HEUR** = arithmetic on PHYS numbers.

Question: the measured no-DMA standalone tile is 867.96 clk (`2026-10-24_rsp_stopwatch_physical_v1.md`), Pipe says 827, and the production GEMV stage-equivalent is 1,060.8 clk (whole-stage PHYS throughput, not a tile stopwatch), a 233.8-clk gap. Which cause is largest?

## Answer (PHYS, mean of two sessions, clk of nominal 62.5 MHz RSP per 2,048-MAC tile)
**The DMA traffic itself is the largest cause: all production-style DMA together adds 166.0 clk/tile = 71% of the gap (15.6% of the production stage). Inside it the single biggest piece is the blocking 128 B activation DMA-in at tile start: 68.7 clk (29.4% of the gap).** The rest of the gap is the standalone tile sitting 41.0 clk above Pipe (17.5%, harness floor plus Pipe error) and a 26.9-clk residual (11.5%) that this ROM does not isolate.

## Runs
- Rom: `rsp_dma_stopwatch_probe.z64` sha256 `c256b6d11a0a89d2ea457b627e735c7c0438b5ea873250a45908732abe1f8531`, commit f4d173f8 (branch `agent/t64-codesign-rsp-dma-stopwatch`, leased worktree). Pre-console checks all passed: native oracle, Ares 240 samples 0 errors, 3 analyzer tests.
- Six ucodes share one compute body (promoted Batch loop) and differ only in the per-tile DMA block: `nodma` control; `pf8` wait-idle + 8-byte async prefetch (instruction path, about no transfer); `pf` wait-idle + 1 KiB async weight prefetch into the other buffer; `pfact` = pf + blocking 128 B activation DMA-in at tile start; `pfout` = pf + 128 B async output DMA at tile end; `all` = all three. Order per fixture and length (64/256/1,024 tiles) is A, X, X, A, 4 fixtures; the fail-closed analyzer checks the exact row order, 4 oracle CRCs, and `main.c` verifies the bytes of every DMA after each run (`dmabad=0`).
- Run 1: 19:11:26-19:11:32 PDT, one `sc64_session`, raw `/Volumes/NVM/Tensor64-Private/working/rsp_dma_stopwatch_probe/run_20261024_1912/` (the folder name says 1912 by mistake). This run was made by the session before a context clear; this session did not watch it. It verified instead: `zhash -c SHA256SUMS` OK, the raw log has one START and one `DONE ok=1`, 240 SAMPLE rows, and re-running `analyze()` on the raw log reproduces the stored analysis exactly (labels aside).
- Run 2: 19:13 PDT, this session, `run_console.py --execute --capture .../run_20261024_1913/capture.log --seconds 85 --wait-lock 120`, same ROM and worktree. Before it: no `lsof` holder on `/tmp/tensor64-sc64-supervisor.lock`, reservation folder empty, `check_upstream_main_only.sh` ok. The runner printed `PHYSICAL_CAPTURE_UNREVIEWED samples=240`, exit 0; session teardown parked the console. Raw: `.../run_20261024_1913/` (log, analysis, README, SHA256SUMS).
- Both runs: 240 samples, 0 errors, 0 DMA proof failures, identical oracle hashes per fixture (`c58c6dfd 7a82998d 70bf21e1 326b4fe1`). **Run 2 is a warm repeat 2 minutes after run 1 in the same console power session, not a cold start.**

## Per-cause cost (PHYS; 95% CI from 4 fixtures, t df 3; run 1 / run 2 / mean)
| Cause (arm difference) | Run 1 | Run 2 | Mean | Pipe (SIM-PIPE) | Ares (EMU) |
|---|---|---|---|---|---|
| DMA issue path: pf8 - nodma | 44.32 +/-0.06 | 44.34 +/-0.07 | **44.3** | 41 | 44.0 |
| 1 KiB transfer exposure: pf - pf8 | 20.29 +/-0.11 | 20.26 +/-0.03 | **20.3** | 0 | -0.004 |
| Weight prefetch total: pf - nodma | 64.61 +/-0.09 | 64.60 +/-0.05 | **64.6** | 41 | 44.0 |
| Blocking 128 B activation: pfact - pf | 68.70 +/-0.06 | 68.67 +/-0.18 | **68.7** | 35 | 51.0 |
| Output 128 B async DMA: pfout - pf | 45.15 +/-0.13 | 45.22 +/-0.20 | **45.2** | 38 | 38.9 |
| Interaction: all - pfact - pfout + pf | -12.48 +/-0.12 | -12.55 +/-0.28 | **-12.5** | 0 | +0.15 |
| **All DMA: all - nodma** | 165.99 +/-0.02 | 165.94 +/-0.08 | **166.0** | 114 | 134.1 |

Standalone no-DMA slope in this ROM: 866.98 clk/tile (earlier ROM: 867.96, 0.1% apart). The two sessions differ by at most 0.07 clk on any cause, inside every CI. ABBA drift (A last minus A first, per `capture.analysis.json`): at most 84 ticks (0.013%) at 1,024 tiles in both runs, but up to about 900 ticks at 64 tiles (about 2% of that short run) in the first phase of each fixture, where the first control sample is slower (warm-up). Slopes use the median of the samples per length (10 control samples per length per fixture), so one slow first sample does not move them; the per-fixture arm-minus-control values agree to about 0.1 clk.

## Predicted versus measured
- Pipe's issue-path number is close (41 vs 44.3, -7.5%) and Ares matches it (44.0): the instruction cost of a DMA issue is understood. Pipe's total is low by 52 clk (-31%): all DMA 114 vs 166.0 PHYS; Ares 134.1 is also low (-19%).
- The blocking 128 B activation DMA costs about twice Pipe's instruction path (68.7 vs 35): the extra 33.7 clk (about 0.54 us) is the wait for a 128 B DMA to land, which Pipe cannot see. Ares gets 51.0, so even the emulator under-models this wait by 17.7 clk.
- The 1 KiB weight transfer is not fully hidden behind compute: 20.3 clk/tile exposed (about 0.32 us), where both Pipe and Ares say 0.
- The old MEASURED-PHYS 36-39 MB/s issue-to-drain prior would have put pf minus pf8 near +800 clk/tile. Measured +20.3. That prior does not describe this overlapped configuration (the 1 KiB DMA mostly hides inside an 867-clk tile); it is not a refutation of the isolated bandwidth number.

## Gap accounting (HEUR)
233.8 = 41.0 (standalone tile above Pipe) + 166.0 (DMA, `all`) + 26.9 (residual), using tile 867.96, DMA mean 165.96, production 1,060.815, Pipe 827.
- **Upper bound on the DMA share.** `pfout` issues one output DMA per tile (1 group per chunk), the worst case; production amortizes it over K/64 groups. Without the output DMA (pfact arm, 133.3) the residual grows to 59.6 clk (25.5% of the gap). So the production-faithful DMA share is between 133.3 and 166.0 clk and the unexplained remainder between 26.9 and 59.6 clk.
- The residual is outer group setup, RDRAM contention, and anything else in the production stage that this ROM does not run. It is not localized by this ROM and is the next-largest open cause (comparable in size to the blocking activation DMA).
- The standalone tile includes the empty-harness floor (58.6 clk) and Pipe is about 2.2% high on the body (809.4 heuristic); neither changed.

## What this changes
- Tick/Pipe cost for the blocking 128 B activation DMA should be about 69 clk (not 35) and the 1 KiB weight prefetch about 65 clk (not 41) when it shares an RSP tile with compute. Not applied here: Sum stays frozen, and a Tick change needs its own commit and test run (open ticket below).
- Candidate lever: hide the activation DMA (prefetch the next group's activations into a spare buffer instead of blocking at tile start). **Bound corrected, see Amendment 1:** async prefetch still pays the issue path, so it can recover only the wait; the full 68.7 applies only if the per-tile activation DMA is removed altogether.
- No change to production microcode or defaults from this note.

## Audit gaps (evidence stays UNREVIEWED)
- Both runs are warm and 2 minutes apart: no cold-start repeat (needs an owner power cycle; gated). Cart/console identity, temperature and Count calibration not recorded (nominal 46.875 MHz from the ROM's START line).
- One DMA geometry only: fixed RDRAM addresses, 1 KiB weight / 128 B activation / 128 B output sizes, DMA to and from one spot; no CPU-induced RDRAM contention arm; `pfout` worst case. Production K/64 amortization is arithmetic, not run.
- CP0 Count is wall time, not an RSP issue counter; the tile includes the harness's per-tile reset/preload/store.
- 4 fixtures per arm; CIs are across fixtures, not across independent console sessions (the two sessions agree to 0.07 clk).

## Open follow-ups (not queued)
1. Tick: encode the measured DMA costs above as a labeled PHYS-calibrated term (Tick test run needed).
2. Physical arm with the activation DMA hidden, and an arm with output amortized over K/64 groups, to close the 26.9-59.6 clk residual range.
3. Cold-start repeat (owner power cycle).

## Amendment 1 (2026-10-24 7:3x PM PDT): lever bound and residual range corrected by the hide-arms runs
Source: `2026-10-24_rsp_dma_hide_arms_physical_v1.md` (two further PHYS runs, new ROM with the six arms above re-measured plus three new ones).
- The "up to -68.7 clk/tile" bound above was wrong for async prefetch: an async prefetch still issues a DMA. Measured: async activation issue costs 46.0 clk, so prefetching one tile ahead saves 22.5 clk/tile (2.1% of the stage). Removing the per-tile activation DMA (activation resident in DMEM) is bounded by 68.5, the old `pfact - pf` difference.
- The residual range 26.9-59.6 assumed the output DMA costs 45.2 or 0. Measured with the output once per 8 tiles (9.2 clk) the production-faithful DMA composite is 118.1 (async activation) to about 138.3 (blocking activation), and the unexplained residual is **55-76 clk/tile**, not 26.9-59.6.
- The old arms re-measured in the new ROM differ by up to 4 clk (1 KiB exposure 16.3 vs 20.3), correlated with a different RDRAM address of the host buffers; treat absolute DMA numbers as +/-2% placement-dependent.
