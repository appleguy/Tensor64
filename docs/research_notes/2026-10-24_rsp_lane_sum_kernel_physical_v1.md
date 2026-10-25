# RSP lane-sum signature kernel: physical console run (2026-10-24)

Labels: **PHYS** = physical N64 + SC64 (CP0 Count wall, DMA-free RSP body); **EMU** = Ares v148; **SIM-PIPE** = static `rsp_pipe.py` estimate; **HEUR** = arithmetic on PHYS numbers. Prediction and decision rules were committed before any build: `2026-10-24_rsp_lane_sum_kernel_prediction_v1.md` (58efbe67). Evidence label of the raw capture stays "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED" in the file; the audit performed for this note is listed under Run.

## Result
The signature variant of `ScaledGemv_Batch` (8-lane 16-bit sum of every `lqv`'d weight vector, constants v25-v27 merged into v24 e1-e3) costs **+64.06 +/- 0.04 clk/tile** on the console against the registered **+64** (band 56..72): WITHIN PREDICTION. Merging the constants alone costs -0.02 +/- 0.01 clk/tile (band +/-2): WITHIN PREDICTION. On every one of the 108 samples the output hash equals the baseline's and (for the signature arm) the signature equals the independent Python lane sum. Price unchanged: 64.06 clk x 26,560 tile executions/token (1,328 tiles x 10 packs x 2 passes) / 62.5 MHz = **27.22 ms/token** (27.21 to 27.24 over the CI), +0.02 ms against the 27.20 in the design note, so the 33.3 ms/token total of the console note stands to 0.1 ms.

| Paired difference vs baseline (4 fixtures, ABBA, t df 3) | Pipe | EMU (Ares) | PHYS | Verdict |
|---|---:|---:|---:|---|
| signature (sig - baseline), clk/tile | +64 | +63.891 +/- 0.024 | **+64.063 +/- 0.040** | within 56..72 |
| merged constants (merged - baseline), clk/tile | 0 | +0.005 +/- 0.037 | -0.023 +/- 0.009 | within +/-2 |

PHYS per-fixture sig deltas (ticks/tile x 4/3): 64.099, 64.053, 64.058, 64.041 (spread 0.06). PHYS minus EMU for the signature delta is +0.17 clk (0.27%); the two CIs do not overlap but the gap is far below the 12.5% band, so Ares is a good functional and slope stand-in for this kernel and not a substitute for the console figure. The merge-alone PHYS value is statistically nonzero (CI excludes 0) at 0.02 clk/tile, i.e. 0.003%; no practical effect.

Absolute slopes (Count ticks/tile, mean of 4 fixtures): baseline 650.942, merged 650.925, sig 698.989, empty harness 43.965. The baseline agrees with the earlier RSP stopwatch run (650.972 / 650.963 / 650.999, `2026-10-24_rsp_stopwatch_physical_v1.md`) to 0.03 ticks (0.005%), a cross-session check that the harness and console state are the same as that run's.

## Run
- One `sc64_session` (upload + debug capture under one lock, `run_console.py --execute`) at 2026-10-24 20:56 PDT from the leased worktree `agent/t64-codesign-rsp-lane-sum-console` (base b491360f; guard ok; no lock holder or reservation before or after; teardown parks the console). Warm session only (owner declined cold-start repeats 10-24).
- ROM `rsp_lane_sum_probe.z64` sha256 `f34d8e71ab5d60229886d760b5c0dbd258bb509a49cab674964766a366bb17c5`, built by `make all` in the worktree and equal to the `ROM_SHA256=` in the committed Ares log (`ares_run.log`): the build is reproducible across checkouts and the analyzer's stale-log check passed.
- Audit done for this note (found the capture at restart, did not take the finished analysis on trust): `capture.log` sha256 `4f9dbc0dfe795a558256b7d68317ca0fb50fbdd0b91745c91fe0d3de9c1d59b0`; START line (version 1, nominal Count 46.875 MHz, 4 fixtures, NO_DMA_IN_BODY), 108 SAMPLE rows in the exact ABBA order, `T64LSUM,DONE,ok=1`, no crash line; the fail-closed analyzer rerun on the raw capture reproduces `capture.analysis.json` exactly (`phys_analysis_20261024_2056.json` here is a byte-identical copy of the derived JSON); PHYS per-fixture output hashes (c58c6dfd, a3a70245, b48aeccd, a7b537c5) and the Python reference signatures equal the Ares analysis; fixture 3 (all-0xFFFF wrap) signature = ffe0/fff0 lanes as the reference.
- Raw capture and analysis outside the repo (Tensor64-Private is gitignored, never staged): `/Volumes/NVM/Tensor64-Private/working/rsp_lane_sum_probe/run_20261024_2056/` (`capture.log`, `capture.analysis.json`, README, SHA256SUMS).
- Not recorded: console/cart serial, temperature, independent Count calibration (nominal 46.875 MHz from the ROM START line, as in the stopwatch run), time since console power cycle.

## Fit
Overlay text (full production overlay with the variant's ScaledGemv_Batch, `bytecheck.json`, host-assembled, EMU-run): **3,664 B -> 3,744 B of 4,096 B IMEM** (+64 B for the 16 added `vaddc`, +16 B of signature store tail that the registered +64 B did not count; 352 B margin). DMEM `.data` 3,968 -> 4,032 B (signature state +0x30, merged constant vector +16): 64 B left, tight but fits. Both are measurements of the assembled probe overlay, not of a production-wired kernel.

## Not claimed
- The harness is DMA-free by construction. SP DMA contention in the real streaming loop, the signature DMA out, per-command accumulator reset, `GV_STATE` growth, the CPU compare, the slow re-read path and overlap with the CPU companion check (Fletcher-64 on the 18,816 B of scales and norms) are all unmeasured; 27.22 ms/token is the kernel-body price only, at the 10-pack dense configuration.
- The earlier stopwatch run showed all-DMA time of 166 clk/tile of a 233.8 clk/tile gap in production; whether a production-wired signature interacts with those DMA terms is not measured here.
- Detection strength is by construction (any single bit or word error changes a lane; two errors cancel only inside one lane, miss about 2^-16; the weight-check probe confirmed that a swap of two words 16 B apart is invisible to it); no real PI bit error has ever been observed.
- One warm session on one console; the sig-minus-baseline CI is within-session (df 3 over fixtures), not between sessions.

## Next
Build gate for the per-pack check: wire the signature into the production kernel path (signature DMA out, reset per command) and measure whole-stage time against the 1060.8 clk/tile stage figure; until then the design note's route price of 27.2 ms/token has a measured kernel-body basis (PHYS, this note) and an unmeasured integration basis.
