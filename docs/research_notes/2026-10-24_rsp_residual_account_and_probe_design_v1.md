# RSP GEMV residual: bottom-up accounting and probe design (v1)

2026-10-24 ~8:20 PM PDT, t64-codesign. **SIM (CPU only). No console run was made for this note.** PHYS numbers quoted here were seen before the model was built, so every comparison against them is post-hoc and says so.

Code: `codesign/event_sim/rsp_residual_account_v1.py` (commits e177373e, ec9edd5c), tests `codesign/event_sim/test_rsp_residual_account_v1.py` (25 pass; Tick suite 256 passed / 2 skipped).
Run: `python3 -m codesign.event_sim.rsp_residual_account_v1` (report), `... --arms` (the probe predictions below), `--json`, `--recompute-phys` (needs Private).

## 1. The question

The RSP-only DMA composite is 867.96 clk/tile (stopwatch tile A) + 118.03 (production-faithful DMA arm, async activation) = **985.99**; with the blocking activation transfer instead it is 1006.24. The SOL5 production GEMV stage is **1060.82 clk/tile** (= 62.5 MHz x 2048 MAC per tile / 120.662 MMAC/s; ROM ebea3564, five-prompt full-128 decode, nominal Count conversion; `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`). Residual: **74.8** against the async composite, **54.6** against the blocking one ("the 55-76").
A tile is one 32-row x 64-column group of the kernel (4 x 512 MAC). Geometry from `rsp_scaled_i4.S`: G = K/64 groups per chunk, chunks = rows/32; K <= 512 (G <= 8) keeps the activation vector cached in DMEM, K > 512 streams it with a blocking 128 B DMA per group.

## 2. Method and input labels

The model walks `rsp_scaled_i4.S` by label (command prologue, chunk prologue, group prologue, 4 x 512 MAC inner block, group tail, chunk epilogue, command epilogue), costs each dynamic path with Pipe, and adds DMA from the committed Tick term (`sp_dma_term.py`). Labels used on every printed line:

| Label | Meaning | Examples |
|---|---|---|
| SIM-PIPE | instruction path cost, DMA engine idle at each poll | inner block 827 clk (whole Pipe probe tile 871.0 vs stopwatch 867.96, 0.35%), group prologue 75, chunk prologue 115, command prologue 101 |
| SIM-TICK-PHYS-CALIBRATED | SP-DMA component fitted to the PHYS probe arms, minus the Pipe path of the same event | next-weight prefetch remainder 17.14 clk/tile, blocking activation remainder 35.48/group, output issue 0.58/tile |
| PHYS | recorded console numbers (post-hoc) | stopwatch A 867.96, E 58.61; per-command submit-to-end classes from the Tick calibration |
| HEUR | not isolated on the console; given as lo/mid/hi | chunk-start exposed wait (1 KiB weights + 2D scales), output exposed wait, CPU/rspq command overhead |

Pipe is scaled by 0.9965 (stopwatch A / Pipe nodma tile 871.0), which is the only fitted knob on the instruction side.

## 3. Result per GEMV shape (clk/tile; `mid - PHYS` and `pred gap` are the post-hoc columns)

| shape | rows x K | G | chunks | mode | scaled lo / mid / hi (RSP only) | + CPU overhead | PHYS per command | mid+ovh - PHYS | predicted gap vs 985.99 |
|---|---|---|---|---|---|---|---|---|---|
| wq, wo | 512 x 512 | 8 | 16 | cached | 975.5 / 980.9 / 989.7 | 992.7 | 984.4 | +8.3 | +6.7 |
| wk, wv | 128 x 512 | 8 | 4 | cached | 983.6 / 989.2 / 998.2 | 1036.5 | 1011.8 | +24.8 | +50.5 |
| wg, wu | 1344 x 512 | 8 | 42 | cached | 973.8 / 979.2 / 988.0 | 983.7 | 966.3 | +17.3 | -2.3 |
| wd | 512 x 1344 | 21 | 16 | streamed | 1016.1 / 1020.0 / 1026.7 | 1024.5 | 1013.9 | +10.6 | +38.5 |
| head | 8192 x 512 | 8 | 256 | cached | 973.0 / 978.3 / 987.1 | 979.0 | 963.8 | +15.3 | -7.0 |

Block budget for wq (512 x 512, cached; clk/tile, mid HEUR): inner blocks 824.11 (SIM-PIPE); group prologues 70.13 (SIM-PIPE); chunk prologue 14.32 (SIM-PIPE); group tails + chunk epilogue 13.9 (SIM-PIPE); next-weight prefetch remainder 17.14 (SIM-TICK-PHYS-CALIBRATED); chunk-start exposed wait 33.73 (HEUR, 269.9 clk per chunk); output exposed wait 3.44 (HEUR); chunk-start 2-issue remainder 0.82 and output issue remainder 0.58 (SIM-TICK-PHYS-CALIBRATED). Streamed shapes add 35.48 clk per group (SIM-TICK-PHYS-CALIBRATED minus SIM-PIPE) and a longer group prologue (108 vs 75 clk, SIM-PIPE). Full per-block tables per shape: the script's report.

Tile-weighted mixes: current decoder (ffn 1344) RSP-only 990.3, with CPU overhead 998.3, PHYS per-command 983.0. SOL5 mix (ffn 960) RSP-only 991.3, with CPU overhead 1001.5, stage 1060.8.

## 4. How much of the 55-76 this explains

- The kernel's outside-loop blocks plus the DMA term explain **7% (RSP only) to 21% (with CPU command overhead) of the 74.8** gap to the async composite: **+5 to +16 clk/tile**. Against the blocking composite (the one that matches what production does for streamed shapes) they explain **none** of the 54.6: the model sits 5-15 clk/tile **below** that composite (RSP only -14.9, with CPU overhead -4.7).
- **About 59 clk/tile (79% of the 74.8) stays unexplained, and it is not in these blocks.** Reason: the same kernel text measures 983 clk/tile per command in the current decoder (submit-to-end, which already includes command setup and rspq latency), 7.4% under the 1060.8 stage figure. The SOL5 note records the library build as byte-identical to the physical SOL5 artifact (text 3664 B, SHA 0dcbf284...), so a different kernel is not the explanation. What is left is what the stage figure counts and the per-command figure does not (HEUR, untested): wall time between commands (CPU work, rspq gaps, other phases) folded into a body MMAC/s rate, or interference present in the SOL5 harness only.
- Re-weighting the current-decoder PHYS classes to the SOL5 shapes gives 984.5 clk/tile per command; **76.3 clk/tile would sit outside the commands** if scope is the whole story.
- The model has one known weakness that the probes target: for G = 8 cached shapes it over-predicts the PHYS slope by about 16 clk/tile (model asymptote 978.3 vs PHYS 962.8 clk/tile). The slope implies a chunk-start exposed wait of about 146 clk per chunk against the HEUR 270. So the CPU-timed 1 KiB transfer (210-230 clk) does not transfer to the RSP wait, or the 2D scale read is cheaper than HEUR.

## 5. Probe arms, ranked (all are console follow-ons; predictions below were generated by `--arms` at ec9edd5c, before any console run)

Ranking is by how much of the unexplained 59-76 clk/tile the arm can place, then by build cost. Cold-start repeats are skipped (owner 2026-10-24).

**Arm S - scope split (rank 1; can place up to about 76 of the 55-76).** Instrument the SOL5 stage (the ebea3564 harness, source in the SOL5 note) with the same RSP_SUBMIT / RSP_WAIT_BEG / RSP_WAIT_END stamps the Tick calibration uses, same session, same build otherwise. Observable: sum of per-command submit-to-end ticks divided by sum of tiles, against the stage rate from the same run.
- Prediction (scope hypothesis): per-command mix **984.5 +/- 15 clk/tile**; 76.3 +/- 15 outside the commands.
- Falsifier: per-command mix >= 1040 means the residual is inside the commands and the DMA/chunk hypotheses must carry it; <= 1000 confirms the scope reading; 1000-1040 is a split, apportion by the ratio.

**Arm C - real-command shape sweep (rank 2; fixes the chunk model).** Real `ScaledGemv_Batch` commands, fixed tile count, groups per chunk varied (rows = 32 T / G, K = 64 G), per-command submit-to-end ticks. Fixed command count and overhead cancel between G values, so the slope of command clk against chunk count is the apparent per-chunk cost c and the rest is the per-group cost a. Needs a kernel-contract check that K = 64..256 and K = 576..1024 are legal before building (not assumed).
- Cached, T = 256 tiles. Predicted clk/command mid (lo-hi): G=1 (8192 x 64) 327,954 (322,488-336,108), G=2 (4096 x 128) 283,754 (280,637-288,536), G=4 (2048 x 256) 261,696 (259,750-264,794), G=8 (1024 x 512) 250,749 (249,385-253,009). **c = 344.8 clk (326.5-371.1)**, a = 936.2 clk/group.
- Streamed, T = 1008 tiles. G=9 (3584 x 576) 1,049,881 (1,044,802-1,058,376), G=12 (2688 x 768) 1,040,265 (1,035,700-1,048,022), G=16 (2016 x 1024) 1,033,054 (1,028,874-1,040,258), G=21 (1536 x 1344) 1,027,905 (1,024,000-1,034,714). c = 343.4 clk, a = 1003.4 clk/group. **Streamed minus cached per group = 67.2 clk.**
- Rival prediction (the PHYS slope is right, chunk-start wait about 146 clk): **c = 221 clk**.
- Falsifiers: c outside 150-400 clk kills the chunk model; c within 326-371 supports the HEUR chunk-start wait; c <= 250 supports the PHYS-slope rival and the 1 KiB transfer must be replaced in the model; streamed minus cached per group outside 57-77 kills "the activation transfer is fully exposed and equal to the probe's 68.5 blocking read"; G=1 per tile outside 1243-1319 (+/-3% of 1281) kills the per-group model.

**Arm D - RSP-only blocking DMA micro-arms (rank 3; isolates the HEUR terms).** Add arms to the DMA stopwatch family: blocking 1 KiB weight read, blocking 2D scale read of 8 and 21 rows, blocking 128 B write. Predicted exposed clk, lo / mid / hi:

| Micro-arm | Prediction | Label |
|---|---|---|
| D1 blocking 1 KiB read, delta vs no-DMA tile | 256.3 / 266.1 / 276.0 (issue 44.27 + transfer 212-232) | SIM-TICK-PHYS-CALIBRATED + HEUR |
| D2a 2D scale read, 8 rows | 44 / 68 / 112 | HEUR |
| D2b 2D scale read, 21 rows | 115.5 / 178.5 / 294 | HEUR |
| D3 blocking 128 B write, exposed | 19 / 27.5 / 44 | HEUR |

- Falsifiers: D1 outside 2x the hi value kills the transfer-time model; D1 within the range but Arm C c <= 250 puts the discrepancy in the 2D scale read, which D2a then confirms (D2a measured under 44 clk); D3 above 2x hi means the output wait is a real contributor (3.44 clk/tile now).

**Arm T - CPU RDRAM traffic during a command (rank 4).** Run a G = 8 cached command (1344 x 512) while the CPU streams cached RDRAM reads. No calibrated model exists, so the prediction is a bracket: **+0 to +30 clk/tile (HEUR)**; the frozen estimate for PI traffic was -4% (about +44 clk/tile). Falsifier: above +30 makes CPU contention a candidate for part of the stage gap; below +5 removes it. Console follow-on after S and C.

**Arm P - RDRAM placement sweep (rank 5).** Weights and activations at 4 or more placements. Prediction: spread **<= 4 clk/tile (HEUR)** (the six old arms moved up to 4 clk between the two 10-24 ROMs with unchanged source, not isolated). Falsifier: spread > 8 clk/tile makes placement a component of the residual.

## 6. What this note does not claim

- The 59 clk/tile "scope" attribution is a hypothesis (HEUR) until Arm S runs; it is the leading one because the same kernel text measures lower per command elsewhere.
- Nothing here is a console result; the PHYS columns are post-hoc and the HEUR ranges were never isolated on hardware.
- The current-decoder PHYS classes use ffn 1344 shapes; applying them to the ffn 960 mix (Arm S prediction) assumes the wd per-tile cost carries over to K = 960.
- Any change to a prediction after a console run must be an amendment appended here, with the run id; the numbers above stay as written.
