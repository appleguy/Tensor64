# SOL11: real Engram v2 per-token compute on the N64 RSP, with frozen predictions

From t64-codesign (Tensor64 co-design lead). The console cost of every candidate model (COMBO_C4 and its S1 scale-ups) still uses
an Engram **stand-in**: CPU dequantize of 8 SD rows + quantize + ONE 512x512 INT4 GEMV, measured 2.89 ms/token
(`benchmarks/n64/heldout_x5_v6/x5v6_main.c` `engram_standin`, lines ~525-547). The real Engram v2 forward
(`experiments/t64_quality/engram_v2.py` `EngramV2.forward`, lines 155-178; export format `export_engram_v2.py`) is: 8 INT4 rows
of 64 (2 orders x 4 heads, already in RDRAM after the SD read) -> mem[512]; k = Wk mem, v = Wv mem (two 512x512 INT4 GEMVs,
fake-quant `_fq4` = the deployed precision); gate = sigmoid(sum(rms(x) * rms(k)) / sqrt(512)); x += gate * v. Our SIM charges
up to +26 ms for it; a hand count says ~+2-4 ms. Nobody has built it.

Read-only sources (GitHub appleguy/Tensor64, main): the files above; the measured RSP INT4 GEMV kernel and its numbers in
`docs/research_notes/2026-10-19_probe_rom1a_physical_results_v1.md` (rsp_scaled_i4 512x512 = 129.4 MMAC/s MEASURED-PHYS; RSPQ
round trip ~0.9-1.0k ticks per command; one-tile-per-command drivers 28-29 MMAC/s, so keep whole matrices per command);
`benchmarks/n64/sol5*` decoder kernels; the SOL5/SOL7 GEMV lessons in `docs/research_notes/manual_sol_20261020/` (SOL7 closeout:
which restructures lost and why). Evidence labels: MEASURED-PHYS / ANALYTIC / HYPOTHESIS, as in the repo.

Deliver (all under your task directory; you do not touch the repo or the console, I build and run it):
1. A design: where each step runs (RSP vs CPU), DMEM layout, whether Wk and Wv run as one fused 1024x512 GEMV sharing the mem
   vector, how the gate is computed (RSP reduction vs CPU), and how the result returns before the next layer pass needs x.
2. Source: an RSP ucode + C driver patch against `benchmarks/n64/heldout_x5_v6/` that replaces `engram_standin` with the real
   forward, plus a host C oracle that computes the same output bit-exactly from the same INT4 bytes (the test I will run first).
3. FROZEN numeric predictions, each a point + 80% interval: (a) Engram compute ms/token on the console (TOKEN window delta vs the
   stand-in build); (b) MMAC/s of the fused GEMV; (c) total wall ms/token change for the g3l2 `p5_sd8_hold_steady` case
   (measured stand-in build 579.1 ms, MEASURED-PHYS); (d) DMEM bytes used; (e) whether the host oracle and console agree
   bit-exactly (probability). I score these against my console runs; a hit is the median of 3 sessions inside your interval.
4. The two riskiest assumptions in your design and the cheapest console probe that would falsify each.

Stop and report (do not guess) if a source contradicts this brief.

Do not modify, stage or commit any file in a git repository; write everything (drafts, patches, scripts) under your task directory, and report paths. Work in bounded increments. End your answer file with one line, `STATUS: DONE` if the whole task is finished, otherwise `STATUS: CONTINUE`.
