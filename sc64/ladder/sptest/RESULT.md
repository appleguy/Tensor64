> **Superseded 2026-12-17 (owner): PWD0 is now the STANDARD PI read mode** (profile(0x28,0), window 0x000f0028, p2a-syn117; armed per token). PWD1 (0x000f0128) is the fallback, PWD3 (5/3/15/0, E3fix) is the old standard, 5/4/15/0 the stock reference. PWD0 in the decoder is clean (run-93: 128/128 tokens, SD on). Statements below about PWD3/PWD1 as standard, PWD0 unproven/corrupting, or 47.5 MB/s being conditional are historical. Rules: sc64/PWD0-STANDARD.md.

# SP-TEST console result (2026-12-17 11:30 AM PST) - ROM-only, standard PI (PWD3 profile), interrupts off
ROM `ladder/sptest/sptest.c` (mac ~/T64-build/i16-sc64-sptest/run-1); raw `run-1-raw.txt`. Scope done: ML SP-TEST step 1 and the 2/3/4 bank replay (step 2 form). NOT done: step 3 (D loop with 432/472/556-cycle kernel work), step 4 CPU-cache-traffic repeats, randomized record offsets (records at 128 KiB-aligned starts, so none cross a page), interrupts at the n1-measure setting not matched. DMA only: no RSP compute ran.

## 1. SP DMA alone (64 trials x 16 xfers; median, p95; data checked byte-for-byte, 0 bad everywhere)
| len | dir | single us | pipelined us | MB/s (pipe) |
|---|---|---|---|---|
| 192 | rd (RDRAM->DMEM) | 1.555 | 0.665 | 289 |
| 192 | wr | 1.543 | 0.665 | 289 |
| 1024 | rd | 4.041 | 2.821 | 363 |
| 1024 | wr | 3.628 | 2.725 | 376 |
| 1032 | rd | 4.041 | 2.835 | 364 |
| 1032 | wr | 3.628 | 2.737 | 377 |
Fit t = alpha + bytes/R from the 192 and 1024 points: single rd alpha 0.98 us, R 335 MB/s; single wr alpha 1.06 us, R 399 MB/s; pipelined rd alpha 0.17 us, R 386 MB/s; pipelined wr alpha 0.19 us, R 404 MB/s. (Two-point fit; 1032 B agrees with 1024 within 0.015 us.) So alpha for the D threshold: ~0.17-0.19 us pipelined, ~1.0 us single outstanding. DMA-full polling is inside these numbers (queue depth 2).
## 2. PI busy (41,280 B record, PWD3) vs SP 1032 B pipelined stream (4,000 xfers)
- PI only: 1808 us = 22.83 MB/s. SP only: 10,718 us for 4,000 xfers = 2.68 us each (385 MB/s). Both: PI 1861 us (22.18 MB/s, -2.9%), SP stream 10,877 us (+1.5%).
=> SP-vs-PI contention is small: PI loses ~3%, SP loses ~1.5%.
## 3. Bank replay: PI loads 82,560 B banks (12 per trial) while SP replays the previous bank as 80 x 1032 B tiles
| banks | PI-only per bank | SP-only per bank | both per bank |
|---|---|---|---|
| 2, 3, 4 (identical) | 3,617 us | 217 us | 3,643 us (+0.7%) |
Replay of a bank takes 217 us (380 MB/s) vs 3,617 us to load it, so the system is PI-bound by 17x; 2 banks already hide all SP time and 3/4 banks add nothing (per-bank wait on PI is ~100% of the time). The compact D threshold 1224/(7.552 - 2*alpha) with alpha=0.18 us is 1224/7.19 = 170 B/us before kernel cycles; measured SP service (2.74 us/1032 B tile = 377 B/us) is 2.2x above that.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
