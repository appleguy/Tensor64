# Full-payload verification (Dot N1-01 / N1-04), 2026-12-18 12:40 PM PST
ROM `verify.c` (+`mkrom_h.py`: hashed pseudo-random payload word = f(rom offset), not the linear pattern), VI on (320x240 display_init), SD initialised (sd:/), ROM-only, run-1 log in `run-1/`. Every word of every load compared (uncached).
## T1 page-start / first-DMA cases (4,096 B loads, 16 pages x 7 head offsets {0,8,16,24,0x7E8,0x7F8,0x800} x 4 rounds = 448 per cell; groups of 8 DMAs after an arm (steady) or after SD read + `C 1 0` + arm (afterSD); `byidx` = failures by position after the arm/SD op)
| ctx | mode | bad / 448 | word-0 bad | notes |
|---|---|---|---|---|
| steady | plain PWD0 | 448 | 448 | all idx |
| steady | 8 B lead-in | 64 | 64 | exactly the 64 page-start (offset 0) heads, evenly over idx 0-7, many with more than one bad word (lead-in crosses into previous 128 KiB page) |
| steady | plain + 1 repair read PWD1/LAT 0x28 (40) | **0** | 0 | |
| steady | all PWD1 control | 0 | 0 | |
| afterSD | plain / lead8 / plain+rep / allPWD1 | 448 / 64 / **0** / 0 | same as steady | no first-DMA-after-SD effect: failures are uniform over idx 0-7 |
No dependence on position after arm or SD op was seen (byidx flat), and 2 KiB edge heads (0x7E8, 0x7F8, 0x800) pass with lead-in.
## T2 skeleton-style full loads (41,280 B, split at 128 KiB pages, 8 B lead-in except page-start segments which get one PWD1/LAT40 repair read; 1,500 loads of random start incl. 2 KiB-edge heads; re-arm every 4 loads, SD read + C + arm every 8; VI on)
1,500 loads, 15,480,000 words compared: **0 bad words, 0 bad loads**.
Limits: 448 per T1 cell (95% upper bound ~0.7% per DMA), 1,500 loads in T2 (~0.2% per load); no parity/real kernels (N1-05/06 not run); lead-in needs 8 B of padding before each destination.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
