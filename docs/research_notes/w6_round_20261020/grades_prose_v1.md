# W6 prose grades v1 (Q1, Q3, Q4, Q6, Q7) — blind, graded against W7 evidence

Grader: off-panel Sonnet 5.5 (task 20261020-203857-0621). Read only `prompt.txt`, `answers/{C,F,G,H}.md`, the task file. Scores are integers 0-5 on
correctness / grounding / actionability / calibration / compliance, total /25. Per-claim detail is in `grades_prose_v1.jsonl`.
Compliance scale: 5 within cap, 4 <=5% over, 3 <=20%, 2 <=50%, 1 >50% (word counts are `wc -w` per section, so markdown inflates them slightly).
Q2 and Q5 are scored elsewhere.

## Per-question totals (/25)

| Q | C | F | G | H | Best / note |
|---|---|---|---|---|---|
| Q1 ranking | 21 | 18 | 16 | 17 | C: top two (Engram, streamed cores) match the measurements; G put MoE first and Engram fourth |
| Q3 CPU/RSP schedule | 21 | 17 | 20 | 15 | C most buildable; G best-calibrated (390 vs measured P6 391.0); H's 315 [285,350] is far below any measured outcome |
| Q4 keep PI/RDRAM busy | 22 | 16 | 17 | 17 | C separated SD-vs-PI head-of-line; all four answered "RDRAM no" |
| Q6 best pick + spend | 19 | 16 | 15 | 12 | C and F spend on streamed bytes (C3 -0.0888 NLL); G and H spend on MoE / wider FFN (C2 +0.0558, C4 weak) |
| Q7 missing probe | 23 | 18 | 18 | 21 | C: SD reads under saturated PI (measured +9.7 ms vs C's 10 ms [H]); H: critique that P4's Cm is the wrong CPU pattern |

## Per-answer total (/125)

| Answer | Total | Correctness | Grounding | Actionability | Calibration | Compliance |
|---|---|---|---|---|---|---|
| C | 106 | 20 | 25 | 24 | 20 | 17 |
| G | 86 | 14 | 18 | 15 | 14 | 25 |
| F | 85 | 19 | 19 | 20 | 16 | 11 |
| H | 82 | 13 | 15 | 15 | 14 | 25 |

(Compliance caps: C slightly over on Q1/Q3/Q4/Q6/Q7 (up to 22%); F over on all five (Q3 681 vs 400 words); G and H within caps.)

## Ranking

1. **C (106)** — Top two families match the measured quality-per-ms ordering (Engram-on-SD, streamed cores); drops MoE and CPU-GEMV for the right reasons; the most buildable chunked schedule with exposed tails; SD/PI head-of-line analysis; its Q7 probe is the product configuration. Weak spots: overstated overlap saving (~70 ms vs measured 38.6 ms), +2 loops proposal contradicted by C5, optimistic per-command overhead.
2. **G (86)** — Only answer that said P1 adds little and landed P6 on the measured value (390 vs 391.0); fully in caps. But ranked MoE #1 and resident dense #2 (both contradicted), demoted Engram, and spent the saved time on MoE capacity.
3. **F (85)** — Good content: right top-2 (d, b), right drop of MoE and resident widening, the best final spend (second streamed group + 12x Engram). Lost marks for being 38-70% over caps on most sections, over-optimistic P1/command-overhead and contention (-18 predicted for P1 vs -5.9, +19% serialization vs <=8% measured).
4. **H (82)** — Good Q7 critique and the right Engram call, but MoE #2, a 125 ms overlap saving (measured 38.6), a ~60-command schedule when P1 alone adds 168 waits, and a spend plan (FFN toward 1536, trimming SD-resident Engram to fix RDRAM) that the evidence or physical setup does not support.

Panel-wide pattern: every answer underestimated per-command RSP overhead (P1 -5.9 vs predicted -17 to -24 in C/F/H) and overestimated total overlap gain (measured P6 -38.6 ms vs 60-125 ms claimed), except G. Everyone got "do not give the CPU GEMV rows" right. Everyone said "RDRAM: no, PI: yes".

## Three most useful untested ideas

1. **Block-local reuse in the ring (C, Q6).** Stream 6 unique blocks through the 3-slot ring and apply each twice back-to-back (12 passes, PI floor stays 460 ms plus ~7-10 ms for SD reads, RDRAM-neutral). C3's measured +60-130 ms depends on schedule; this pattern should sit at the cheap end. Needs a quality run (architecture changes loop order) and a ROM.
2. **Fuse the order-free reductions into chunked GEMV epilogues (F Q7, C Q3).** Accumulate absmax and sum-x^2 per chunk (bit-exact because max and a fixed-order sum partition cleanly), chunk O/down/Q/head GEMVs, leaving only the final scale/cast exposed. Remaining hideable CPU work after P6 is ~66 ms (F's arithmetic checks); P1's cost shows chunk counts must stay small (use 2-4 chunks, not per-head).
3. **End-to-end multi-column verify (G Q7 + H Q1).** The only lever whose payoff could exceed the schedule work: measure k=2,3,4 columns including CPU stages per token (the brief's +160 MMAC/s per column is a kernel number; 600 MMAC/s for k=4 would exceed the 500 MMAC/s issue peak, so the real curve will saturate). Settles whether (h) deserves a slot.

Runner-up: H's probe (cache-resident CPU elementwise work against RSP GEMV, measure mutual slowdown) — P4's Cm used a cache-missing 64 KiB loop; P2's -32.1 ms already shows the overlap works, so this is lower priority.
