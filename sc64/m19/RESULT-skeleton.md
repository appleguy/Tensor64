# m19 skeleton on console (Dec 19, 12:50 PM PST) — timing-only, no real kernels
ROM 56.6 MB, ladder/skel (m19gen.py plan.h from console19 sched; cart layout from planner; LEAD 8 B + PWD1/LAT12 repair for page starts; shift_b=0; 320x240 display from the skeleton ROM). Log m19/run-1.log. 32 tokens.
- Measured: mean 514.790 ms/token (min 514.511, max 515.139) vs plan 509.135 (+5.65 ms, +1.1%). bad words 0, SD failures 0.
- Per-token breakdown (token 0..31, stable): head repair 0.54 ms; waits cpu 0.17 / rsp 0.86 / pair 0.85 / load 4.60 / sd 0.01 ms; ucode swaps 1.15 ms (gemv 50 x 13.3 us, pair 30 x 11.7, spin 48 x 2.7); late50 almost 0.
- Not yet modelled: 3-page IMEM overlay (plan 66 swaps = 0.87 ms; here 3-ucode swap model 1.15 ms), real kernels (RSP nodes are gemv/pair/spin stand-ins with planned durations), real n-gram SD reads (stand-in: 8 x 512 B random reads), expert routing (provisional slot map). So this brackets pipeline/PI/plan execution only: 5.65 ms over plan is dominated by load wait 4.6 + head repair 0.54 + swaps.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
