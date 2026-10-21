# Task: X5 v6 ROMs - group and loop counts as build parameters (2026-10-21 09:5x PDT)

From `t64-codesign`. Build and host tests only: no console, cart, USB, serial or SD access; do not run `scripts/run_*` or
`scripts/sc64_*` (I run the console under the SC64 lock after freezing predictions). Do not touch v1-v5 or W7 files.
If a rule below cannot be met as written, stop and report instead of changing the semantics: a parallel worker models
exactly these semantics to freeze predictions.

## Why
Ledger e2b3ce1 (CO-DESIGN BACKLOG S1): the scale-up rows CDB1 = 4 groups x 2 layers x 2 loops, CDB2 = 3 x 2 x 3 loops,
CDB3 = 5 x 2 x 2 (all F1344) have ANALYTIC ms/token only. X5 v5 (`benchmarks/n64/heldout_x5_v5/`, results
`docs/research_notes/2026-10-20_x5v5_physical_results_v1.md`) hard-codes 3 x 2 x 2. Measure the other shapes with the same
firmware.

## Build
Copy v5 to v6 names: `benchmarks/n64/heldout_x5_v6/` (x5v6_*), `scripts/build_heldout_x5_v6.py`,
`scripts/run_heldout_x5_v6_physical.py`, `experiments/t64_quality/verify_heldout_x5_v6.py`, `test_heldout_x5_v6.py`.
Keep everything identical to v5 (FFN width, Engram stand-in, SD job + `sd8_hold`, P5 chain, 3 ring slots, trace format,
guards, crash recovery first line, staged sc64aux/telemetry/crash copies, icache alias check, hotset audit), except:

1. `X5_GROUPS` (G) and `LOOPS_PER_GROUP` (R) become compile-time parameters (`-D`), default 3 and 2. Derived everywhere
   from them: `LOADS_PER_STEP = 2G`, `PASSES_PER_STEP = 2GR`, `RING_LOADS_PER_STEP`, `RING_LOOPS_PER_GROUP` (x5v6_ring_sched.h
   must take them from the same macros), load id `k = step*2G + group*2 + layer`, slot `k % 3`, a slot is freed only after the
   last pass (loop R-1) of its layer. Every literal 6 / 12 / 3-groups / 2-loops in main, chain, ring, trace, verifier,
   host oracle and builder follows G and R; `grep` for them and list each changed site in the receipt.
2. The synthetic weights, step embeddings, KV state and host oracle cover 2G physical layers and 2GR passes (same
   generator and seeds per layer index as v5, so layers 0-5 of a G>3 build equal v5's layers 0-5).
3. Builds (all F1344): `g3l2` (control; must behave exactly as v5 F1344), `g4l2`, `g3l3`, `g5l2`.
4. Cases per ROM (traced, one rep each): `p5_steady` and `p5_sd8_hold_steady` only (v5 steady protocol: 4 timed
   back-to-back tokens, `steady_ms` = mean of tokens 1-2, wall periods logged).
5. Host tests: the v5 ring/chain tests (random ISR interleavings incl. `sd8_hold`, the load-6t+2 hold test generalized to
   load 2Gt+2) run for every (G, R) in {(3,2), (4,2), (3,3), (5,2)}; add a test that every load is issued exactly once and
   no slot is overwritten before its occupant's last pass, for each (G, R). Host oracle: last-4-position token ids + logits
   CRC per build; for g3l2 assert they equal v5 F1344's.
6. Guards: RDRAM high-water per case <= 8,357,228 B (owner stretch tier); report any overshoot over 7,597,480 B. Session wall
   time per ROM < 900 s (else say so).

## Deliverables
Sources + builder + runner + verifier + tests; builds in `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/build_r1/<build>`.
Receipt `docs/research_notes/2026-10-21_heldout_x5_v6_build_receipt_v1.md`: commits, ROM sha256 (`zhash`), RDRAM per case,
trace buffer sizes, alias check, test output, list of G/R-dependent sites changed, exact HIL commands
(`--output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures/<session>_<build>`), anything not done.
Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
`git commit -m "..." -- <paths>`, never `git add -A`; commit sources before building; push to main.
