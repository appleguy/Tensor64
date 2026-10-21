# Task: X5 v5 ROMs - `sd8_hold` policy + 4-token steady-state mode (2026-10-20 22:0x PDT)

From `t64-codesign`. Build and host tests only: no console, cart, USB, serial or SD access; do not run `scripts/run_*` or
`scripts/sc64_*` (I run the console under the SC64 lock after freezing predictions). Do not touch v1-v4 or W7 files.
If any rule below cannot be met as written, stop and report instead of changing the semantics: a parallel worker models
exactly these semantics to freeze predictions.

## Why (MEASURED-PHYS, `docs/research_notes/2026-10-20_x5v4_physical_results_v1.md`, 3872ed4)
v4 F1024: p5 471.8 ms/token, `p5_sd8_deferred` 522.1 (+50.3). The deferred SD job waits 40.8 ms for load L2 (764), which
`stream_token_end` -> `chain_token_end()` releases and issues at the end of the previous step's pass 11, before the SD job
can set `chain.sd_hold`. Fix to test: arm the hold before slot 2 is released, so the 8 SD reads run first and L2 after.
v4 also times only the last of 128 tokens (no next-token loads queued); F1344 steady state is ANALYTIC PI-bound
(6 x 93.46 = 560.8 ms > 556.2 window), so measure back-to-back decoded tokens.

## Build
Copy v4 to v5 names: `benchmarks/n64/heldout_x5_v5/` (x5v5_*), `scripts/build_heldout_x5_v5.py`,
`scripts/run_heldout_x5_v5_physical.py`, `experiments/t64_quality/verify_heldout_x5_v5.py`, `test_heldout_x5_v5.py`
(include the 938fc74 verifier fix). Keep everything else identical to v4 (FFN width parameter, Engram stand-in, trace format,
guards, crash recovery first line, staged live sc64aux/telemetry/crash copies, icache alias check, hotset audit).

1. **Policy `POL_SD_HOLD` (`sd8_hold`)** = `sd8_deferred` plus an early hold:
   - In `stream_token_end` of step t-1, when step t will run an SD job (every step of an sd case, prefill and timed), set
     `chain.sd_hold = 1` under `disable_interrupts()` BEFORE `chain_token_end()` retires pass 11 (and before any SD service in
     that hook). Loads already issued or in flight are untouched.
   - At token start, `sd_token_start` computes the LBAs and sets `sd_pending = 1` (hold already set). If no PI DMA is pending
     (`chain.pending == 0`), run the job immediately (new reason code 3, `tokstart_idle`); otherwise return and let the
     existing deferred service points run it (pass-0 fence-wait loop when no DMA is in flight; forced at the layer-pass-1
     deadline, counted in `deadline_hits` / `sd_forced`, with `sd_pi_wait` timed). No new service points.
   - After the job: `sd_pending = 0; chain.sd_hold = 0;` and poll, as `sd_service` does today.
   - Prefill step 0 has no step -1: arm the hold at step-0 token start as deferred does.
   - Host ring/chain tests: add `sd8_hold` to the random ISR interleaving tests (inside single `if` statements as in v3/v4), and
     a test that load 6t+2 is never issued between the step t-1 `token_end` hook and the end of step t's SD job.
2. **Steady-state mode** (`_steady` case suffix): prefill positions 0..prompt_len-5 untimed, no head (as v4 prefill). Then 4
   timed tokens at positions prompt_len-4 .. prompt_len-1, each `e_step(..., true)` (with head) in its own window, back to back:
   window j ends at its TOKEN_END and window j+1 starts at once; no output, quiesce, `x5_progress` or `sample_heap` between them;
   the chain keeps issuing the next tokens' loads across windows (do not quiesce until after token 3). Per-token t0/t1, compute
   ticks, SD stats, deadline hits, sd_pi_wait and stage ticks stored in arrays, logged after token 3 (one `E2E_TOK` line per token
   with `i=j`, plus a per-case `STEADY` line: ms of tokens 0-3, `steady_ms` = mean of tokens 1 and 2). Teacher forcing: each timed
   token's input is the prompt id at its position; check token id + full-logit CRC of each of the 4 positions against the host
   oracle (extend `host_oracle.c` to emit the last 4 positions; the existing last-position values must not change, assert that).
   Trace: one trace covering all 4 tokens (TOKEN_BEG/END per token with arg j); size the buffers for zero dropped events; the
   verifier checks all invariants per token and across the token boundaries, and its Chrome JSON/CSV marks the 4 windows.
3. **Cases** (all traced; one rep each, as v4):
   ROM F1024 and ROM F1344, same 6 cases: `p5`, `p5_sd8_deferred`, `p5_sd8_hold` (last-token window, v4 protocol),
   `p5_steady`, `p5_sd8_deferred_steady`, `p5_sd8_hold_steady`. No tokstart, async stub, ring_cr or notrace cases.
4. Guards: RDRAM high-water per case; F1024 < 7,597,480 B; F1344 <= 8,357,228 B (owner stretch tier; report the overshoot
   over 7,597,480 if any). Session wall time per ROM < 900 s (else say so and split).

## Deliverables
Sources + builder + runner + verifier + tests; builds in `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r1/{f1024,f1344}`.
Receipt `docs/research_notes/2026-10-20_heldout_x5_v5_build_receipt_v1.md`: commits, ROM sha256 (`zhash`), RDRAM per case,
trace buffer sizes, alias check, test output, where in the code the hold is armed (file:line), exact HIL commands
(`--output /Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/<session>_f1024|_f1344`), anything not done.
Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
`git commit -m "..." -- <paths>`, never `git add -A`; commit sources before building; push to main.
