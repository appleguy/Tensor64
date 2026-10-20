# Sonnet task: held-out X5 v2.1 - USB progress + one repetition per session (2026-10-19 20:4x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Timebox ~40 min. Build + host tests only: no console, cart, USB,
serial or SD access (I run the physical session myself under the SC64 lock).

## Why
X5 v2 (c4df1d6, ROM 6e31230b, build `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build20_20261019`) ran 20:19-20:38 PDT
and hit the runner's 1120 s guest budget with no DONE marker and no CRASH/ERROR line (receipt
`/Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v2/captures/20261019_run1/run_receipt.json`). Telemetry goes to
SRAM only at the end, so slow and hung look the same. If streamed passes take ~1.6 s, 3 reps x (ctrl + 2 streamed cases) x 128
passes need ~1400 s, more than one 1200 s session allows.

## Do (change nothing about what is timed or computed)
1. `benchmarks/n64/heldout_x5_pingpong_v2/main.c`: add USB progress lines with `debugf` (USB log, NOT the SRAM telemetry):
   - at each case start and end: `X5P,case=<name>,rep=<r>,phase=start|end,ticks=<TICKS_READ()>`
   - after every 16th prefill pass and after the decode token: `X5P,case=<name>,rep=<r>,pass=<i>,ticks=<now>,pi_wait_ticks=<cum>,pi_bytes=<cum>`
   Emit them only between `e_step` calls and outside the timed decode window (`t0`..`t1`), so no timed quantity changes.
2. Make the repetition count a build-time define (e.g. `T64_X5_REPS`, default 3) carried through the builder (`--reps`), the
   build manifest, the expected/oracle checks, the strict verifier (`experiments/t64_quality/verify_heldout_x5_pingpong_capture_v2.py`:
   expect reps x 3 interleaved cases from the manifest) and the runner (`scripts/run_heldout_x5_pingpong_v2_physical.py`).
3. Runner: echo guest USB lines as now; raise immediately on a guest line starting `ERROR,` or containing `CRASH`; keep
   `sc64_session`, stdin=PIPE, GuestCrash handling, session limit <= 1200 s.
4. Keep the plan, weights, seeds, schedule, oracle values and stage accounting byte-identical in meaning: the frozen prediction
   (6eb8f78, `2026-10-19_heldout_x5_predictions_v1.md`) must still apply to the per-token decode. Say in the receipt exactly
   what changed.
5. Build a `--reps 1` ROM into `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build21_reps1_20261019` (do not touch build20).
   Commit sources BEFORE building if the builder refuses dirty sources. Run the X5 v2 host tests (update them for the reps
   option) and report the output.
6. Receipt: append a section "v2.1 (USB progress, reps per session)" to
   `docs/research_notes/2026-10-19_heldout_x5_build_receipt_v1.md`: ROM sha256, build dir, exact HIL command (output under
   `/Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v2/captures/<name>`), test output.
7. Git: run `bash scripts/check_upstream_main_only.sh` first. Other agents share this checkout and its index: `git add` only your
   files and commit with `git commit -m "..." -- <your paths>` (never `git add -A`, never a bare `git commit`); push to main.
   Toolchain: `N64_INST=/Users/tech/.local/share/n64-toolchain` (read-only; don't pass a resolve()d path, it has spaces).
Final answer: ROM sha256, build dir, HIL command, commits, test output summary, anything you could not do.
