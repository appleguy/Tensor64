# Sonnet task: held-out ROM C (MoE) v2.1 - fit one HIL session (build-time reps/prompts + USB progress) (2026-10-19 21:0x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Timebox ~40 min. Build + host tests only: no console, cart, USB, serial
or SD access (I run the physical run under the SC64 lock myself).

## Why
ROM C v2 (`/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v2_rsp`, ROM 174fd871, source ffa392c) runs
3 reps x 5 prompts x 4 cases x 128 decoder steps (126 prompt + 3 decoded, ~0.42 s/step) = ~3,000 s in one session, but
`scripts/run_heldout_c_moe_v1_physical.py` caps a session at 1200 s (guest budget <= 1120 s). It would time out like X5 v2 did.
Fix it the same way X5 v2.1 did (commit 810e4c6: read that diff first and mirror its pattern): build-time counts so I can run
1 rep x 2 prompts per session (~430 s) and repeat sessions, plus USB-only progress lines.

## Do
1. `benchmarks/n64/heldout_c_moe_v1/main.c`: add `#ifndef T64_MOE_REPS / #define T64_MOE_REPS 3` and
   `#ifndef T64_MOE_PROMPTS / #define T64_MOE_PROMPTS 5`. The rep loop (`for(unsigned rep=0;rep<3;rep++)...`) and the summary loop
   (`for(unsigned rep=0;rep<3;rep++)for(unsigned c=0;c<4;c++)emit_summary(c,rep);`) use `T64_MOE_REPS`; the prompt loop uses
   `T64_MOE_PROMPTS` (fail if `prompt_count < T64_MOE_PROMPTS`). Prompts 0..T64_MOE_PROMPTS-1 are used, in the existing order.
   Check any other hard-coded 3s/5s (metrics array sizes, summaries, SRAM records) and keep them consistent.
2. USB-only progress via `debugf` (never `t64_hwtelemetry_logf`, never between `start=ticks()` and `end=ticks()` in `run_case`):
   one line at case start and end: `MOEP,case=<c>,rep=<r>,prompt=<p>,phase=start|end,ticks=<TICKS_READ()>`, plus one every 32
   prefill steps (`(i+1)%32==0`) with `phase=prefill,step=<i+1>`. Nothing else in the timed path changes.
3. `scripts/build_heldout_c_moe_v1.py`: add `--reps` (1..3, default 3) and `--prompts` (1..5, default 5); emit the two defines
   into the generated header the ROM already includes (same place X5 v2.1 puts `T64_X5_REPS`); record `repetitions_per_case`,
   `prompt_count` and `usb_progress: "MOEP debugf lines (v2.1)"` in `manifest.json`; the oracle/expected rows cover only the
   used prompts (keep the row format).
4. `experiments/t64_quality/verify_heldout_c_moe_v1.py`: take reps and prompt count from the manifest (reject missing or out of
   range); require the interleaved order the ROM emits; all counts that assume 3 reps / 5 prompts / 15 decoded tokens per case
   become manifest-derived (decoded tokens per case per rep = prompts x 3).
5. Runner `scripts/run_heldout_c_moe_v1_physical.py`: make the fail-fast line-based like 810e4c6 (split the chunk on newlines;
   `ERROR,` at line start or `STATUS,heldout_c_moe,failed` -> RuntimeError; any line containing `CRASH` -> GuestCrash), and record
   `repetitions_per_case`/`prompt_count` in the receipt. Do not change the 1200 s cap.
6. Tests: extend `experiments/t64_quality/test_heldout_c_moe_v1.py` like 810e4c6 (a 1-rep/2-prompt verifier case, a test that
   rejects a capture whose rows exceed the manifest counts, and a source test that no `MOEP` text sits between
   `start=ticks()` and `end=ticks()` in run_case).
7. Commit the sources first (`bash scripts/check_upstream_main_only.sh` first; other agents share this checkout and index:
   `git add` only your files, `git commit -m "..." -- <your paths>`, never `git add -A` or a bare commit; push to main). Then build
   `python3 scripts/build_heldout_c_moe_v1.py --reps 1 --prompts 2 --output
   /Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v21_r1p2` and also a default build (`--reps 3 --prompts 5`) into
   `.../build_v21_default` to prove the default ROM's oracle rows equal build_v2_rsp's. Oracle check: build_v21_r1p2 expected rows
   equal build_v2_rsp's rows for prompts 0-1. Run `T64_HELDOUT_C_MOE_BUILD=<dir> python3 -m unittest
   experiments.t64_quality.test_heldout_c_moe_v1 -v` for both builds.
8. Append a section "v2.1 (session fit)" to `docs/research_notes/2026-10-19_heldout_c_moe_build_receipt_v1.md`: commit, ROM sha256
   for both builds, the source hashes check (restage with the committed builder and confirm the manifest's source hashes), test
   output, oracle checks, exact HIL command for build_v21_r1p2.
9. When finished or blocked, write the zd result.json the dispatcher names (fields: task_id, state, summary <= 800 chars,
   artifacts, questions, commits). If anything would change the timed path or the oracle values, stop and report exactly why.
