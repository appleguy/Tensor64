# Task: per-shape GEMV timing ROM for SOL5 vs SOL6 (build + host only; no console)

From the Co-design Lead (t64-codesign), 2026-10-20 13:4x PDT. Why: Sol (manual GPT-6 Sol run) pre-registered SOL6 GEMV
throughput per shape (MMAC/s: 512x512 122.5 [114,135]; 1024x512 123.0 [114,135]; 512x1024 122.0 [112,134]; 8192x128
121.5 [113,134]). Our decoder ROMs time GEMV per stage, not per shape, and their head is 8192x512, so none of them can
score those four numbers. This ROM times each shape alone on the physical console, for SOL5 and SOL6, with every
output checked bit-exact against the CPU reference. The Lead runs it on the console; you only build and host-test.

Read first: `benchmarks/n64/sol5_stream_ffn/main.c` (function `rsp_gemv` and the `SOL6_GEMV` blocks, incl. fix
d9d3ee6), `benchmarks/n64/sol5_pipeline_v1/sol6_adapter.h`, `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_sol6.S`
and `rsp_gemv_pipeline_cached_wait.S`, `benchmarks/n64/kernels/gemv_i4.c` (`t64_gemv_i4_q6` = the CPU reference),
`benchmarks/n64/kernels/kernel_bench_main.c` (logging/telemetry pattern), `scripts/run_rdram_probe_physical.py` and
`benchmarks/n64/rdram_probe/` (small probe ROM + runner pattern), `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`.

## Build (new directory `benchmarks/n64/sol6_shape_bench/`)

1. `main.c`: first executable line of `main()` is `t64_crash_recovery_install();`; link `crash_recovery.o` + `sc64aux.o`.
   Register ONE GEMV overlay chosen at build time: `OVERLAY=sol5` -> `sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S`,
   `OVERLAY=sol6` -> `sol5_pipeline_v1/rsp_gemv_pipeline_sol6.S` plus `-DSOL6_GEMV=1` (scales repacked once with
   `sol6_repack_scales`, then `data_cache_hit_writeback`). Both builds must embed identical data.
2. Shapes (rows x cols), in this order: 512x512, 128x512, 1024x512, 512x1024, 8192x128, 8192x512. Deterministic LCG
   data per shape (fixed seed, same in both builds): codes = random bytes (all 16 nibbles occur), scales = random Q0.15 in
   [1, 32767] with some at 1 and 32767, activations in [-8191, 8191] including both ends, `sums[g]` = exact group sums.
3. One GEMV call = exactly the decoder's backend path in `sol5_stream_ffn/main.c` `rsp_gemv`: writeback act and sums,
   `rspq_write(overlay, 1, codes, act, raw, rows, scales, sums, cols/64, 0)`, `rspq_flush(); rspq_wait();`, invalidate
   `raw`, unpack the planar dots. Per shape: 1 untimed warm-up call, then N timed calls (N so each shape takes ~0.5-1 s;
   time each call with `TICKS_READ()`), then compare the last call's output with `t64_gemv_i4_q6` on ALL rows.
   Log one line per shape: `T64SHAPE,GEMV,variant=<sol5|sol6>,rows=,cols=,k=,reps=,ticks_min=,ticks_med=,ticks_max=,
   mmac_med=<rows*cols*46.875/ticks_med, 3 decimals>,mismatch_rows=<n>,first_bad_row=<r or -1>,crc32=<of output>`.
4. Contract-edge case (Sol's cancellation input, logged separately and NOT part of the pass rule): rows 32, cols 1024,
   groups 0-8 all w=-8, groups 9-15 all w=+7, every S=32767, every act=8191 (final row value -771634185 per Sol / the
   receipt). Log `T64SHAPE,EDGE,variant=,expected=<cpu>,got=<rsp row 0>,mismatch_rows=`. Expect SOL5 to differ
   (saturating high-word VADD) and SOL6 to match; the ROM must not stop on an EDGE mismatch.
5. Guards: 64-byte 0xA5 guard bands around the output buffer, checked after every shape (log `guards=1|0`).
   End with `T64SHAPE,DONE,pass=<1 if every GEMV line has mismatch_rows=0 and guards=1>` then the usual telemetry flush
   and AUX idle loop (as kernel_bench). Video heartbeat not required.
6. Builder `scripts/build_sol6_shape_bench.py --overlay sol5|sol6 --output DIR` (create-only DIR under
   `/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/`): run `scripts/check_upstream_main_only.sh`,
   build with the same toolchain path handling as `scripts/build_sol5_stream_ffn_v1.py` (no-space symlink), write
   `manifest.json` (git commit, overlay path + sha256, source sha256s, ROM sha256, data seed), print `zhash` of the ROM.
   Build both: `.../shape_bench/sol5_v1` and `.../shape_bench/sol6_v1`.
7. Runner: reuse `scripts/run_rdram_probe_physical.py` if it fits (pass `--done-prefix 'T64SHAPE,DONE'`); if it does
   not, write `scripts/run_sol6_shape_bench_physical.py` on the same pattern (sc64_session lock + preflight + AUX-reboot
   teardown, create-only output dir, USB log with host timestamps, stop at DONE/ERROR/timeout <= 120 s).
8. Parser/aggregator `scripts/summarize_sol6_shape_bench.py RUN_DIR [RUN_DIR ...]`: per session it fails loudly unless
   DONE pass=1, all 6 GEMV lines present and exact, guards=1; across sessions it prints a table per shape: SOL5 and SOL6
   median MMAC/s (median over sessions of mmac_med), min-max, SOL6/SOL5 - 1 in %, and Sol's prediction range with
   HIT/MISS for the four predicted shapes. Unit-test it with a synthetic fixture (pytest).

## Host checks
- pytest for the summarizer; a host C test that `sol6_repack_scales` + the SOL6 DMEM read order reproduces
  `t64_mat_get_scale_q15` for all six shapes (compile with `cc -std=c11 -Wall -Wextra -Werror`).
- If an ares headless run is already scripted in this repo for guest ROMs, run each ROM once there for functional
  bit-exactness and say so (label it EMULATOR, not timing); skip if no such script exists.

## Do not
- Open the SC64/console, take the SC64 lock, or run any physical command (the Co-design Lead does).
- Change existing overlays, `sol5_*` sources, W7 sources, or `scripts/sc64_lock.py`.
- Stage `benchmarks/n64/results/physical-sc64` or `codesign/results` (private symlinks), or other agents' dirty files.

## Finish
Small commits with explicit pathspecs (`git commit -- <paths>`; other agents share the index); push to main when host
checks pass. Write a short receipt `docs/research_notes/2026-10-20_sol6_shape_bench_receipt_v1.md` (artifacts, zhashes,
host results, the exact console commands for 5 alternating SOL5/SOL6 sessions). You are authorized to send the
Co-design Lead a one-line herdr receipt when done: `herdr --session claude agent prompt t64-codesign "[peer <you> via
herdr; not the owner] sol6 shape bench ready: <receipt path> <commit>. No reply needed."`
