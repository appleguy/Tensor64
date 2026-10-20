# Held-out ROM B (X5 ping-pong v2): frozen SIM predictions - 2026-10-19 20:3x PDT, t64-codesign

FROZEN BEFORE ANY CONSOLE RUN of ROM B v2. Simulator `codesign/tools/capacity_candidates_v1.py` @ 0deb92b (unchanged); plan
`codesign/tools/heldout_x5_pingpong_plan_v1.json` @ c4df1d6; output `codesign/results/heldout-x5-pred-v1/predictions.json`
(private). ROM v2 6e31230b... (build `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build20_20261019`, SOL5 core 8e73370,
cached-wait overlay, no batched linears, prepared CPU SwiGLU). ROM v1 (1e96c1db, plain e2e_core) was rejected unrun.
Protocol: 128-token context, 1 decoded token, 3 cases interleaved x 3 reps in one ROM/session. Scored quantity: `E2E_TOK` wall
ticks per decoded token (includes the 8 SD reads + their CRC32 in the SD case); `compute_ticks` and per-boundary PI rows are
reported alongside.

| Case | SIM ms/token median [80%] | SIM core_pi_wait | My analytic prior (80%) |
|---|---|---|---|
| ctrl_resident | 439.48 [411.43, 468.44] | - | 430.3 [425, 440] (ROM A ctrl, same SOL5 profile, random INT4: 430.32) |
| x5_pingpong | 520.85 [480.77, 560.93] | 75.63 | 765 [720, 805] |
| x5_pingpong_sd8 | 520.42 [481.20, 559.64] | 68.09 (+ sd_random_read 7.11) | 775 [730, 815] |

Pass rule (W2): |measured - SIM median| / measured <= 10% per case. I EXPECT THE SIM TO FAIL both X5 rows, for two stated reasons:
1. Overlap window. The SIM prices the core stream as 2 group transfers, each overlapping `window = (all non-head stage time) / 2`
   (~200 ms), i.e. as if a group's 3.55 MB could stream under half the token's compute. The ROM's one-buffer schedule can only
   overlap PI with the first two layer-passes of each group: layer 0 of each group is cold (no compute to hide it), layers 1-2
   overlap one layer-pass each, loop 2 reuses the buffer with the PI idle, and group B cannot be prefetched during A's loop 2.
   Analytic: 6 transfers x 1,131,008 B / 14.67 MB/s (PWD=5, SD tail v2 MEASURED-PHYS) = 6 x 77.1 ms = 462.6 ms PI; overlapped
   compute 4 x ~33.6 ms (SOL5 non-head decode / 12 layer-passes) = 134 ms; exposed ~328 ms; plus ~5 ms resident slowdown while PI
   is active and ~1 ms of in-window boundary logging (12 rows, streamed cases only) on top of the 430.3 ms base.
2. SD/PI interaction. The SIM adds the 8 SD reads to the stage sum, which widens its overlap window and LOWERS core_pi_wait by
   7.5 ms, so the SD case is priced 0.4 ms below plain X5. In the ROM the reads run at token start before any PI DMA (serial,
   and SD tail v2 showed SD+PI additive). Prior: X5 + 8 x (0.889 read + ~0.34 bitwise CRC, ROM A) = X5 + ~9.8 ms.
Bytes: the SIM prices 7,108,992 B/token of core PI; the ROM moves 6,786,048 B (packed records, -4.5%).

Also scored (not pass/fail): per-boundary PI transfer and wait ticks (cold vs prefetched), effective PI MB/s, RDRAM high-water
(SIM 6,824,704 B for X5), control vs ROM A control. If the SIM fails as expected, the fix is a schedule-aware core-stream term
(per-transfer windows from the actual prefetch schedule), validated on a second held-out plan, not refit to this run.

## Addendum 2026-10-19 20:5x PDT (before any v2.1 console run): predictions carry over unchanged to ROM v2.1
ROM v2.1 `284059df...` (build `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build21_reps1_20261019`, sources 810e4c6 + SOL5
8e73370; restaged with the committed builder: 25/25 source hashes match, `main.c` differs only by the builder's `X5_BUILD` id line).
Timed path unchanged: the new USB `X5P` debugf lines sit outside `t0..t1` (last prefill progress line is 15 passes before the timed
token). Protocol change only: 1 rep per session (`T64_X5_REPS=1`), 3 sessions, `sc64_console_reset` after each; the three per-case
values are pooled as the 3 reps. The SIM numbers and my priors in the table above are the frozen predictions for v2.1; no edits.
Run 1 of v2 (ROM 6e31230b, 3 reps in one session) timed out at 1120 s with no DONE and no crash line (receipt
`Tensor64-Private/working/heldout_x5_pingpong_v2/captures/20261019_run1/run_receipt.json`); it is not scored.

## Addendum 2026-10-19 21:2x PDT (before any v2.2 console run): predictions carry over unchanged to ROM v2.2
ROM v2.2 `cfe1f0533083d0b13c2e46a0515e22710cd8df24cc76321c1c291ee7e610d148` (build
`/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build22_reps1_20261019`, source 4481f0b, Sonnet medium; reviewed by me). Changes are
failure-path only: named `ERROR,X5_STEP,step=...` lines on every failure return, and `ERROR,`/`STATUS,` lines mirrored to USB by the
shared telemetry logger (emitted only on failure or at the end of the run). The decode logits CRC is now computed once, still after
`t1`. Timed path, assets and oracle (`expected.json` identical to build 21) unchanged. v2.1 session 1 (ROM 284059df,
`captures/20261019_v21_s1`) failed at `x5_pingpong` start without a step name; it is not scored. Same protocol and scored quantity as
the v2.1 addendum. The SIM numbers and my priors in the table above remain the frozen predictions; no edits.

## Addendum 2026-10-19 21:4x PDT (before any build-23 console run): predictions carry over unchanged to ROM build 23
v2.2 session 1 (ROM cfe1f053, `captures/20261019_v22_s1`, 21:16-21:35) ended like v2.1: `x5_pingpong phase=start`, then the
failure path's `SAVE_DMA_COMPLETE,RUN,seq=1` (the only non-DONE flush in this ROM is in `failed:`), then the 1120 s budget; no
`ERROR` line on USB. Cause of the missing line: the builder staged `hardware_telemetry.c` from the 8e73370 pin, so the 4481f0b USB
echo was absent from the ROM. Fixed in ae9f138 (telemetry staged live; the only diff from the pin is the echo). ROM build 23
`85fbebaa4c074a6373637ae8ef52ae2e54288d4ebe06756ef1390482e12c3606` (`/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build23_reps1_20261019`):
staged sources differ from build 22 only in `hardware_telemetry.c`; `expected.json` identical; 17 host tests OK. Not scored: v2.2 s1.
The SIM numbers and my priors in the table above remain the frozen predictions; no edits.

## Addendum 2026-10-19 21:5x PDT (before any build-24 console run): predictions carry over unchanged to ROM build 24
Build 23 s1 (`captures/20261019_b23_s1`, 21:41-21:43) named the failure: `ERROR,X5_STEP,step=core_dir_header,name=x5_core_a.bin,
layers=4278124286` (0xFEFEFEFE). Cause: `load_core_directory` DMA'd the 64 B header into a cached stack buffer with no D-cache
invalidate (libdragon `dma_read` leaves coherency to the caller; every other read in this ROM invalidates), so the CPU read stale
lines. Fixed f03a76e (writeback-invalidate before, invalidate after; setup code outside `t0..t1`). ROM build 24
`76db72d0e7bd2970be56bebb7fd25a8d258b6971362498a53476b56dbd7dd2b8` (`/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build24_reps1_20261019`):
staged sources differ from build 23 only in `main.c` (this fix); `expected.json` identical; 17 host tests OK. Not scored: b23 s1.
The SIM numbers and my priors in the table above remain the frozen predictions; no edits.
