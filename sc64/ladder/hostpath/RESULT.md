# Host-path timing on the console (VR4300, PWD0), 2026-12-20 ~9 AM PST

ROM `ladder/hostpath/hostpath.c` (mac `~/T64-build/i16-sc64-hostpath`, run-1, log `run-1-guest_usb.log`). Runs the lead's REAL `n1_select.h`, `n1_bands.h`, `n1_filter.h`
(repo `tools/n1_pipeline`, copied here unmodified) on SYNTHETIC inputs (stand-ins: random/sorted scores, random f32be logits, random history/weights). COUNT-based, 100 reps.
"coldD" = 16 KiB D-cache thrash before each call (D-cache 8 KiB). I-cache warm after rep 1 (`first` column shows first-call cost). No RSP/PI/SD activity concurrent (isolated CPU cost).

| item | warm mean | coldD mean | planner CPU node |
|---|---|---|---|
| select 256 (128+128), random | 234.6 us | 247.8 us | 281 / 398 us |
| select, ascending (worst: every item displaces) | 432.1 us | 457.9 us | |
| select, descending (best) | 150.3 us | 176.2 us | |
| bands 2048 f32be (8 x 256), no inv | 5806.7 us | 6002.9 us | sample 1068 / 1154 us |
| bands incl. cache-invalidate per band | 6061.8 us | 6051.7 us | |
| filter 8 banks (pos=3) | 345.2 us | 536.2 us | filter 1069 us |
| BRAM->RDRAM PI DMA, boot profile (not PWD0), 512 B / 4 KiB / 8 KiB | 98.8 / 778.9 / 1557.8 us (5.3 MB/s) | | |
| BRAM->RDRAM PI DMA, PWD0 profile(5,4), 512 B / 4 KiB / 8 KiB | 28.0 / 211.9 / 422.0 us (19.4 MB/s) | | |

## Findings (measured; inputs synthetic)
1. **n1_bands (greedy reduction + bitwise CRC32) costs ~5.8-6.1 ms/token on the CPU**, ~5x the planner's sample node (1068/1154 us). The cost is the bit-by-bit CRC (32 shifts/byte, 8192 B). A table-driven or slice CRC (or CRC off the critical path) is needed, or the plan's sample duration is wrong. The plan has zero CPU slack, so this is the highest-value finding. If the CRC is not per-token in production, the reduction alone is far cheaper (not separately measured; follow-up).
2. select: 235-248 us typical, 432-458 us adversarial; fits the planner's 281/398 us only for typical inputs (worst-case 458 us exceeds the 398 us node).
3. filter 8 banks: 345 us warm, 536 us cold, vs planner 1069 us: planner is conservative here (these are the host loops only; the volatile mul/add is included).
4. **BRAM->RDRAM by PI DMA at PWD0 runs 19.4 MB/s (28 us per 512 B sector)**, i.e. one Engram 512 B read costs ~28 us of PI time after the SD completes (~0.22 ms for 7.85 reads/token), not gated by SD but it does hold PI. Boot-profile DMA is 5.3 MB/s (99 us/512 B) and should not be used. Not measured concurrently with the load stream.
5. Cache invalidate adds ~0.25 ms per 8 KiB (warm); negligible when cold.

## Not covered
Concurrent PI/RSP/SD interference, stem-pause timestamps (SD issue / PI wait / SD end), per-node cycle counts of RSP-adjacent CPU code (join, gate, embed), real Engram access pattern (sd-fidelity RESULT not yet consumed), real inputs.

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## Addendum 8:45 AM PST — table-driven CRC32 (ML request), run-3-guest_usb.log
`n1_bands_tbl.h` (copy of lead's header, only the CRC inner loop replaced by 256×u32 table, same poly/init/xorout). Bit-exact: 0 mismatches vs bitwise (token and CRC, 100 reps × 2 modes, synthetic).
| variant | warm | coldD |
|---|---|---|
| bitwise (lead's) | 5806.7 us | 6002.9 us |
| table CRC (+inv) | 1665.4 us | 1661.1 us |
| reduction only, no CRC | 427.4 us | 626.5 us |
Table CRC is 3.5× faster but still ~0.5 ms over the 1.07–1.15 ms node; CRC itself ≈1.2 ms (≈0.15 us/byte). Reduction is 0.43–0.63 ms. Next options per ML: slicing-by-4 / RSP CRC / off-path.

## Addendum 8:55 AM PST — slicing-by-4 (run-4-guest_usb.log), CRC only, bit-exact (0 mismatches)
| | warm | coldD | after filter banks |
|---|---|---|---|
| table CRC (1 KB), approx (bands 1.67 ms − reduction 0.43) | ~1.24 ms | | |
| slicing-by-4 (4 KB) + word loads | 1.088 ms | 1.192 ms | 1.192 ms |
Only ~0.05–0.15 ms gain; the 4 KB table adds D-cache misses (cold 1.19 ms). Bands total with slice4 ≈ 1.5–1.8 ms (CRC + 0.43–0.63 ms reduction, not fused/measured together) vs node 1.07–1.15: still over. Remaining real options: CRC on RSP, drop/sample the per-token CRC (ML/owner call), or off-path. Console left on idle ROM (run-2).
