# 16 experts x 64 wide D bench (ML request), console 2026-12-17 11:45 AM PST
ROM `ladder/hw16/hw16.c` (mac ~/T64-build/i16-sc64-hw16/run-1, raw `run-1-raw.txt`), existing rsp_l1w4 kernel, ROM-only, interrupts off, 48 iterations, per full 512-row output = sum over 16 experts' 64-column slices.
| scheme | launches | prep | RSP phase | CPU join | best total |
|---|---|---|---|---|---|
| 16 x (512x64), join after each launch | 16 | 348 us | 3,553 us | 4,366 us | **8,270 us** |
| 16 x (512x64), join of launch p-1 overlapped with launch p | 16 | 348 | 4,561 (RSP wait stretched by the join) | 4,500 | **5,188 us** |
| 2 x (512x512) = 16 groups in 2 launches (proxy for the one-launch design), serial | 2 | 230 | 2,680 | 551 | **3,462 us** |
| same, join overlapped | 2 | 230 | 2,687 | 569 | **3,180 us** |
| 1 x (512x512) | 1 | 109 | 1,340 | 246 | 1,696 us |
| 1 x (512x64) | 1 | 22 | 223 | 249 | 493 us |
Findings: (1) RSP time per 64-wide group falls from 223 us (single) to 167 us (8 groups per launch) - fixed launch cost ~56 us per launch; 16 separate launches cost 3,553 us RSP vs 2,680 for two 8-group launches (-25%). (2) The CPU float join dominates the separate scheme: 273 us per launch x 16 = 4.4 ms vs 0.55 ms for 2 launches; this is the real saving (-3.8 ms). (3) Total: 8.27 -> 3.46 ms serial (2.4x), 5.19 -> 3.18 ms with overlap (1.6x). Overlapping the join with the next launch stretches the RSP phase +28% (CPU float and RSP share RDRAM), so overlap recovers less than ideal.
Caveats: a single launch of 16 groups is not possible with this kernel (operand holds 8 groups in 1568 B of DMEM; 16 groups need 3.1 KB), so the measured proxy is 2 launches of 8 groups on CONTIGUOUS weights. A real gather of tiles from 16 RAM addresses needs a small ucode change (8-entry address table in DMEM plus a per-stripe offset, about 6 scalar instructions per 1032 B tile against ~5 us of tile compute); not built or measured, expected effect on the DMA side none (same 1032 B DMAs). Outputs differ between schemes because the proxy sums different activation slices; this is a timing bench, not a numerical check.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
