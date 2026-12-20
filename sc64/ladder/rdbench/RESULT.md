# rdbench: PWD0 RDRAM bank and VI arms (Dec 18, ~2:10 PM PST)
ROM-only run on console, `rdbench.c` (this dir), log `run-2.log`. Each trial 300 ms, 3 repeats, results identical to <0.1%.
Load: PI streams 41,280 B records at PWD0 (128 KiB page split) into bank 2 ring; RSP gemv (33,024 B weights, rsp_l1w4r) back-to-back. Timing only, no data check.

| arm | PI MB/s | RSP µs/run |
|---|---|---|
| A0 RSP only | - | 340.9 |
| P0 PI only | 51.33 | - |
| B1 same bank | 49.04 | 344.0 |
| B2 same die, other bank | 49.67 | 344.0 |
| B3 other die | 49.67 | 344.0 |
| V0 VI blanked (CONTROL=0), B3 placement | 49.67 | 344.0 |
| V1 640x240 16bpp full frame, FB in PI bank 2 | 48.30 | 344.8 |
| V2 sync kept, 320-wide, 24-line band | 49.67 | 344.0 |
| V3 640 full frame, FB in bank 6 (unused) | 48.30 | 344.8 |
| V2c band, FB bank 6 | 49.67 | 344.0 |
(same-bank RSP placement, rb=2: V0 49.04, V1/V3 48.17, V2 49.04)

Findings
- Bank/die placement of RSP weights vs PI destination: no effect beyond the ~3% PI loss from RSP running at all (P0 51.33 -> 49.67). B1 costs a further 1.3% (49.04).
- Full 640x240 scanout costs PI 2.8% (49.67 -> 48.30), RSP +0.2%, independent of which bank holds the framebuffer (V1 = V3). So VI cost is bus bandwidth, not bank conflict; V3 gives no benefit.
- Shrunk band (V2/V2c, 320-wide, 24 lines) costs 0.0% (below resolution): same as blanked.
- ms/token (PI-bound token ~511 ms): V1/V3 ~ +14 ms; V2 ~ 0 ms; V0 0. RSP side +0.2% of ~224 ms = <0.5 ms.
- Not measured: TV/capture re-lock after blank-to-scanout. Needs a capture device or display observation; none is wired to this console. Blank = VI CONTROL 0 (no sync). Not tested: a blanked-with-sync variant (CONTROL type=0 but timing kept), no timing needed because V2 band already costs nothing.
- Implication: a 24-line text band with sync kept is free; a once-per-token full-frame window is not needed for RDRAM reasons. Full-frame is ~14 ms/token if held on.

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
