# BRAM-window PI timing sweep: fastest valid copy (2026-12-20 ~8:05 PM PST)
ROM `sdtest.c` (sweep, run-1) and `sdtest2.c` (armed confirmation, run-3). Truth = unarmed boot-timing copy. Idle ROM restored (run-11). Agent text, console evidence.
## Sweep (run-1): 288 profiles (lat 0x10/20/30/40 x pwd 0x12..0 x rls 3..0 x pgs 7/15), 512 B..8 KiB reads from a 16-sector BRAM fill
- Valid (0 diff): every pwd >= 3. Invalid: pwd <= 2 (pwd 2: ~14k bytes differ, pwd 1/0: ~16k). Latency (0x10..0x40), pgs 7/15 do not affect validity; rls 0 is fastest; pgs 15 marginally faster.
- Fastest valid: lat 0x10, pwd 3, rls 0, pgs 15.
## Armed confirmation (run-3), production state `arm(2)` + PWD0, switch to candidate, copy 512 B, switch back to PWD0; 100 random raw sectors each
| profile (lat,pwd,pgs,rls) | bad sectors | copy 512 B | switch back |
|---|---|---|---|
| 0x10,3,15,0 | 0/100 | **28.4 us** | 0.4 us |
| 0x20,3,15,0 | 0/100 | 28.7 us | 0.4 us |
| 0x10,4,15,0 | 0/100 | 32.4 us | 0.4 us |
| 0x40,0x12,15,3 (boot) | 0/100 | 102.9 us | 0.4 us |
Per token (8 copies): 227 us (was 811 us at boot timing); the profile switch is 0.4 us and no arm/clear cycle is needed for the copy itself (the post-SD `'C',1` clear remains). Saves ~0.58 ms/token vs the 0.81 ms in the planner. NOTE: debugf while PWD0-armed loses output (print after `slow()`).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
