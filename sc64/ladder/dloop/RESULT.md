# D loop with kernel work (console run-8, 12-17 12:30 PM PST) — ROM-only, after `sc64deployer reset`
Per token: SD (8 x 512 B fseek+fread) -> clear cfg id1 + unlock + re-arm PWD0 -> 8 x 41,280 B records into a 3-bank RDRAM ring, RSP rsp_l1w4 (40 tiles x 1032 B, groups=1) runs on the previous record while the next streams. 128 tokens.
- bad words: 0 of 128 x 8 x 10,320 (head re-reads included)
- kernel CRC (1,280 result words/record) loaded vs quiet-bus (RSP alone, data copied from PWD4 reference): 0 mismatches of 1,024; quiet-vs-quiet control 0 mismatches; 4 repeat launches identical.
- PI per 41,280 B record: 800.9 us alone (51.5 MB/s) -> 820.9 us with RSP running (50.3 MB/s) = +2.5%
- RSP per record (launch to halt, incl. SP DMA, 128 B result DMA per tile, launch overhead): 764.1 us alone (19.10 us/tile) -> 802.9 us with PI streaming (20.07 us/tile) = +5.1%
- head re-read fix: 52 us per token (24 x 8 B)
- stream+kernel per token (pipeline, 8 records): 9.77 ms incl. head fix = 33.8 MB/s end to end; the RSP (803 us) and PI (821 us) are balanced per record, so neither hides the other
- SD per token: 5.96 ms for 8 x 512 B (planner charges 6.345 ms); 28.5 ms for 8 x 4096 B; clear+re-arm 0.16 ms
- token total: ~15.9 ms (SD 5.96 + rearm 0.16 + 9.77); first token 88 ms (SD init once)
Caveats: SD file is the only known one (sf_mono font, 5,388 B), not the real n-gram table, and the 8 x 512 B pattern is from sdtier/n64-sim, not a true table trace; SD seek cost on a 512 MiB file may differ. Kernel runs groups=1 (64 rows), result 128 B per tile. CPU did nothing but poll during overlap (no CPU cache traffic). Interrupts on only during SD.
Wrapper: ladder/dloop/t64_sd_fast.h (T64_SD_BEGIN/T64_SD_END: slow profile + interrupts on; interrupts off + clear cfg id1 + unlock + arm). Not yet in the decoder tree (the decoder skips SD at PWD0).
Bugs found on the way: result buffer must be >= 128 B x tiles (5,120 B); earlier runs overflowed it.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
