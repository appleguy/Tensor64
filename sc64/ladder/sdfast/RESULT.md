# SD start-up + per-token SD reads + PWD0 (console, 12-17 12:11 PM PST)
Verdict: FINE. Not impossible, not hard. Needs one extra command after any SD operation.

Cause: SD init sets SC64 config id 1 (ROM write enable) from 0 to 4. While it is 4, every PWD0 read is bad (330,176 of 330,240 words). `sc64_cmd('C', 1, 0)` returns err 0, restores 0, and PWD0 reads are clean again (0 bad). No other config id changes.

Run 6 (true PWD0 window 0x000f0028, ROM padded to 4 MiB, ran after `sc64deployer reset`):
- before SD: 0 bad at 64 B, 4 KiB, 16 KiB, 41,280 B
- after SD init, no clear: 330,176 bad
- after clearing id 1: 0 bad
- 128 tokens, each: slow profile, SD fseek+fread 4096 B, clear id 1, unlock+arm, stream 8 x 41,280 B records at random 128 KiB-aligned starts with 3x8 B head re-reads, compare against a PWD4 reference: 0 bad words in 128 tokens.
- per token: SD read 671 us, re-arm 204 us (total switch ~0.87 ms), stream 6,457 us for 330,240 B = 51.14 MB/s including head re-reads. Total 7,332 us/token. First token 81 ms (SD init, once).
Run 5 (PWD1 window 0x000f0128, same test): 0 bad, 36.2 MB/s incl. head fix (SD read 666 us, rearm 197 us).

Caveats: SD read was 4096 B per token (ML may want a larger read; SD cost scales, not measured). No kernel work running, no D loop. Earlier runs 1-4 used a stale fast-mirror window and were invalid.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
