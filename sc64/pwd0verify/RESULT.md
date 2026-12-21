# PWD0 production protocol, byte-exact check vs boot-timing truth (2026-12-20 7:25 PM PST)

> **Canonical rule (ML 2026-12-20 7:24 PM PST, agent text):** the PWD0 page-start/first-word defect is KNOWN and handled by the documented rules: 8 B lead-in (start each load 8 B early so the bad first word lands in a spare slot), no head on a 128 KiB page start (use the head re-read there, 3x8 B at slow timing), page split at 128 KiB. See `core63/N1-DESIGN.md` v0.13 lines 313/325/349, `wraprule/RESULT.md`, CURSOR Dec 18 entries. Nothing below is a new finding about that defect.
ROM `sdtest.c` (4 MiB sweep) / `sdtest12.c` (12 MiB); logs `run-3-4MiB-sweep.log`, `run-4-12MiB.log`. Idle ROM restored (run-8). Region NORMAL+0x300000.., 128 KiB pages.
Method: per page, truth = unarmed read (`arm(0)`, boot timing 40/12/7/3); test = `arm(2)` then profile (lat,pwd,15,rls); then production head-fix (24 B re-read at boot timing over the head). Compared word-for-word.
## Result: reconfirms the known behaviour: PWD0 + documented head re-read is byte-exact (12 MiB x2). Not a new finding.
| config | MiB | payload bad words | head words bad (first 6) | bad after 24 B head-fix | DMA MB/s |
|---|---|---|---|---|---|
| PWD0 (0x28,0) | 12 | 0 | 96 (1 word/page, 96 pages) | **0** | **48.6** |
| PWD0 repeat | 12 | 0 | 96 | **0** | 48.6 |
| PWD1 (0x28,1) | 12 | 0 | 0 | 0 | 35.9 |
4 MiB sweep: PWD0 variants lat 0x18..0x40 all 0 payload bad, head 1 word/page, 48.5-48.8 MB/s (latency does not change speed); rls1 35.9, rls2 27.9; PWD2 27.9, PWD3 22.7, stock (5,4) 19.2 MB/s; all 0 bad after head-fix.
So 47.5 MB/s stands (48.6 raw DMA rate, 128 KiB pages, head-fix included separately). No PI-timing sweep needed: PWD0 is already clean.
## Why my earlier sdprof ROM-window diffs (and CURSOR line 52-54 contradiction) appeared
Truth reads must be taken UNARMED (`arm(0)`) and test reads ARMED; in sdprof (and run-2 here) both were armed/boot-timing mixed: armed mode with boot timing is not a valid mode (comparison armed-boot vs armed-boot differed ~100% here). Corrected comparison is clean. The old "1534/7657/32641 bytes differ" figures are an artifact (also the first halfword/word of each transfer = the documented head defect). Superseded: sdprof/RESULT.md section 4.
Limit: ROM image here is 16.25 MiB, so 12 MiB tested, not 32 MiB; production CRC-exact decoder runs corroborate. Not tested: SD streaming concurrently (see run-93 ladder/sdtok).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
