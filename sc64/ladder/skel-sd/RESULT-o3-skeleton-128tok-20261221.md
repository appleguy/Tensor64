# O3 skeleton, 128 tokens, serialized vs async SD (2026-12-21 ~1:55 AM PST) - O3 FAILS the 3 ms rule
Agent text. Scope per ML (relay 260703940616753152, peer text): timing + exact SD bytes, NOT logits. The real 32x3 decoder, integer reference and packer for the new export do not exist (N1-DESIGN gate 3), so this is the timing skeleton (`skel.c`, 32x3 plan order of PWD0 loads, RSP slots, SD reads).
| arm | tokens | ms/token | bad PWD0 words | SD fails | note |
|---|---|---|---|---|---|
| async SD, boot-timing BRAM copy (SDREARM=1, 104.7 us copy), `run-sk-async-128tok.log` | 128 | **522.479** (522.32-522.63) | 0 | 0 (err=0) | SD node 9.2 ms, step cost 2.25 ms/token |
| serialized FatFs, 8 blocking reads, PI idle (m19 skel-dma run-2, earlier binary, not re-run today) | 8 | 515.30 | 0 | 0 | `../../m19/RESULT-sd-async.md` |
| no-SD floor | | 510.1 | | | m19 |
Async - serialized = **+7.2 ms/token (worse)**; rule required async to win by >= 3 ms. Per ML's rule: adopt serialized, drop O3 from the planner.
Caveats: (1) the serialized baseline is a different binary of the same plan, 8 tokens, from Dec 19. A same-binary serialized arm (SDASYNC=0 in this file) gave 521.6 ms and 42,624 bad PWD0 words (`run-sk-serial-128tok.log`), unexplained; I did not use it. (2) SD-data CRC: the skeleton's FatFs check (V lines) fails in every variant, so SD byte exactness is not shown here; sdprof/sdbram direct tests verified the copy paths. The xsum/changed fields only show data varies per token. (3) Planner predicted -5.05 ms/token for async; the skeleton shows +7.2: the skeleton's polling/clear/copy/step work (2.25 ms/token) lands on PI-idle gaps and the 104.7 us boot-timing copy x8 is on the critical path. This is a statement about this skeleton's placement, not a proof the planner placement cannot win; the planner's measured-constant model (28.4 us copy) needs the pwd3 copy, which is the separate PWD0-corruption item.
Idle ROM restored (run-14).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
