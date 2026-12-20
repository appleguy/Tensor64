# m19 skeleton: SD async-through-BRAM arm (2026-12-20 ~1 PM PST) — PWD0, 8 tokens each, 0 bad words

Source `ladder/skel-sd/skel.c` (skel-dma + `sdA_step`, `SDASYNC=1`): at every PI segment boundary (PI idle) the SD node issues `I`+`s` (1 sector → BRAM 0x1FFE0000), polls SCR no sooner than 900 µs later, then clear cfg1 + re-arm PWD0 + 512 B BRAM→RDRAM PI copy; 8 reads/token. Logs `run-sd3-sd-async.log` (invalid probe, see below), `run-sd4-sd-async.log`.

| arm | ms/token (8 tok) | note |
|---|---|---|
| serialized FatFs SD (skel-dma run-2) | 515.07–515.61, mean 515.30 | 8 blocking reads, PI idle |
| async BRAM, polling from first boundary (run-sd3) | 510.02–510.31, mean 510.13 | INVALID: SCR busy bit read clear at once (read latency 6 µs, impossible); effectively "no SD" floor |
| async BRAM, poll ≥900 µs after issue (run-sd4) | 516.15–516.33 (tokens 0–4: 516.1–516.3) | SD node 8.08 ms (read 906 µs + lag), 2,347 sdA_step calls/token, step cost 1.17 ms/token PI-idle, copy 15.8 µs, err=0 |

Findings: (1) A no-SD floor is ≈510.1 ms, so the SD path costs ≈5.2 ms serialized and ≈6.0 ms async in this skeleton — async through BRAM does NOT beat serialized here (+0.9 ms), because the clear/re-arm/poll work lands on PI-idle gaps (1.17 ms/token) and the 8 reads are strictly serial (≈1.0 ms each end to end). The planner's 509.1→504.1 expectation (SD fully hidden under PI) is not reproduced. (2) Early SCR polling at PWD0 profile returns bogus values (sr0=0x00005440 etc.), so polling must wait the known ~810–900 µs. (3) UNRESOLVED: the BRAM→RDRAM copy does not match FatFs reading the same sector (V,0/V,1 mismatch), though contents change every read; PWD0 word-0 repair or the 's'/sector mapping may be the cause. Timing above stands as skeleton cost; data validity of the async arm is NOT established. Console left on idle ROM.

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
