# O3 console attempt: skeleton with async SD + valid BRAM copy (2026-12-20 ~8:40 PM PST) - INCONCLUSIVE
Agent text. `skel.c` (this dir) with macros SDFAST/SDREARM/SDPROF; mac build `~/T64-build/i16-sc64-skel19sd`; logs `run-sdv1-128tok.log` (SDREARM=1), `run-sdv0-128tok.log` (SDREARM=0), `run-sd-boot2-8tok.log`, `run-sd-p3-8tok.log`. Idle ROM restored (run-13). Skeleton = timing-only replay of the 32x3 plan, NOT the real decoder: no CRC-exact output, so the requested "128+ tokens CRC-exact" confirmation is NOT done.
| arm | tokens | ms/token | bad words | copy us | note |
|---|---|---|---|---|---|
| old async (invalid PWD0 copy), m19 run-sd4 | 8 | 516.2 | 0 | 15.8 | copy data invalid |
| pwd3-profile copy + clear + re-arm (SDFAST, SDREARM=1) | 128 | 520.6 (519.8-521.8) | **44,352** | 30.6 | PI stream corrupted after profile switch |
| pwd3 copy, clear only (SDREARM=0) | 128 | 521.0 | **22,460** | 30.4 | same |
| boot-timing copy (8 tok) | 8 | 522.1 | 0 | 104.7 | stream clean |
| pwd3 build re-run (8 tok) | 8 | 522.0 | 0 | 104.9 (not 30: build/flag mismatch, unresolved) | |
## Findings / blockers
1. ms/token in the skeleton is ~521-522 with a valid copy vs 515.3 serialized FatFs (m19) and 510.1 no-SD floor: async SD through BRAM does not beat serialized in this skeleton (SD node 8.5-9.2 ms, 1.6-2.4 ms/token in step/poll work at PI-idle gaps). The planner's 504.585 (async) is not reproduced by the skeleton; the skeleton's own SD node serializes polls at segment boundaries.
2. Switching to the pwd3 profile for the copy (30 us, valid in bramsweep) coincided with PWD0 stream corruption (22-44k bad words/128 tok) in the 128-token runs; the 8-token re-run showed 0 bad with an unexplained 104.9 us copy, so the effect is not isolated (suspect profile-switch residue not covered by the lead-in/head rules, or run-to-run build mix-up). UNRESOLVED.
3. `V,..last_sector_matches_fatfs` stays 0 in every variant even with boot-timing copy and nonzero data, so the in-skeleton content check is not trustworthy (harness issue unresolved; sdprof/sdbram direct tests verified copies correctly).
Conclusion: O3 on the console needs the real decoder tree with an SD-async node (ML to designate); the skeleton cannot confirm it. Planner O3 stays a simulation result.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
