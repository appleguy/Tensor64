# PWD0 BRAM->RDRAM copy WITH lead-in and head re-read (2026-12-20 7:36 PM PST)
ML request 260608428718788608 (agent text). ROM `sdtest.c`, log `run-1-guest_usb.log` (idle ROM restored run-9). 200 random raw-region sectors, each read into BRAM (0x1FFE0000), truth = unarmed boot-timing copy (`arm(0)`), tests armed PWD0 `profile(0x28,0)`.
| variant (512 B copy) | bad sectors /200 | differing bytes (total of 102,400) |
|---|---|---|
| PWD0 + 24 B head re-read at boot timing | 199 | 94,078 |
| 8 B dummy PWD0 read first (lead-in), then 512 B | 199 | 98,729 |
| lead-in + head re-read | 199 | 94,045 |
| single 1024 B read (first 512 compared) | 199 | 98,755 |
(first 6 sectors: 440-512 of 512 bytes differ in every variant.)
## Conclusion
NOT the known page-start/first-word defect: ~92-96% of payload bytes differ, so the lead-in/head re-read rules do not rescue it. The BRAM window does not serve PWD0 reads at all (the 1 sector in 200 that matches is presumably chance/near-zero data). Inference (not verified in RTL): armed wide-window fast mode covers only 0x1000_0000..0x13FF_FFFF (CURSOR line 34); BRAM 0x1FFE0000 is outside it. So the copy must run at boot ("slow") timing: keep the 0.81 ms/token cost (8 x 101 us) in the planner. ROM/SDRAM streaming at PWD0 is unaffected (pwd0verify/RESULT.md).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
