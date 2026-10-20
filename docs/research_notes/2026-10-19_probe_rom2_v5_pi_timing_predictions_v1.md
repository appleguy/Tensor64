# Probe ROM 2 v5 (true PI pwd=5) frozen predictions (2026-10-19 18:4x PDT, before any v5 run)

**Why v5:** ROM 2 v1-v4 wrote the ROM-header packed DOM1 timing word into `PI_BSD_DOM1_LAT` (0xA4600014) alone; PWD/PGS/RLS
live at 0x18/0x1C/0x20. The v4 "pi_pwd5" cases therefore ran at LAT=5 with the boot PWD/PGS/RLS, which explains the v4 1 MiB
issue-to-completion rate of 5.32 MB/s (`2026-10-19_probe_rom2_physical_results_v1.md`) against 14.76 MB/s for the SD tail probe
(writes the four registers separately) and 14.763 MB/s for trained-G3. v5 writes all four; work cases, frozen work-tick
intervals and verifier are unchanged (manifest diff = PI CRC + ROM sha). ROM `ec47c5fab320f3a028f314f613c67a3f069788fa26713f14ba986c100774367a`.

**T64-codesign predictions (point [80%]), to score against the v5 capture; all are hypotheses, not measurements:**

1. PI 1 MiB `pi_end - issue` median: 71.0 ms = 3.33M ticks [3.20M, 3.60M] (14.2-14.9 MB/s at pwd=5); v4 was 197 ms.
2. CPU GEMV median slowdown under PI vs solo: +1.2% [+0.4, +3.0] (v4: +0.43% at ~36% of the PI->RDRAM write rate; scale with write traffic).
3. CPU cold cache stream (8-64 KiB) slowdown under PI: +3% [+1, +8] (v4: about +1.05%).
4. SP DMA `rsp_load_data` 4 KiB median under PI vs solo: +2% [-5, +10]; 32-512 B: within +/-10% of solo (fixed-cost bound).
5. All 185 overlap records still validate (the longest overlapped work, 128x512 INT4 GEMV at ~18 ms, ends before the ~71 ms PI transfer).
6. Work-tick frozen intervals: SP DMA 0/32 and CPU GEMV 0/32 again (same priors as v4), cache 10/10 unless prediction 3 is far off.
