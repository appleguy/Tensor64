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

## Results (added 19:2x PDT after the run; predictions above unchanged)

**Evidence class:** MEASURED-PHYS. Capture `benchmarks/n64/results/physical-sc64/probe-rom2-v5-20261019/` (private; strict verifier:
74 cases, 370 records, 185 validated PI overlaps). Analysis: `codesign/tools/analyze_probe_rom2_v1.py` ->
`codesign/results/probe-rom2-v5-analysis-20261019.json` (private).

| # | Prediction | Measured | Verdict |
|---|---|---|---|
| 1 | PI 1 MiB 3.33M ticks [3.20M, 3.60M] | 3,339,443 ticks = 71.24 ms = **14.72 MB/s** (v4: 197 ms) | inside: the DOM1 fix took effect |
| 2 | CPU GEMV slowdown under PI +1.2% [+0.4, +3.0] | **+0.27%** median (p10-p90 +0.14 to +0.55; 32 pairs) | OUTSIDE (lower): the scalar C GEMV is not RDRAM-bound even at full PI load |
| 3 | Cold cache stream slowdown +3% [+1, +8] | +3.31 / +3.78 / +3.72 / +3.75% (8-64 KiB); warm 4 KiB +0.03% | inside |
| 4 | SP DMA 4 KiB under PI +2% [-5, +10]; 32-512 B within +/-10% | 4 KiB +3.0 / +3.7%; small sizes -8.3% to +8.8%, except 32 B mod16 0 at +10.3% (126 -> 139 ticks) | inside; 9/10 small inside |
| 5 | All 185 overlap records validate | 185/185 | inside |
| 6 | Work intervals SP 0/32, GEMV 0/32, cache 10/10 | 0/32, 0/32, 10/10 | inside |

**Readings for the simulator (C lane):** at true pwd=5 (14.7 MB/s of PI writes into RDRAM), CPU-side contention is
**x1.003 for scalar GEMV** and **x1.037 for cold line-fill streaming**, and SP DMA is **x1.03-1.04 at 4 KiB** (consistent with
U08's x1.0427). These replace the v4 values, which were taken at ~36% PI load. Solo SP DMA at 4 KiB measured 661/673 ticks against
583/596 in v4 (same code path, different build). Treat about 12% as the current build-to-build spread for this API boundary.
The CPU+SP+PI three-way case is still unmeasured.
