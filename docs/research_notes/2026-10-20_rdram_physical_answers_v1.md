# RDRAM physical answers v1 (DRAFT: B-P2 s1 in; B-P1 inventory and B-P2 strict rerun pending)

Owner questions (23:5x 10-19): (1) 9th bit: "how slow exactly? Could it still be useful?" (2) "Do we think we know how to get the
best performance out of RDRAM? Physical geometry ..., how the expansion pak behaves, tuning timing (possibly even differently for
onboard vs expansion pak!)". Priors: note d63a9fd (B4 frozen for B-P1), B-P2 predictions 8219ccd (frozen 01:14:10 PDT, before capture).

## Captures (all MEASURED-PHYS, console SC64A9NQ69, 2026-10-20 01:14-01:15 PDT, sc64_session lock, AUX-reboot teardown OK)
- B-P1 `t64_rdram_readonly.z64` dd340e62: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0114-bp1/`.
  Guest DONE passed (8 patterns, baseline read, PI baseline all passed) but **START, RI and DEVICE lines were lost**: the
  runner starts the USB debug reader after `upload --reboot`, and this ROM prints its inventory in the first ~0.2 s. Parser
  rejects the log (no START). Needs a rerun with a start delay (the register inventory is the B-P1 deliverable).
- B-P2 `t64_rdram_geometry.z64` f5d08de3 (s1): `.../captures/20261020-0114-bp2/`. Same race lost START/META/ADDR/ORDER, so the
  strict verifier rejects it; guest also emitted `ERROR,device_count_mismatch,found=3,expected=4` (a wrong ROM assumption, see
  below) so DONE says failed. **All timing ran and every data line arrived:** DONE crc32 a1a625ad == CRC over the 138 CASE +
  ROWREG lines in log order; 138/138 cases; PI 63 checks, 0 failed, DOM1 restored. Lenient summary
  `summary_lenient_s1.json` (script `/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/scripts/bp2_s1_lenient.py`, same per-case
  math as verify_capture.py, header checks skipped). Lost: META (vi_control, mi_version, dom1_boot), ADDR (heap/stack, pi_src),
  so the PI reference CRC is not host-checked in s1.

## B-P2 s1 numbers (overhead-subtracted ns per access unless noted; 7 reps; p90/p10 <= 1.013 everywhere checked)
| What | d0 (0-2M) | d1 (2-4M) | d2 (4-6M, Pak) | d3 (6-8M, Pak) |
|---|---|---|---|---|
| uncached lw, sequential | 370.6 | 350.0 | 349.9 | 349.9 |
| uncached ld | 384.7 | 369.8 | 370.1 | 369.7 |
| uncached sw | 123.1 | 123.1 | 123.3 | 111.5 |
| pair, same 2 KiB row (S=8..1K) | 353.8-354.4 | 353.8-354.3 | 353.7-354.3 | 353.8-354.3 |
| pair, same bank other row (S=2K..512K) | 433.1-433.6 | 433.0-433.6 | 433.2-434.0 | 432.8-433.7 |
| pair, S=1M (other bank, bit 20) | 372.7 | 354.1 | 354.3 | 354.5 |
| cached fill ns/16 B line, 16K / 64K / stride 2K | 441.0 / 441.6 / 513.9 | 428.0 / 426.9 / 502.0 | 427.6 / 427.0 / 501.7 | 427.7 / 426.9 / 501.1 |
| SP DMA raw, ticks per 1 KiB / 4 KiB transfer | 172.6 / 568.4 | 158.1 / 546.5 | 166.8 / 547.8 | 167.6 / 547.2 |
Overhead baselines (cached-hot same kernels, ns/access): walk lw 58.7, ld 58.0, pair 25.5, sw 70.2. Cross-device pairs: d1-d2
353.9, d0-d3 354.2 (= same-row cost). Stride walk d1/d3: s4 350, s64 355.7, s512 370.5, s1K 386.8, s2K..64K 438.5-439.1.
Contention (512 x 1 KiB SP stream vs one 256 KiB PI DMA at 5/5/15/1): SP alone 84,750-84,907 ticks; SP+PI same device and
same bank (sp1_pi1, sp2_pi2, sp3_pi3) x1.058-1.060; different device (sp1_pi2, sp2_pi1, sp3_pi1) x1.038-1.042; PI alone
831,894-832,014 ticks = 17.75 ms = 14.77 MB/s; PI with SP x1.0025-1.003; PI busy at SP end in 100% of reps.

## What it shows
1. **Geometry (settles the datasheet disagreement):** each device keeps one open row per bank; bank = address bit 20 (1 MiB
   banks), row = bits 19:11 (512 rows), page/column = bits 10:0 (2 KiB). Evidence: pair costs (S=1M is a hit, 2K..512K miss) and
   the RDRAM ROW register (reg 128): byteswapped value holds bank-0 row << 1 in bits 9:1 and bank-1 row << 17; k=11..19 move the
   bank-0 field one bit each, k=20 rewrites the bank-1 field. ADDR_SELECT reads 0 on d1 and the Pak device.
2. **Open-page policy, measured miss penalty:** page hit ~350-354 ns, row miss +79 ns (pair) / +89 ns (stride walk), i.e. latency
   is dominated by the fixed CPU->RCP->RI request path, not the DRAM core. Cached 16 B line fill 427 ns (37.5 MB/s) sequential,
   502 ns (+17.6%) when every line opens a new row. Stride knee exactly at the 2 KiB page.
3. **Expansion Pak = ONE register device (id 4) answering register slots 4-7**, onboard = two 2 MiB devices (ids 0, 2, each
   answering two slots); 3 devices, not 4 (B4 assumption and P19 wrong; B-P1's 2 KiB scan stride is fine). All 8 slots report
   type_raw b4190010. Whether the Pak's upper 2 MiB is a second bank pair or more rows of the same banks is untested (no
   d2-d3 pair, no ROW probe for d3 because the ROM capped devices at 3): B-P2 v2 adds both.
4. **Pak vs onboard performance: identical** for uncached reads/writes, row hit/miss, cached fills, SP DMA 4 KiB, PI DMA. No
   reason to place data by onboard vs Pak.
5. **Device 0 bank 0 (0x000000-0x0FFFFF) is slower**: uncached lw +20.6 ns (+6%), cached fill +14.6 ns/line (+3.4%), SP DMA
   1 KiB +9-14 ticks/transfer, and the S=1M pair (one side in d0 bank 0) +18.6 ns; d0 bank 1 is normal. HYPOTHESIS: another
   bus master keeps opening rows there, most likely the VI scanning a framebuffer left active from boot/menu (B-P2 does no
   display init; vi_control was in the lost META line). If true, any production ROM with an active display pays this on the
   bank holding its framebuffer; blank the VI or keep hot data out of that bank. B-P2 v2 test: print VI origin/width/control,
   re-run d0 cases after blanking the VI.
6. **PI vs SP contention:** sharing the bus costs SP ~4%; landing PI in the same bank as the SP stream costs ~2 pp more (6%).
   Design rule: put PI landing slabs (ring slots) in a different bank (bit 20) or device from the slab the RSP is reading.
   PI itself is unaffected (+0.3%).

## Scores vs frozen predictions (8219ccd), s1
In range: P1 (lw 350-371 vs 400 [300,550]), P2 (ld 370-385 vs 430), P2r (1.04-1.06), P3 (sw 112-123 vs 250 [120,450]; d3 111.5
just below lo), P5 (Pak/onboard 0.971 lw, 0.983 fill), P6, P7 (1.224 vs 1.25), P8 = class a (bank bit 20, per-bank rows; I gave
0.33), P9, P10, P10b (1.254, knee 1K->2K), P12 (1.16-1.18), P13a (158-173 vs 158), P13b (546-568 vs 495, +10.5%), P14, P15a
(1.038-1.060, top edge), P15b (+0.019), P16a (831,9xx vs 825,000, +0.8%), P16b, P18 class a, P20 (lw 1.35-1.43 MB/s, ld
2.6-2.7 MB/s latency-only). OUT: P4 (device spread 1.059, d0 bank 0 effect), P11 (d0 64K fill 441.6 vs 461 [447,475], -4.2%;
the ROM 2 anchor was taken in a different context, possibly with VI active), P13c (SP 1 KiB spread 1.092), P19 (3 ids, not 4).

## Answers so far
- (1) 9th bit, how slow: an EBUS read is an uncached access: measured 350-371 ns latency + ~58 ns loop = ~0.41 us per lw ->
  0.5 B of hidden bits per access = **~1.2-1.4 MB/s via lw, ~2.4-2.7 MB/s via ld** (8 hidden bits per 64-bit access), CPU-only,
  ~5x slower than PI streaming and ~130x slower than SP DMA; reading all 1 MiB of hidden bits would take ~0.4 s. ANALYTIC-from-
  MEASURED: the EBUS mode itself is not exercised. Useful only if A-P1 shows independent writes (ares model says no: capacity
  gain 0); even then only for small, rarely read data (e.g. 10 KB/token ~4 ms), not weights.
- (2) Mostly yes now: geometry and policy are measured (above). The weight stream (1 KiB sequential SP DMA) is already page-ideal;
  the levers are bank separation of PI landing vs SP reads (~2% of SP-DMA time under PI), page-local CPU working sets (cached
  fills +17.6% when page-hostile), and keeping the VI framebuffer (if any) away from hot banks. Onboard vs Pak behave the same.
  Per-device timing registers (RAS/DELAY/MODE/manufacturer) await the B-P1 rerun.

## Next (fresh session)
1. B-P1 rerun: add `wait_ms(3000)` after `debug_init_emulog()` in benchmarks/n64/rdram_probe/main.c (B-P1 does console_init, so
   its VI is active), rebuild (`make -C benchmarks/n64/rdram_probe readonly N64_INST=/Users/tech/.local/share/n64-toolchain`,
   copy to build_bp1, zhash), commit, run, parse. Runner fix: treat `<prefix>,ERROR` as non-terminal (stop on DONE/AUX_IDLE).
2. B-P2 v2 (Sonnet medium task): 3 s start delay; device map from unique ids with size from id spacing (sum = memory size);
   ROW probe per 2 MiB slice incl. d3; META adds VI_ORIGIN/WIDTH/V_CURRENT; new pairs d2-d3 (0x500000/0x700000, 0x400000/
   0x600000) and VI-blanked repeats of d0 and d1 controls at the end; freeze predictions for the new cases before the run.
3. Then finish this note (strict s2 numbers, B-P1 inventory, SIM v2.3 and Pareto v3 stretch implications) and offer EBUS A-P1.
