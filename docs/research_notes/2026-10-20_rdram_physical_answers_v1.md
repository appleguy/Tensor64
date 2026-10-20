# RDRAM physical answers v1 (B-P1 inventory, B-P2 s1 and B-P2 v2 strict capture; EBUS A-P1 run 08:51 PDT 10-20)

Owner questions (23:5x 10-19): (1) 9th bit: "how slow exactly? Could it still be useful?" (2) "Do we think we know how to get the
best performance out of RDRAM? Physical geometry ..., how the expansion pak behaves, tuning timing (possibly even differently for
onboard vs expansion pak!)". Priors: note d63a9fd (B4 frozen for B-P1), B-P2 predictions 8219ccd (frozen 01:14:10 PDT, before capture).

## Captures (all MEASURED-PHYS, console SC64A9NQ69, 2026-10-20 01:14-01:15 PDT, sc64_session lock, AUX-reboot teardown OK)
- B-P1 `t64_rdram_readonly.z64` dd340e62: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0114-bp1/`.
  Guest DONE passed (8 patterns, baseline read, PI baseline all passed) but **START, RI and DEVICE lines were lost**: the
  runner starts the USB debug reader after `upload --reboot`, and this ROM prints its inventory in the first ~0.2 s. Parser
  rejects the log (no START). Needs a rerun with a start delay (the register inventory is the B-P1 deliverable).
- B-P1 rerun `t64_rdram_readonly.z64` 046ad058 (f2068e7: 3 s start delay, sources otherwise unchanged):
  `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0124-bp1v2/` (01:24 PDT, lock, AUX teardown OK).
  Complete log: START, RI, 4 DEVICE lines, 8 patterns, PI baseline, DONE passed. Strict parse passes after 76639a9 (RI_ERROR
  raw 0x7 = nack+ack+bit2 is set at the boot snapshot and unchanged after discovery: left by IPL3's own probing, the ROM never
  clears it). Parsed: `parsed_bp1.json` in the capture dir.
- **B-P2 v2** `t64_rdram_geometry.z64` a78a1be0 (c90e344, receipt 79cb050; predictions frozen 870dba7 before the build):
  `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0137-bp2v2/` (01:37 PDT, lock, AUX teardown OK). **Strict verify
  passes** (`summary.json`): 152/152 cases, DONE crc32 57b96149, PI 63 checks 0 failed, DOM1 restored, slices 4 (ids 0/2/4/4).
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
3. **Expansion Pak: two 2 MiB dies whose DEVICE_ID registers both read 4** (corrected after B-P1; s1 had said "one device").
   B-P1 reads chips 0, 2, 4, 6 (libdragon's chip ids, one per 2 MiB): all four answer, each reports 2 banks x 512 rows x 2 KiB
   with the ninth bit; IPL3 configured 4 chips (RI_REFRESH multibank 0xF, memory size 8 MiB); chip 6 has its own REF_ROW
   (0x818 vs 0x18 on chips 0/2/4) but its DEVICE_ID decodes to 4, not 6. B-P2 s1 deduplicated devices by decoded id, so it
   reported 3 devices and skipped the 6-8 MiB ROW probe. Its timing cases address memory by physical slice, so every s1 number
   stands. Per libdragon rdram.c ("4 MiB chips are actually two different 2 MiB chips in the same package") this is the
   expected part. B-P2 v2 tests whether chip 6's ROW register follows 6-8 MiB reads and times d2-d3 pairs.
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

## B-P1 register inventory (MEASURED-PHYS, 20261020-0124-bp1v2; byteswapped values, libdragon decode)
| Register | chip 0 (0-2M) | chip 2 (2-4M) | chip 4 (4-6M, Pak) | chip 6 (6-8M, Pak) |
|---|---|---|---|---|
| DEVICE_TYPE | 100019b4: v1, 2 banks, 512 rows, 2048 cols, ninth bit 1, low_latency 0 | same | same | same |
| DEVICE_ID (decoded) | 0 | 2 | 4 | 4 |
| MANUFACTURER | 0x0005 (NEC), code 0 | same | same | same |
| DELAY | 0b1a3b2b | same | same | same |
| RAS_INTERVAL | 040a1c10 (raw 101c0a04 = IPL3's NEC word) | same | same | same |
| MIN_INTERVAL | e0c04000 | same | same | same |
| MODE (current control) | 80c04006, CC field 30 | 80c04006, 30 | 80c00016, 26 | 80c00016, 26 |
| REF_ROW | 18 | 18 | 18 | 818 |
| ADDR_SELECT | 0 | 0 | 0 | 0 |
RI: MODE 0x0e, CONFIG 0x40, SELECT 0x14, REFRESH 0x007f3634 (clean 52, dirty 54, auto, optimize, multibank 0xF), LATENCY 0x0f,
ERROR 0x7 (sticky from boot). **Onboard and Pak have identical timing registers (DELAY, RAS_INTERVAL, MIN_INTERVAL), the same
manufacturer (NEC) and the same geometry; the only difference is the boot-calibrated output current (CC 30 onboard, 26 Pak).**
B4 scores (d63a9fd): geometry 2/512/2048/ninth bit (95%) HIT; RI MODE/CONFIG/SELECT/REFRESH multibank 0xF (90%) HIT;
RAS_INTERVAL one of the two IPL3 words (80%) HIT (NEC word on all four); onboard same manufacturer (90%) HIT; onboard vs Pak
differ in manufacturer or RAS (50%) MISS (they differ only in current); ADDR_SELECT identical (75%) HIT; RI_LATENCY 0x0F (90%)
HIT; "4 devices found" HIT for responders (4 chips), with the chip-6 id readback anomaly above.

## Scores vs frozen predictions (8219ccd), s1
In range: P1 (lw 350-371 vs 400 [300,550]), P2 (ld 370-385 vs 430), P2r (1.04-1.06), P3 (sw 112-123 vs 250 [120,450]; d3 111.5
just below lo), P5 (Pak/onboard 0.971 lw, 0.983 fill), P6, P7 (1.224 vs 1.25), P8 = class a (bank bit 20, per-bank rows; I gave
0.33), P9, P10, P10b (1.254, knee 1K->2K), P12 (1.16-1.18), P13a (158-173 vs 158), P13b (546-568 vs 495, +10.5%), P14, P15a
(1.038-1.060, top edge), P15b (+0.019), P16a (831,9xx vs 825,000, +0.8%), P16b, P18 class a, P20 (lw 1.35-1.43 MB/s, ld
2.6-2.7 MB/s latency-only). OUT: P4 (device spread 1.059, d0 bank 0 effect), P11 (d0 64K fill 441.6 vs 461 [447,475], -4.2%;
the ROM 2 anchor was taken in a different context, possibly with VI active), P13c (SP 1 KiB spread 1.092), P19 (3 ids, not 4).

## B-P2 v2 results (MEASURED-PHYS, 20261020-0137-bp2v2; overhead-subtracted ns per access unless noted)
**Expansion Pak = two independent dies.** Alias check (ROW register 128, bank-1 field = row << 17): touching 4-6 MiB rows 5 / 300
moves chip 4 to 5 / 300 and leaves chip 6 at 511; touching 6-8 MiB rows 5 / 300 moves chip 6 and leaves chip 4. Chip 6's idle
open row 511 in bank 1 = the top of RAM (libdragon stack). d2-d3 pairs 354.0 (bank 0) / 353.9 (bank 1) = cross-device hits.
**The VI was scanning out during every case until the blank phase**: at ROM start VI_CONTROL 0x3202 (16-bit RGBA, AA resample),
origin 0x06F200 (inside d0 bank 0), width 640, V_CURRENT moving. The ROM never touches the VI, so this is the SC64 menu's scanout
surviving the AUX reboot. After `VI_CONTROL = 0` (same run):
| Case | VI active | VI blanked | change |
|---|---|---|---|
| uncached lw, d0 bank 0 / d0 bank 1 / d1 | 371.6 / 350.7 / 350.9 | 344.0 / 344.2 / 344.2 | -7.4% / -1.9% / -1.9% |
| pair S=1M d0 (bank 0 involved) / S=512K d0 (row miss) | 372.3 / 433.2 | 344.0 / 424.2 | -7.6% / -2.1% |
| cached fill ns per 16 B line, 64 KiB, d0 / d1 | 441.5 / 427.3 | 413.5 / 413.5 | -6.3% / -3.2% (38.7 MB/s) |
| SP DMA ticks per 1 KiB, d0 / d1 | 172.2 / 165.9 | 157.9 / 157.8 | -8.3% / -4.9% (304 MB/s) |
So the s1 "d0 bank 0 is slower" effect is the VI framebuffer's row conflicts (gone when blanked), and an active 640-wide scanout
also taxes every device by ~2% (CPU uncached), ~3% (cache fills) and ~5% (SP DMA). With the VI blanked, onboard and Pak, bank 0
and bank 1 are identical to 0.1%. Repeatability: 122 of 126 s1 cases repeat within 2% (median 0.11%); the 4 outliers are
uncached `sw` (store buffer, +-6-10%) and single 16 KiB SP DMA windows (+-4-5%), i.e. short windows that land on different VI
fetch phases; with the VI blanked SP DMA d0 = d1 = 157.8-157.9. Contention cases repeat s1 within 0.1%.

## Scores vs frozen v2 predictions (870dba7)
V1 slice map 0/2/4/4 (0.95) HIT; V2 separate die (0.75) HIT; V3 d2-d3 pairs 354.0 / 353.9 in [345,365] HIT; V4 d0 bank 1
350.7 in [345,356] HIT; V5 bank-0 penalty 20.9 ns in [12,28] HIT; V6 VI active (0.55) HIT; V7 blanked bank-0 penalty -0.2 ns
in [-3,6] HIT; V8 fill ratio 1.000 HIT; V9 SP DMA ratio 1.0006 HIT; V10 blanked row-miss pair 424.2 vs [425,442] **OUT by 0.8 ns**
(I assumed the VI only hurt bank 0; it also taxes every access ~2%); P-R1 122/126 within 2% (prediction 0.85) HIT at the set
level, 4 cases OUT as listed. Residual summary: the only miss is the unpredicted global VI tax.

## EBUS A-P1 result (MEASURED-PHYS, console SC64A9NQ69, 2026-10-20 08:51:12-08:51:18 PDT, sc64_session lock, AUX-reboot teardown)
Owner selector 06:4x 10-20 "Run ~9:00 AM"; run once, no retry. ROM `build_v2/t64_ebus_probe.z64` sha256 `fe15e31c...24020`
(receipt `2026-10-20_ebus_ap1_build_receipt_v1.md` addendum, 6343a01). Capture
`/Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/capture_20261020-085111/` (zhash: `usb_log.txt` 02906d68...278120,
`summary.json` e742958a...a629c5, `run_meta.json` 1e2dfcb6...a0863). Strict verifier `benchmarks/n64/ebus_probe/verify_capture.py`:
status passed, 245/245 windows, 0 invalid (MI_MODE bit 8 read back set in every window), EBUS off after every window and at
FINAL, VI blanked, END CRC ok, locked session 6.1 s. **No freeze.**

| Pred. (frozen d63a9fd) | Observed | Score |
|---|---|---|
| (a) EBUS `lw` returns bits 3:0 only, upper bits 0 (70%) | max value 0xF over 175 read windows | HIT |
| (b) after `sw 0x1` nibble 0b0011, after `sw 0x00010000` 0b1100 (55%) | `sw 0` -> 0000, `sw 0x1` -> 0011, `sw 0x00010000` -> 1100, `sw 0xFFFFFFFF` -> 1111 | HIT |
| (c) EBUS write then EBUS read returns the written nibble (85%) | 80/80 windows, no mismatch | HIT |
| (d) EBUS write also overwrites the data word (60%) | data overwritten in 80/80 windows | HIT |
| (e) a later normal store changes the nibble (75%) | changed in 15/15 sequences, exactly the ares trajectory | HIT |
| (f) uncached cost 20 [12, 35] ticks; `lw` 1.2 [0.7, 2.0] MB/s, `ld` 2.2 [1.2, 3.8] MB/s | `lw` 17.84 ticks = 380.5 ns -> 1.31 MB/s; `ld` 18.63 ticks = 397.5 ns -> 2.52 MB/s; EBUS `sw` 8.39 ticks = 178.9 ns -> 2.79 MB/s (medians, 5 reps x 128 accesses, Count 46.875 MHz) | HIT |
| (g) no hang (90%) | complete, AUX teardown, no owner reset needed | HIT |

Decision rule (A5): proceed to A-P2 only if (d) and (e) are both false. Both are true -> **Part A closed; A-P2 not built.**
Reading: on this console the ninth bit of each byte is a copy of bit 0 of its 16-bit halfword whenever the CPU writes, in normal
or EBUS mode (b, e), and an EBUS write stores the data word as well (d). The hidden bits therefore carry no information beyond
the data already stored. Not measured: PI/SP DMA writes and RDP writes (ares derives DMA hidden bits from data the same way;
the RDP coverage writer is the only independent writer in ares and is not a bulk payload channel) - EMULATOR/ANALYTIC only.

## Answers to the owner (final for this round)
**(1) 9th bit, how slow and is it useful (answered by A-P1, MEASURED-PHYS 08:51 PDT 10-20).** The ninth bit holds **no
independent data** on this console: every CPU write sets each byte's hidden bit from bit 0 of its halfword, and an EBUS write
overwrites the data word too, so there is nothing extra to store. Cost, measured in EBUS mode: read 380 ns per `lw` (4 hidden
bits, **1.31 MB/s**) or 398 ns per `ld` (8 bits, **2.52 MB/s**); write 179 ns per `sw` (4 bits, 2.79 MB/s); CPU-only and
uncached, ~6x slower than PI streaming (14.7 MB/s). **Useful for model capacity: no (zero bytes gained).** The run did not
freeze; no owner reset was needed. Only DMA and RDP writes remain untested on silicon, and neither offers a bulk write channel
for independent bits (ares), so we stop here. Earlier estimate (access cost 344-372 ns, ~1.2-1.4 / 2.3-2.7 MB/s) held.
**(2) Best RDRAM performance.** Yes, now measured. Geometry: 4 x 2 MiB NEC dies (2 onboard, 2 in the Pak), 2 banks each
(address bit 20), 512 rows (bits 19:11), 2 KiB pages, one open row per bank; open-page hit ~344 ns uncached, row miss +80-89 ns.
Expansion Pak behaves exactly like onboard memory (same timing registers, same measured speed; only boot-calibrated output
current differs), so there is nothing to tune separately for it, and IPL3 already programs NEC's datasheet RAS timing; tighter
timing could at most shave part of the +80 ns row miss, which our sequential weight stream almost never pays. The levers that
measurably matter, in order: **(a) blank the VI (or keep its framebuffer small and out of hot banks) during token generation:
-5% SP DMA time, -3 to -6% CPU cache-fill time, -2 to -7% uncached; (b) place PI landing slabs in a different bank (bit 20) or
die from the slab the RSP is reading (-2% SP DMA under PI); (c) page-local CPU working sets (fills +17.6% when every line opens
a new row).**

## What changes for SIM v2.3 and the Pareto v3 stretch rows
- SIM v2.3: the calibration runtime `benchmarks/n64/bench.c` calls `console_init()`, so its captures (and any ROM that leaves
  the menu's scanout running) include the VI tax; SIM ms are therefore VI-active numbers. Add a VI-state term: VI-off scales
  SP-DMA-bound time x0.95 and CPU cache-fill-bound time x0.97 (MEASURED-PHYS factors from this capture, applied ANALYTIC to
  the stage model). ANALYTIC token impact on the v3 picks: ~-1 to -3% (most stages are RSP-compute-bound), to be confirmed by
  one bench.c decode run with the VI blanked during generation (next probe). Also: the RDRAM model needs no per-device or
  per-bank placement term once the VI is off (0.1% spread), and row misses cost +80-89 ns per access, not a bank-count term.
- Pareto v3 stretch rows (RDRAM high-water +0-10% over 7,597,480 B): new recovery lever = drop or shrink the console
  framebuffer during generation (320x240x16-bit = 153,600 B single, 307,200 B double-buffered; 2.0-4.0% of the safety limit),
  which also removes the VI tax. The 9th bit gives no capacity at all (A-P1, MEASURED-PHYS: hidden bits mirror the data). The Pak's dies need no placement rule. Ring/ping-pong rows should keep PI landing slots in the bank opposite the
  RSP read slab.

## Next
1. DONE 08:51 10-20: EBUS A-P1 ran once, 7/7 frozen predictions hit, Part A closed (section above).
2. Probe: bench.c decode with the VI blanked during generation (VI-on vs VI-off ms/token, frozen prediction -1 to -3%).
3. SIM v2.4: VI-state term and framebuffer bytes in the memory model.
