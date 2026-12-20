# sdtest RESULT

Task: SC64 SD raw-interface read benchmark (write + build only; tensor64-sc64 runs it). Source: `sdtest.c` here.

## Build status

- Built on mac.local: `~/T64-build/i16-sc64-sdtest/sdtest.z64` (212,992 B) and `sdtest-full.z64` (17,039,360 B) via `python3 mkrom_h.py sdtest.z64 sdtest-full.z64`. Build succeeded, no warnings shown, no coldrun run.
- Toolchain: `N64_INST=$HOME/.local/share/n64-toolchain`, `make` (n64.mk, libdragon). Makefile links `sdtest.o` + `sc64aux.o` only; `rsp_l1w4r.o` dropped (no RSP work in this ROM). Build dir staged from `~/T64-build/i16-sc64-rdbench` (sc64aux.*, inc/, obj/*.inc, mkrom_h.py) plus the uploaded `sdtest.c` and `Makefile`.
- ROM path on mac: `~/T64-build/i16-sc64-sdtest/sdtest-full.z64` (the padded full ROM for coldrun; `sdtest.z64` is the small ELF-payload). Not run here — tensor64-sc64 runs it on the console.

## ROM design

- Helpers copied from rdbench.c (`REG`/`PI32`/`idle`/`profile`/`slow`/`io_w`/`io_r`/`unlock`/`arm`/`dma_start`, `say`/`flush` USB log, `US(t)=t/46.875`, xorshift `rnd`) and skel.c (`sc64_cmd` with SCR bit31 poll up to 2,000,000 iters + CMD_ERROR bit30 return, `debug_init_sdfs` init, `'C'` config clear).
- SD init: `slow(); debug_init_sdfs("sd:/", -1)` then `sc64_cmd('C', 1, 0, 0, 0)`; test file `t64_sdtest_512m.bin` (512 MiB contiguous) located via FatFs to get `sd_base = fs->database + (sclust - 2) * csize`; all measured reads use the raw `'I'` (sector set) + `'s'` (read to BRAM 0x1FFE0000) SC64 commands — no FatFs in the measured path.
- SD status diagnostic logged in `SD,init=..,open=..,base=..,status=..` where the status word is `byte_swap<<4 | clock50<<3 | block<<2 | init<<1 | inserted` (raw `'i'` command, `SD_OP_GET_STATUS`).
- Tests (2000 samples each, TICKS_READ, `S,<name>,mean/p50/p99/max` in us, plus `err,n`):
  1. `raw_512B` — one `'I'` + one `'s'` count=1 from a random sector; `raw_4KiB` — one `'I'` + one `'s'` count=8. Both to the BRAM window 0x1FFE0000.
  2. `cmd18_16sectors` — one `'s'` count=16 (true CMD18 multi-block, fills the 8 KiB BRAM window exactly) vs `single_16x1` — 16× (`'I'` + `'s'` count=1), each iteration paying full CMD18-count-1 + CMD12 overhead.
  3. `stream_trial("pi_only", 0, 500)` and `stream_trial("pi_with_sd", 4, 30000)` — rdbench `trial()` PI loop (41,280 B records, 128 KiB page split, PWD0 `profile(0x28,0)`, bank-2 ring). The with-SD arm issues one raw 16-sector SD read after every 4 *completed* records, then clears config id 1 (`sc64_cmd('C',1,0,0,0)`) and re-arms (`arm(2); profile(0x28,0)`). It runs until 2000 SD samples accumulate or a 30 s cap.
- Test 3 output lines:
  - `R,<tag>,pb=2,pi_mbs=..,recs=..,ms=..,sd_err=..` for both arms
  - `S,<tag>_sdread,mean/p50/p99/max,err,n` — the read-only SD time
  - `S,<tag>_sdfullcycle,mean,n` — the full clear + re-arm + read cycle time
- Ends with `STATUS,heldout_x5_v6,passed` / `SAVE_DMA_COMPLETE,DONE`.

## Not possible via firmware API

- **CMD17 single-block reads**: `sd_read_sectors()` in the firmware always issues CMD18 (chunked at 256 blocks) + CMD12. There is no CMD17 path. The "16 single-block reads" comparison is therefore 16× (CMD18-count-1 + CMD12) — the closest achievable approximation, each iteration paying full CMD18+CMD12 overhead.
- **Race-free SCR polling while PI DMA is in flight**: `sc64_cmd`'s busy poll uses `io_r`, which calls `idle()` and waits for any in-flight PI DMA segment. A hard PI transaction can also corrupt a PIO read of the SC64 register window (sc64aux.c hazard notes). Test 3's "SD time with PI" is therefore as-measured: it includes PI-segment waits and the `'C'`/`arm(2)`/`profile` re-arm overhead, not purely SD-bus contention; the `_sdfullcycle` line separates the re-arm overhead from the read-only `_sdread` time.
- **BRAM window cap**: the 8 KiB BRAM at 0x1FFE0000 caps one `'s'` transaction at 16 sectors (8 KiB); the boundary `<=` in `cfg_translate_address` admits exactly 16. Larger reads need SDRAM targets.
- **SD reads mutate SC64 config id 1** (ROM write enable set to 4 by SD init/reads), which makes every PWD0 read bad. Every SD section must clear it with `sc64_cmd('C', 1, 0, 0, 0)` and re-arm fast mode (`arm(2); profile(0x28, 0)`) before PWD0 PI reads (t64_sd_fast.h pattern). This overhead is inherent to interleaving SD with PWD0 streaming.

## Unknowns

- `arm()`/SC64_FAST (0x1FFF0040, `0x53430000|m`) semantics are undocumented in the firmware sources; reused from the proven rdbench/skel pattern.
- `sd_base` assumes `t64_sdtest_512m.bin` is contiguous (skel assumption); if the file is fragmented, random sectors may read outside the file. The ROM still measures, just against whatever sector the LBA maps to. The ROM aborts gracefully with `ERR,no test file` if `f_open` fails.
- PI-only baseline reference from the rdbench mac run: ~51.3 MB/s (P0_pi_only). Test 3 results will be compared against this when tensor64-sc64 runs the ROM.

Author: t64-sc64-sdtest-rom (OpenCode lane, model qwen4), session ses_d704fa33fffeMfMGDzjAZZ42qG, work lane/opencode/t64.sc64-sdtest-rom.

DONE lane/opencode/t64.sc64-sdtest-rom completed | 3 lines | /Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/sdtest/RESULT.md
## Console run-1 (Sat 2026-12-19 ~2:00 PM PST, PWD0, SC64 PWD0 gateware; mac ~/T64-build/i16-sc64-sdtest/run-1)
0 errors in every test. SD init ok, status 15 (clock50, block, init, inserted).
| test (n=2000) | mean us | p50 | p99 | max |
|---|---|---|---|---|
| raw 512 B (1 sector) | 795.9 | 793.5 | 816.9 | 1196 |
| raw 4 KiB (8 sectors) | 979.3 | 965.5 | 1125.8 | 1484 |
| CMD18 16 sectors (8 KiB, one command) | 1157.3 | 1148.9 | 1297.9 | 1621 |
| 16 x single-sector commands | 8584.5 | 8579.9 | 8973.6 | 9449 |
Fixed cost ~0.78 ms per command plus ~24 us/sector. One 16-sector command is 7.4x faster than 16 singles.
PI stream (41,280 B records, PWD0): alone 51.105 MB/s. With one SD read (1.13 ms read, 1.34 ms full clear+re-arm cycle) after every 4 records: 8000 recs in 9137.7 ms = 36.1 MB/s overall. Check: 8000 recs alone = 6.46 s; + 2000 x 1.337 ms = 2.67 s -> 9.13 s. So the loss is the blocking SD cycle itself (serial, CPU waits), not PI slowdown; SD read time under PI load (1.13 ms) is about the same as idle 512 B (0.80 ms) + clear/re-arm overhead. Overlapped (non-blocking) SD during PI was NOT tested: the ROM waits for each SD read.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## Annotation for planner (lead review, 2:25 PM PST Dec 19)
- Under-PI SD read (sdtest.c:78) is a 16-SECTOR read (sd_read1(...,16)): compare its 1.13 ms with the isolated 16-sector 1.157 ms, NOT with isolated 512 B 0.796 ms. Clear+re-arm is counted separately (1.34 ms full cycle).
- "single_16x1" (8.58 ms) = one 'I' + 16 'single-sector' 's' commands with auto-advanced sectors (sequential), NOT 16 random reads; do not use 0.536 ms/read for random rows. Isolated random 1-sector = 0.796 ms.
- Run-1 sector start was rnd % 1,048,576 so a 16-sector read could cross the file end by up to 15 sectors; fixed in source to rnd % (1,048,576-15) (affects run-2 onward only; run-1 had 0 errors and the read still returns data). Return value of the clear command (sc64_cmd 'C') is not checked in run-1; add a check in the next revision.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
