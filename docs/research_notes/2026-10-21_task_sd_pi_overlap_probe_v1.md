# Task: SD->SC64-BRAM async read overlapped with the PI weight stream (probe ROM + runner + strict verifier; no console)

Owner (2026-10-21, verbatim): "Can't we overlap some latency of SD card access for engrams with PI bus transfer, because the SC64 FPGA has a small internal buffer for SD card access?" / selector "Do it before SOL11" / "Make sure you're using the SC64 agent skills to really push the SC64 to its maximum capability to achieve intelligent MoE + Engram overlap".

## Why (SOURCE, pinned SC64 a1e7996 at /Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/source; local-only, never copy its text here)
- `fw/rtl/memory/memory_arbiter.sv`: separate SDRAM / flash / BRAM buses. SD-DMA requests to **SDRAM** are gated by `n64_scb.pi_sdram_active`; requests to **BRAM** are never gated.
- `fw/rtl/n64/n64_pi.sv`: `pi_sdram_active` is set at ALEH for ROM 0x1000_0000-0x13FF_FFFF and cleared at `end_op`; the 0x1FFE_0000 buffer (BRAM, 8 KiB) sets no flag. With our DOM1 PGS=15 a 64 KiB weight DMA is one PI page, so SD->SDRAM would stall for the whole chunk, SD->BRAM should not.
- `sw/controller/src/cfg.c` `CMD_ID_SD_READ` accepts BRAM destinations; `sd.c` `sd_read_sectors` = CMD18 + sync + CMD12, run by the MCU, not the N64.
- libcart `sc_card_rd_dram` (libdragon `src/libcart/cart.c`) = SECTOR_SET + busy-poll, SD_READ to 0x1FFE0000 + busy-poll, then PI DMA BRAM->RDRAM; libdragon `io_write` (`src/dma.c`) spins `while (__dma_busy())` first. So every measured "concurrent" case so far (2026-10-17 `RDRAM_CONC_*`, 2026-10-19 sd_tail_probe, x5 v4-v6 `sd_hold`) issued the SD command only after the weight DMA ended: serialized by construction, not by hardware.

## Build (new dir `benchmarks/n64/sd_pi_overlap_probe/`)
ROM `main.c` + Makefile modeled on `benchmarks/n64/sd_engram_probe.c` and `benchmarks/n64/sd_tail_probe/` (reuse their init, PRNG, ticks, USB log, `t64_crash_recovery_install();` as the first line of `main()`, link `crash_recovery.o` + `sc64aux.o`). Read-only SD: **never issue SD_WRITE or any write to the card.** Random LBAs uniform in the x5 v6 span [8192, 524288] (`heldout_x5_v6/x5v6_engram.h`), fixed seeds per case, logged.

Raw async API in the ROM (no libcart inside timed windows; all register access only when PI status shows no DMA/IO busy, interrupts masked around each access):
- `sc_issue(lba, slot)`: DOM1 = ROM-header/libcart timing (save + restore exactly as libcart `__cart_acs_get/rel`; x5 v6 does the same at `x5v6_main.c:446-465`), write DATA0=lba, CMD='I', poll !BUSY (bounded, timeout = fail), write DATA0=0x1FFE0000+512*slot, DATA1=1, CMD='s', restore DOM1 5/5/15/1, return without waiting.
- `sc_poll()`: one SCR read (same timing rule); returns busy / done / error (ERROR bit -> fail with DATA0/DATA1 logged).
- `sc_copy(dst, slot0, nslots, timing)`: PI DMA BRAM->RDRAM (fast 5/5/15/1 or slow header timing), then `data_cache_hit_invalidate`.

Cases (each logs per-trial raw ticks for every phase; order below; N per case in brackets):
- C0 `BLOCK` [200]: `cart_card_rd_dram(buf, lba, 1)` (today's path).
- C1 `ASYNC_ALONE` [200]: sc_issue, spin sc_poll to done, sc_copy fast 512 B. Phases: t_set (to SECTOR_SET !BUSY), t_issue (SD_READ writes), t_busy, t_copy.
- C2 `DMA_ALONE_{4K,16K,64K}` [200 each]: weight DMA from cart SDRAM 0x1000_0000+off at 5/5/15/1.
- C3 `OVERLAP_BRAM_{4K,16K,64K}` [200 each]: sc_issue, start the weight DMA immediately, wait DMA, then sc_poll (log busy_at_first_poll and extra spin ticks), sc_copy fast 512 B. Total and phases.
- C4 `TOKEN8_SERIAL` vs `TOKEN8_OVERLAP`, interleaved A/B per trial [50 pairs], with chunk addresses `contig` (16 x 64 KiB from one region) and `scatter` (16 chunks at PRNG 64 KiB-aligned offsets over a 48 MiB SDRAM window, the MoE expert placement; 2 x 50 pairs): SERIAL = 16 chunks with `cart_card_rd_dram` of reads 0..7 at chunk boundaries 0..7 (today's x5 pattern); OVERLAP = same chunks, at each boundary sc_poll and, if done, sc_issue the next read into slot j; after the last chunk drain the rest and one 4 KiB sc_copy of slots 0..7.
- C5 `COPY_TIMING` [100]: 4 KiB BRAM->RDRAM at fast vs slow timing.
- C6 `SDRAM_TARGET` [20, exploratory, last]: SD_READ to SDRAM staging 0x13F00000 (a) alone, (b) overlapped with a 64 KiB DMA; log rc/ERROR, completion ticks and whether the bytes landed. Any error here is DATA, not a ROM failure; a hang must still end through the crash/AUX path.

Integrity (strict, all trials): after each timed window (outside timing) re-read the same LBA with `cart_card_rd_dram` into a second buffer and compare all 512 B of every async read (C1, C3, C4, C6); CRC32 of every weight chunk vs a reference CRC of the same SDRAM range taken at boot with the slow path; DOM1 registers read back after every restore. Log one `T64BENCH,...` line per trial plus a summary per case and a final `T64BENCH,OVERLAP_DONE,pass=<0|1>`.

Host: `scripts/run_sd_pi_overlap_physical.py` (copy the pattern of `scripts/run_sd_measured_physical.py`: `with sc64_session(...)`, `--wait-lock`, stdin kept open, upload, capture to `/Volumes/NVM/Tensor64-Private/working/sd_pi_overlap_probe/captures/<UTC stamp>/`, park ROM on exit) and `experiments/t64_quality/verify_sd_pi_overlap.py` (strict: every case present with its N, every integrity compare true, no ERROR outside C6, DOM1 read-backs = 5/5/15/1, prints per-case p50/p90/p99 per phase in us and `PASS`/`FAIL` with reasons; JSON summary next to the capture). Host tests (`experiments/t64_quality/test_sd_pi_overlap.py`): parser + verifier on synthetic captures, including one failing integrity line and one missing case.

## Rules
- No console, no SC64 lock, no SD writes. Build the ROM (`make` in the new dir) and report its sha256 (zhash) and size; build receipt `docs/research_notes/2026-10-21_sd_pi_overlap_probe_build_receipt_v1.md` (paths, sha256, case list, N, seeds, what is compile-checked only).
- Run `scripts/check_upstream_main_only.sh` first. Commit only your files with a pathspec (`git commit -m ... -- <paths>`; the checkout is shared, other files are dirty), push to main.
- If a SOURCE fact above is wrong in the pinned source, stop and report it instead of working around it.
- Result: commit id, ROM sha256, host-test count, and any deviation from this spec.
