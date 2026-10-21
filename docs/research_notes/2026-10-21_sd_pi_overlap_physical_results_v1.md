# SD read into SC64 BRAM overlapped with the PI weight stream: physical results (2026-10-21, t64-codesign)

Owner (2026-10-21 ~11:5x, verbatim): "Can't we overlap some latency of SD card access for engrams with PI bus transfer, because the
SC64 FPGA has a small internal buffer for SD card access?" Answer: **yes, measured on the console.** An SD read issued to the SC64's
8 KiB BRAM buffer runs while a weight PI DMA streams from cart SDRAM. The weight DMA is not slowed, and an 8-read token saves 5.4 ms.

## Source verdict (SOURCE: SC64 a1e7996, local-only mirror `/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/source`)
- `fw/rtl/memory/memory_arbiter.sv:42`: SD-DMA requests to cart **SDRAM** are blocked while `pi_sdram_active` (an N64 PI access to
  0x1000_0000-0x13FF_FFFF; with PGS 15, a whole 64 KiB DMA). `:52`: SD-DMA requests to **BRAM** are never gated. SDRAM, flash and
  BRAM have separate arbiter buses.
- `sw/controller/src/cfg.c:705-722`: `SD_READ` ('s') accepts BRAM destinations, the 0x1FFE0000-0x1FFE2000 window (`:225-229`, 16 sectors).
  `sw/controller/src/sd.c:565-600`: the MCU runs CMD18 + sync + CMD12; the N64 is not involved.
- `fw/rtl/n64/n64_cfg.sv:146-152`: the FPGA sets BUSY on the command write itself, so a poll right after issue cannot race. DATA0/1 writes
  are ignored while BUSY.
- Every earlier "0% overlap" measurement (2026-10-17 `RDRAM_CONC_*`, 2026-10-19 sd_tail_probe, x5 v4-v6 `sd_hold`) used libcart
  `sc_card_rd_dram`. That call waits for the PI to go idle before its first register write and busy-polls the read, so it serializes
  by construction. The hardware never prevented the overlap.

## Run (MEASURED-PHYS, console SC64A9NQ69 under `sc64_session`, parked after)
- ROM `sd-pi-overlap-v2`, sha256 `b097141a8a3a7c02abfcfb4421b4886360416c8671f9f93eb777a1b884e62cc4`. Source = 713622f + review fixes
  aae193b. Predictions frozen in aae193b (12:35:12 PDT) before the session started (12:35:26).
- Capture `/Volumes/NVM/Tensor64-Private/working/sd_pi_overlap_probe/captures/20261021T193526Z/` (`guest_usb.log`, `score.txt`,
  `score_summary.json`). Strict verify **PASS**. Every async read was re-read through libcart and compared byte-for-byte, and every weight
  chunk's CRC was checked against a slow-path reference: 0 integrity failures in 2,000+ trials. DOM1 read back correctly after every restore.
  SD is read-only.

| Case (n) | p50 | Meaning |
|---|---|---|
| C0 libcart blocking read (200) | 0.871 ms | today's path |
| C1 raw async read alone (200) | 0.834 ms total: issue 0.155, busy 0.636 | 0.957x of C0 |
| C2 weight DMA alone 4K / 16K / 64K (200 each) | 0.278 / 1.110 / 4.432 ms | 14.79 MB/s at 64 KiB |
| C3 SD issue + 64 KiB DMA (200) | DMA 4.432 ms (+0.0005%), total 4.643 ms | SD still busy after the DMA in 0/200; 0.211 ms exposed of 0.834 |
| C3 16 KiB / 4 KiB | DMA +0.03% / +0.3%; busy after DMA 0/200 / 200/200 | the 16 KiB DMA already covers the read |
| C4 8-read token, 16 x 64 KiB contiguous (50 pairs) | serial 77.61, overlap 72.18 ms | **saved 5.41 ms/token** |
| C4 same, chunks scattered over 48 MiB (MoE placement) (50 pairs) | serial 77.60, overlap 72.18 ms | **saved 5.44 ms/token**; placement makes no difference (0.9999x) |
| C5 4 KiB BRAM->RDRAM copy, header vs fast timing (100) | 2.66x slower at header timing | copy BRAM at 5/5/15/1 |
| C6 SD_READ to cart SDRAM: alone / with a 64 KiB DMA (20 each) | landed 20/20; hidden 0/20 | the SDRAM target is gated, as the source says |

Scores vs the frozen predictions: **22/24 HIT** (`score.txt`). Misses: P3 issue 155 us vs [5, 120] (point 30): SECTOR_SET is a full MCU
command round trip. P7 fraction of the read hidden under a 64 KiB DMA 0.747 vs [0.75, 0.99] (point 0.91): the exposed part is mostly
that 155 us issue. P10 saved 5.41 / 5.44 ms is a HIT, 1.0 ms below my point 6.4 for the same reason.

## What this means for CDB3 (the S1 pick, 952.4 ms/token MEASURED-PHYS with libcart serialized SD)
- Per Engram read: 0.87 ms serial becomes about 0.21 ms exposed, i.e. 0.68 ms saved per read (MEASURED-PHYS, C4 and C3). For CDB3's
  8 reads per token that is about **-5.4 ms/token, so ~947 ms (ANALYTIC: measured delta applied to the measured CDB3 number; the x5
  runtime still uses libcart)**.
- Extra Engram lookups now cost ~0.2 ms each instead of ~0.87 ms (ANALYTIC per-read cost from C4/C3). CDB3 streams ~200 64 KiB chunks
  per token, so the PI stream is not what limits the read count. The ~0.2 ms MCU issue cost and the 16-sector BRAM window are.
- Next lever (ANALYTIC, not measured): issue SECTOR_SET before one chunk DMA and SD_READ before the next, polling between them. That
  hides most of the 155 us too, about another 1.2 ms/token for 8 reads. Do not target SD reads at cart SDRAM during weight DMA (C6).
- Runtime change: the x5/production SD path should switch from libcart `sc_card_rd_dram` to raw SD_READ into BRAM slots, issued before
  a chunk DMA and copied (BRAM->RDRAM at 5/5/15/1) after it. This becomes part of the SOL11 / CDB3 runtime work.

**Erratum (13:4x PDT):** the captured `score.txt` was printed by the scorer as frozen at aae193b (`measured={!r:.10}`), which
truncates exponents: P5a reads "4.81350090" and P12c "8.53333333" but the values are 4.814e-06 and 8.533e-05 ms
(`score_summary.json`, authoritative). Verdicts were computed on the true values; 22/24 HIT stands (misses P3 issue cost
155.1 us vs [5, 120]; P7 64 KiB hidden fraction 0.747 vs [0.75, 0.99]). Display fixed to `.6g` in 149ce64.
