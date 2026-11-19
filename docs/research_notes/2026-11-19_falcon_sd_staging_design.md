# Falcon SD streaming: stage large SD reads in cart SDRAM and hide them under compute (design, b-5fbif.21)

Status: DESIGN, tensor64-lead 2026-11-19. Numbers are ANALYTIC from the measurements cited; none is a prediction from Tick. Physical measurement of step 1 decides the plan.

## Where the token goes now (MEASURED-PHYS)

Run physical-20261119T022631Z-res52, commit 681242a01, 32/32 token IDs and logits CRCs vs oracle 45fc7a17: 26.92 s/token. Split per token: raw SD 13.6 s (51.4 MB), cart-SDRAM PI DMA 3.2 s (52.05 MB, 16.3 MB/s), RSP + CPU + epilogue about 9.9 s. In the SD-bank build the ring pump is synchronous (no PI interrupt) and every read blocks, so these three add serially and the PI is idle during all compute.

## Why the SD path is slow: our request size, not the card

`falcon_sd_read_plan.h` caps a read at `SD_CARD_READ_MAX_SECTORS 16` (8 KiB) because libcart's `cart_card_rd_dram` reads through the SC64's 8 KiB BRAM buffer: SECTOR_SET, SD_READ to BRAM, busy-poll, then PI copy BRAM to RDRAM, about 12.6k times per token at 2.17 ms each.

SC64 firmware (local mirror, a1e7996, `sw/controller/src/cfg.c` CMD_ID_SD_READ) accepts up to 0x7FFFFF sectors per command and any SDRAM, flash or BRAM destination. `sd.c` switches the card to 50 MHz high speed when it supports it.

Fit from measured points: raw single-sector read 0.155 ms issue plus 0.636 ms busy (2026-10-21 overlap probe C1); 16-sector request 2.17 ms, of which 0.55 ms is the 8 KiB PI copy at the C2 rate. That gives about 0.58 ms of fixed busy per command and 0.055 ms per sector (about 9.3 MB/s card streaming). Fixed overhead is two thirds of each 8 KiB request.

| SD_READ size | per command | effective |
|---:|---:|---:|
| 16 sectors (today) | 1.61 ms + 0.55 ms PI copy | 3.8 MB/s measured |
| 512 sectors (256 KiB) | 28.8 ms | 9.1 MB/s |
| 2048 sectors (1 MiB) | 113 ms | 9.3 MB/s |

## Constraints (MEASURED-PHYS and SOURCE, from 2026-10-21_sd_pi_overlap_physical_results_v1.md and 2026-10-21_sc64_fpga_datamover_survey_v1.md)

- The SC64 memory arbiter gates SD-to-SDRAM transfers while the N64 PI is active on SDRAM. Probe C6 showed an SD_READ into cart SDRAM landed correctly in 20/20 trials but was hidden under a concurrent 64 KiB PI DMA in 0/20. So SD-to-SDRAM can overlap CPU/RSP compute, during which the PI is idle, but not PI DMA.
- SD_READ into BRAM does overlap PI DMA (C3/C4: 5.41 ms saved per 8 reads) but is limited to 8 KiB per command.
- SC64 register access only with the PI idle and interrupts masked; DOM1 timing restored and read back (pattern in `benchmarks/n64/sd_pi_overlap_probe/main.c`, `sc_issue_to`/`sc_poll`).
- The MCU runs `sd_read_sectors` synchronously inside command handling. Keep each SD_READ at or under about 256 KiB (about 29 ms) so the SC64 AUX/USB handling and the 50 ms AUX bound noted in `falcon_decoder.c` are respected.
- Staging region: the probe's SD_READ target 0x3F00000 received data correctly. The 7 MiB above the USB-debug window (0x3900000-0x3FFFFFF) is the natural ring. Staging there is worth more than using it for a second resident segment (about 1.5 s/token).

## Options, priced (ANALYTIC; inputs above; compute 9.9 s and resident PI 3.2 s held fixed)

| option | token s | gain vs 26.92 |
|---|---:|---:|
| Second resident segment above 0x3900000 (previous plan) | 25.45 | 1.5 s |
| A. Staged big reads, still serial: SD_READ 256 KiB to an SDRAM ring, then PI DMA to RDRAM | 21.9 | 5.0 s |
| B. A plus prefetch: issue the next chunk's SD_READ before each compute window, poll after | 16.3 lower bound | up to 10.7 s |

If the card or MCU path actually caps near 5 MB/s at large sizes, A gains nothing (26.5 s), but B still reaches about 16.6 s because the SD time stays under the 9.9 s of compute. B is the robust gain. A is its stepping stone and the measurement that pins the rate.

## Plan

1. Measure on the console: SD_READ to an SDRAM staging address at 16, 128, 512 and 2048 sectors (busy time, landed-bytes CRC against `cart_card_rd_dram`), plus SDRAM-to-RDRAM PI at 256 KiB. Read-only on the SD; no SD writes.
2. Build A: two or more 256 KiB slots at 0x3900000 and up. The streamed remainder of the bank is read by SD_READ into a slot, then one PI DMA into the ring. Check 32/32 IDs and CRCs on Ares (TestFS path unchanged) and physically.
3. Build B: per layer, after the weights for layer L are in RDRAM and before RSP/CPU compute on them, issue SD_READ for the next staged chunk(s). Poll (PI idle, interrupts masked) after compute; never issue resident PI DMA while an SD_READ is in flight, or accept the stall. Record exposed SD time per token.
4. Before/after at unchanged parity on b-5fbif.21.

Fewer bytes (sub-8-bit QAT, b-5fbif.23) multiplies with all of this.
