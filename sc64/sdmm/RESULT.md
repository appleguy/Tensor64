# Root cause: SD async "BRAM copy != FatFs sector" (2026-12-20 ~7:40 PM PST)

> **Canonical rule (ML 2026-12-20 7:24 PM PST, agent text):** the PWD0 page-start/first-word defect is KNOWN and handled by the documented rules: 8 B lead-in (start each load 8 B early so the bad first word lands in a spare slot), no head on a 128 KiB page start (use the head re-read there, 3x8 B at slow timing), page split at 128 KiB. See `core63/N1-DESIGN.md` v0.13 lines 313/325/349, `wraprule/RESULT.md`, CURSOR Dec 18 entries. Nothing below is a new finding about that defect.
Test: `sdmm/sdtest.c` (diag ROM, run `~/T64-build/i16-sc64-sdmm/run-1`, log `run-1-guest_usb.log`). For 6 sectors (0, 2048, 2049, raw-region x3) read via FatFs, then via SC64 `'I'`+`'s'` into BRAM 0x1FFE0000, then PI-DMA 512 B BRAM->RDRAM under three PI profiles; byte-diffed.
| copy PI profile | result |
|---|---|
| boot ("slow") timing | 0 differing bytes on all 6 sectors (data valid) |
| PWD0 `profile(0x28,0)` after `'C',1` clear + `arm(2)` | corrupt: 14-511 differing bytes; first 4 bytes read as 0 and data shifted/duplicated words (e.g. sector 2048: bram `00000000eb769045 5046...` vs fatfs `eb769045 58464154...`) |
| PWD0 without clearing cfg id 1 | also corrupt (similar) |
| async path (non-blocking `'s'`, wait, copy at slow) | 0 differing bytes |
Conclusion: the SD read and BRAM contents are CORRECT. The mismatch in skel-sd (`V,..last_sector_matches_fatfs=0`) came from the BRAM->RDRAM PI copy being done at PWD0, which the SC64 register/BRAM window cannot serve reliably (first word lost, words shifted). Not a DMA/cache-flush-order problem (invalidate before DMA used; all slow-timing copies matched). The earlier arm-B timing (516.2 ms, copy 15.7 us/512 B at PWD0) therefore measured a copy that returned bad data; the SD-read latency numbers stand. Valid BRAM copy must run at a slower PI profile (restore PWD0 after), costing profile switches plus slower copy; not measured here.
Console: idle ROM restored (run-6).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

UPDATE 7:35 PM PST: the BRAM signature (first bytes 0, shifted words) was tested against the known page-start rule: it is NOT that defect. See sdbram/RESULT.md (lead-in and head re-read do not fix it; ~95% of bytes differ).
