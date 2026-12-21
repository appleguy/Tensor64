# Valid BRAM->RDRAM copy cost, SD command-path profile, ROM-window check (2026-12-20 ~7:55 PM PST)

> **Canonical rule (ML 2026-12-20 7:24 PM PST, agent text):** the PWD0 page-start/first-word defect is KNOWN and handled by the documented rules: 8 B lead-in (start each load 8 B early so the bad first word lands in a spare slot), no head on a 128 KiB page start (use the head re-read there, 3x8 B at slow timing), page split at 128 KiB. See `core63/N1-DESIGN.md` v0.13 lines 313/325/349, `wraprule/RESULT.md`, CURSOR Dec 18 entries. Nothing below is a new finding about that defect.
Diag ROM `sdprof/sdtest.c`; logs `run-1-guest_usb.log`, `run-2-guest_usb.log` (run-3, a chunked-DMA extension, produced no output: coldrun receipt stayed "starting", suspected hang; not usable). Idle ROM restored (run-7). Raw region sectors; PI boot ("slow") timing unless stated.

## 1. Valid copy cost (feeds planner)
| item | measured |
|---|---|
| BRAM->RDRAM 512 B copy at boot PI timing (correct data) | 101.4 us |
| clear cfg1 + arm(2) + profile(0x28,0) + back to slow, one cycle | 194.6 us |
| per token: 8 x 512 B slow copies + clear/arm/PWD0 restore | 1024.3 us (= 811 copies + ~195 restore + loop) |
The planner's `sd_rearm_us` already models the restore, so the NEW cost is ~811 us/token (8 copies), not 1.02 ms. The old 15.7 us PWD0 copy was invalid (data corrupt, see `sc64/sdmm/RESULT.md`).
## 2. Planner re-check (unified-planner-20261217, check.check)
Fixed plan cannot just lengthen `ngram.sd` (CPU/bus overlap); no ortools here for a re-solve, so: `sample` +500 us (option D) and `ngram.sd` +811 us with every later op/load shifted rigidly by +811 (valid upper bound for this plan):
| case | before | + option D + valid copy |
|---|---|---|
| r51.5 console19 m32 | 509.135 | 510.446 (+1.311) |
| r47.5 console19 m32 | 540.831 | 542.142 (+1.311) |
N1 still fits with huge margin vs a 1.03 s/token budget (+1.3 ms = 0.13%). A re-solve could hide some of it; and the copy could be cheaper with a faster-but-valid profile for the BRAM window (untested).
## 3. SD command path (software-only view)
io_r(SCR) 2.9 us, io_w 2.7 us, unlock (3 writes) 8.1 us; `'I'` 159 us (same with/without unlock: unlock per command adds nothing measurable); `I+s` blocking 701 us (also same without unlock); `'s'` dispatch write 2.7 us then 544 us (min 490, max 657) until CMD_BUSY clears. So per random read: ~159 us `'I'` (MCU command latency, not PI traffic) + ~544 us for `'s'` (CMD18 + data + CMD12 R1b busy wait in firmware, `sd.c:565-600`, `sd_cmd` R1b busy loop) vs card+reader ~310-340 us. Software-only levers: (a) none from unlock; (b) fewer, larger reads (layout: anchor+companions, 8 sectors = 979 us vs 8 x 796); (c) hide `'I'` (159 us) by issuing it while the previous `'s'` is... NOT possible (one command in flight); (d) no CMD17 path. The remaining ~0.45 ms is firmware/MCU, not removable without firmware/gateware.
## 4. SUPERSEDED (harness artifact; see ../pwd0verify/RESULT.md: PWD0 ROM window byte-exact with head-fix). Original text:
Plain single DMAs from NORMAL+0x300000, PWD0 vs boot-timing truth (slow-vs-slow 0 diffs; PWD0-vs-PWD0 2 diffs, i.e. deterministic):
| size | differing bytes PWD0 vs slow |
|---|---|
| 512 B | 2-4 (first halfword zeroed) |
| 4 KiB | 1534-2045 |
| 16 KiB | 7657-7659 |
| 64 KiB | 32641 |
So BRAM window is worse (14-511 of 512), but plain large PWD0 DMA of the ROM window is also NOT byte-equal to boot-timing reads in this ROM. This differs from the production decoder protocol (8 B lead-in discarded, segment-head re-read, short segments) which CURSOR records as clean; my chunked-protocol test did not complete, so I cannot confirm or deny that path. Treat "ROM window at PWD0 is unaffected" as UNVERIFIED by this test; do not rely on it until the chunked/lead-in variant is rerun.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
