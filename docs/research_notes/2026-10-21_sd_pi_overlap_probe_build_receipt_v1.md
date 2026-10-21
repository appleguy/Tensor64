# SD->SC64-BRAM / PI overlap probe: build receipt v1 (2026-10-21)

Task: `2026-10-21_task_sd_pi_overlap_probe_v1.md`. No console, no SC64 lock, no SD writes. **Compile-checked only; nothing has run on hardware.**

## Artifacts
- ROM: `benchmarks/n64/sd_pi_overlap_probe/sd_pi_overlap_probe.z64` (not committed; rebuild with `make`, `N64_INST=~/.local/share/n64-toolchain`), 229376 bytes, sha256 `085dd1faca199162de58068ff9e935c2f5f782dd5a8edd54a522194f1fdad0ab` (zhash), build id `sd-pi-overlap-v1`. Clean build, no warnings (-Werror inherited from n64.mk).
- Sources: `main.c`, `Makefile` (links `crash_recovery.o` + `sc64aux.o`; `t64_crash_recovery_install()` is the first line of `main()`).
- Host: `scripts/run_sd_pi_overlap_physical.py` (captures to `/Volumes/NVM/Tensor64-Private/working/sd_pi_overlap_probe/captures/<UTC>/`), `experiments/t64_quality/verify_sd_pi_overlap.py`, `experiments/t64_quality/test_sd_pi_overlap.py` (8 tests, passing).

## SOURCE facts re-checked (pinned SC64 a1e7996)
`fw/rtl/memory/memory_arbiter.sv` lines 40-42 gate cfg/USB/SD DMA SDRAM requests on `!n64_scb.pi_sdram_active` (address[26]==0 = SDRAM); `fw/rtl/n64/n64_pi.sv` sets it at ALEH and clears it at `end_op`. Consistent with the task. Only these were re-read; the BRAM-never-gated claim and the CMD_ID_SD_READ BRAM-destination claim were taken from the task text, not re-verified.

## Cases (N, seed)
Seeds are 32-bit LCG states set at case start (`0x5436F100` + offset); LBAs uniform in [8192, 524288] by rejection sampling.
| Case | N | Seed |
|---|---|---|
| C0_BLOCK | 200 | 0x5436F100 |
| C1_ASYNC_ALONE | 200 | 0x5436F101 |
| C2_DMA_ALONE_{4K,16K,64K} | 200 each | no LBAs; chunk = idx%16 of contig region |
| C3_OVERLAP_BRAM_{4K,16K,64K} | 200 each | 0x5436F102 / F103 / F104 (enum order) |
| C4_TOKEN8_contig / _scatter | 50 pairs each, A/B order alternates per pair | 0x5436F105 / F106 (LBAs); scatter chunk offsets from stream seed 0x5436F1A0 |
| C5_COPY_TIMING | 100 (8 sectors = 4 KiB, fast vs slow, order alternates) | 0x5436F107 |
| C6_SDRAM_TARGET_ALONE / _OVERLAP | 20 each, exploratory | 0x5436F108 / F109 |

## Layout and design points
- Contig region: cart SDRAM offset 0x03E00000, 16 x 64 KiB (ends at SD staging 0x03F00000). Scatter window: 48 MiB from 0x00800000, 768 64-KiB slots; ROM is 224 KiB.
- Register access (`sc_issue`, `sc_poll`): IRQs masked, PI idle first, DOM1 set to libcart's 5/12/15/2 (from `0x802F0C05`), restored to 5/5/15/1 and read back; every mismatch increments a counter and fails the trial's `dom1` flag.
- "Slow" copy / reference-CRC timing is the ROM-header DOM1 timing captured from the PI registers at boot (logged in META as `slow_dom1`), not libcart's.
- Reference CRCs for every weight chunk (16 contig + 800 scatter) are taken at boot with the slow timing (about 51 MB; boot cost logged as `OVL_REFS ticks`). C2/C3 use prefix CRCs of the contig chunks.
- Integrity: every async sector is compared with a `cart_card_rd_dram` re-read after the timed window; every weight chunk is CRC32-checked after the window.
- No `debugf` inside any timed window (libdragon's USB log also uses the BRAM buffer).
- Any ERROR bit, timeout (2 s) or PI hang aborts the run and ends in `OVERLAP_DONE,pass=0`; C6 ends the same way on a hang but logs the trial data first.
- C6 pre-reads the staging area (read-only PI DMA) to tell "landed" from stale; no write to cart SDRAM or SD.

## Deviations / not verified
- C0 timing includes only `cart_card_rd_dram` (as spec); no per-phase split.
- The C4 OVERLAP boundary rule issues at boundaries 0..15 until 8 reads are issued; SERIAL does reads 0..7 before chunks 0..7, as specified.
- The ROM's behaviour on hardware (BRAM-target reads truly not gated, ERROR-bit semantics, slot contents surviving PI DMA) is unverified.
- The runner was imported (test) but never executed against the deployer.

## v2 (t64-codesign review, 2026-10-21 12:3x PDT; this ROM is the one the console runs)
- Review vs task b2f62f1 and the pinned SC64 source (mirror a1e7996, local-only): BRAM path ungated (`memory_arbiter.sv:52` vs SDRAM `:42`); SD_READ accepts BRAM 0x1FFE0000-0x1FFE2000 (`cfg.c:705-722`, `:225-229`); BUSY is set by the FPGA on the command write (`n64_cfg.sv:146-152`, no poll race); DATA0/1 writes are ignored while BUSY (`sc_issue_to` checks BUSY first). No ROM logic defect in the timed paths.
- Fixes: C5 per-trial `integ` now reflects its compare (was always 1); a C6 stop/timeout is reported as `c6_complete=0` in OVERLAP_DONE and no longer fails C0-C5 (task: C6 errors are data). Verifier: requires the META line (read_only=1, sd_path, per-case N), trial idx exactly 0..n-1, OVL_SUMMARY integ_fail=0. New scorer `experiments/t64_quality/score_sd_pi_overlap.py`; 12 host tests.
- ROM: build id `sd-pi-overlap-v2` (Makefile default), `N64_INST=$HOME/.local/share/n64-toolchain` (the space-free symlink; the real path has spaces and breaks make), 229,376 B, sha256 `b097141a8a3a7c02abfcfb4421b4886360416c8671f9f93eb777a1b884e62cc4` (zhash). Predictions frozen: `2026-10-21_sd_pi_overlap_predictions_v1.json`.
