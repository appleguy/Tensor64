# RDRAM boundary and PI matrix, bit-masked state compare: one console boot (SCO-188 / SCO-80)

**PHYS diagnostic, UNCLEAN, no independent review.** Run by the Tensor64 Lead on 2026-10-29 from 15:06:39Z to 15:08:13Z under the shared SC64 lock (locked session 94.3 s). Descriptive summary only: the matrix's preregistered interpretation was not applied here and no timing, speed or model claim is made. Stock PI timing throughout (boot tuple 64/18/7/3).

## What ran

- ROM `t64_rdram_geometry.z64`, 671,744 bytes, SHA-256 `8a94d5da03f672272eed8255e903f236125579f670eb15b5811f0cbcdfdf16b9`, built by Source Worker A (SCO-188; state compare masks the MODE current-control field of every chip, mask `0x00C0C0C0`, and RI_REFRESH bit 16, policy `cc_ri_refresh_v1`; changes inside the masks are logged and counted, any change in another bit stops the run).
- One upload-and-reboot acquisition through `scripts/run_rdram_probe_physical.py` at repository commit `a7b56366`, runner SHA-256 `b616c7f4c884834620957592c9dd1266920ff531b4022215314daa44d55600de`. The first attempt (15:05Z) stopped at the repository guard before any console access because the runner's keychain credential helper was unavailable; its log is preserved as `lead-run-00-guard-failed-session.log`. The rerun used the host `gh` credential helper for the read-only `git ls-remote` only (no offline override).
- Private captures: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-boundary-sco188-v1/lead-run-01/` (raw `usb_raw.bin` SHA-256 `e578d920d2436c666c86542cdbce5b79053908d4bf990f0e7bbdc8594d557572`, 799,050 bytes; guest payload SHA-256 `a49787913f194e7385ef051878f1c59cc19bf5e3edd264ed9f8d137113dc306e`; `strict.json`; `run_meta.json`; session log one level up).

## Result

| Check | Outcome |
|---|---|
| ROM readback (671,744 bytes from SDRAM 0) | SHA-256 equals the uploaded ROM |
| Guest | `T64RDGEO,DONE,status=passed,cases=1089,crc32=c7157708`; `AUX_IDLE ready=1` |
| PI integrity | `checked=1323, failed=0`, reference CRC32 `d5de29da`, DOM1 restored to 64/18/7/3 |
| Strict verifier | passed, 1,089 cases, 7 repetitions each, 1,091 state snapshots (boot, one per case, end) |
| Unmasked state | no change in any unmasked bit in any snapshot (a change would have stopped the run) |
| Teardown | session log: `[sc64_session] Teardown: parked console on 019da4e5` (park upload; `run_meta.json` carries a generic teardown label) |

Masked-bit activity (cases whose state differed from boot inside the masks): chip 0 CC field 355 cases, chip 2 409, chip 4 (Expansion Pak) 72, chip 6 (Expansion Pak) 66, RI_REFRESH bit 16 546 cases. The Pak chips therefore do move their current-control field in some cases, which the three-boot SCO-164 run (no stores, Pak chips stable) did not show.

Descriptive timing summary (nominal Count clock 46.875 MHz, uncalibrated; per-case medians of 7 repetitions):

- 900 CPU access cases (1 KiB, 4 KiB, 16 KiB, 64 KiB and 256 KiB; load/store/copy; cache-line, 2 KiB-edge, 1 MiB-bank and 2 MiB-selector placements; offsets -16/0/+16): every case lies within 0.9906 to 1.0221 of its control case. The largest ratio is 1.022 (`boundary_cf_1K_edge2k_d0_+16`); the four ratios above 1.009 are all 1 KiB cases, and only the 1 KiB and 4 KiB sizes have any case more than 0.5% from control (37 cases). This is on the order of the repetition spread, so no placement effect above about 2% is visible in this set.
- 189 PI-DMA cases (cartridge to RDRAM, 16 B to 256 KiB; aligned, cartridge source across a 2 KiB boundary, RDRAM destination across a 2 KiB boundary): 5.267 MB/s (decimal) at 256 KiB for all placements, 5.18 to 5.27 MB/s from 1 KiB up, 4.87 to 5.05 MB/s at 256 B, 3.94 to 4.32 MB/s at 64 B and 2.23 to 2.66 MB/s at 16 B. The placement spread at each size is 19% at 16 B, 9.6% at 64 B, 3.7% at 256 B and under 1% from 1 KiB up; the largest case is 16 B with the source 16 B before a 2 KiB boundary (2.232 MB/s versus 2.650 aligned).

## What this does not show

Anything at a PI setting other than the boot tuple, any cause for the Pak chips' current-control movement, any effect smaller than the repetition spread, whether the 1 KiB +2.2% is real (one boot), any absolute time (Count is nominal), or anything about model speed, fit or quality.

## Residuals

One boot only; repeat boots would be needed for a stability claim. The probe's register labels were corrected by SCO-188 but a rerun of the labels against the documentation is not part of this run. UNCLEAN label retained; no independent review.
