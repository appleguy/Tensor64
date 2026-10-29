# RDRAM row-pair kernel v3: strict-acceptance run after the v2 capture (SCO-154 / SCO-80)

**Status: frozen before the v3 capture. Evidence class HOST-BUILD plus the v2 PHYS diagnostic below; no independent review.** Written and committed by the Tensor64 Lead on 2026-10-29 before the v3 console run.

## What v2 showed (PHYS diagnostic, UNCLEAN; capture `rdram-rowpair/20261029T151655Z-v2`, raw SHA-256 `397473a351189b2fc9e11629fa9be3e9d10769bb26d5fa56cadba9c4dc6ffa8b`, ROM `4c2d606d...`, readback match, park upload)

- All 168 sample rows and the Count/VI calibration record were captured. Calibration: 94,023,334 Count ticks over 120 VI field rollovers at the nominal 59.94 Hz field rate gives 46,964,655 Hz, 0.19% above 46.875 MHz, **inside the preregistered 1% band (prediction 5)**. It is a cross-counter estimate against nominal region timing, not an SI-traceable clock calibration.
- Samples replicate v1 to within 0.1% of each case (load conflict excess 3.83 ticks/access, stores +5.30; crossings equal to same row). This is a replication, not a blind test.
- The guest still reported `DONE,status=failed` because its boot-to-end Pak compare flagged chip 2 `mode` 0640c080 to 0640c0c0, the MODE current-control field that SCO-164 showed moving with no stores (the refresh-row cursor is already excluded). That is a defect in the probe's compare, not in the measurement; the strict verifier correctly refused the capture.

## What changed for v3

Commit `163a06cfa0b689b1ea89b580f5d303f9862d48f3`: the guest and the verifier now ignore only the MODE register bits `0x00C0C0C0` (the current-control field) in the boot-to-end compare; any other MODE bit or any other RDRAM field still rejects, as does any RI or PI timing change. Timed kernels, case list (SHA-256 `bc743c7b425e0c44f6f23555d9f098e8208e06114bcea8b112c5ea1da7829bbc`) and calibration are unchanged. ROM SHA-256 `7406a1b109be3713e2c62b25cd4b531bef2cbe44ba4622180332e0202200c527` (196,608 bytes). Receipt: `2026-10-29_rdram_rowpair_build_receipt_v3.json`. Host tests: 11 verifier tests (one new, covering the masked and the rejected MODE change) and 6 runner tests pass. No emulator gate: the ROM logs only over the SC64 USB channel (see the v2 preregistration).

## Rule for the v3 run

Exactly one capture. If the strict verifier passes, the capture is an accepted diagnostic (still UNCLEAN, `calibration_eligible` false, not calibration-grade) and the paired differences and the calibration estimate in it become the reported row-pair result. If it fails for any reason, preserve everything and report the failure; no further rerun under this preregistration.
