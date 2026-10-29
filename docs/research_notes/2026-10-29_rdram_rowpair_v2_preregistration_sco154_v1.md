# RDRAM row-pair kernel v2: calibration fix and replication (SCO-154 / SCO-80)

**Status: frozen before the v2 capture. Evidence class HOST-BUILD plus ANALYTIC predictions; no independent review.** Written and committed by the Tensor64 Lead on 2026-10-29 before the v2 console run.

## What changed from v1

One token in `benchmarks/n64/rdram_rowpair_probe/main.c`, line 400: the Count-versus-VI calibration display mode now uses `FILTERS_RESAMPLE` instead of `FILTERS_DISABLED` (libdragon asserts the latter is unsupported at widths of 320 or less; v1 crashed there after all 168 samples, see `2026-10-29_rdram_rowpair_partial_result_sco154_v1.md`). Source commit `8c249fbbec43de42b437ef109678bd5bdb0aec04`; ROM SHA-256 `4c2d606da2d1bd46e0e88bb5433833dbd1b466fa82e4431cb9bbf543751c50ee` (196,608 bytes); the case list is unchanged (SHA-256 `bc743c7b425e0c44f6f23555d9f098e8208e06114bcea8b112c5ea1da7829bbc`). Receipt: `/Volumes/NVM/Tensor64-Private/working/rdram_rowpair_probe/build_v2/build_receipt.json`. Host tests: 10 verifier tests and 6 runner tests pass.

## Emulator gate: not informative for this ROM

The ROM logs only through the SC64 USB debug channel, so Ares (headless, 150 s) produced an empty log and a blank SRAM image: neither a pass nor a crash can be read from it. The Lead proceeds without an emulator completion, accepting that a failure is safe (the guest crash handler requests a reboot and the session parks the console) and costs about ten seconds of console time. This is a documented deviation from the build-then-emulate gate, not an emulator result.

## Predictions and what the run means

- Predictions 1 to 4 of `2026-10-29_rdram_rowpair_preregistration_v1.md` were frozen before the v1 capture and were already tested there (load conflict excess 3.81 to 3.83 ticks/access, same-row and crossing costs equal within 0.1%, stores conflict +83%). The v2 samples are a **replication, not a blind test**: the v1 numbers are known.
- Prediction 5 (Count estimate within 1% of 46.875 MHz from 120 VI rollovers at the nominal field rate) is **untested so far and is the purpose of v2**. If the estimate lies outside 1%, the nominal Count-to-seconds conversion is inaccurate for this console and run, and the preregistration's rules for reading the 3.77-tick and 80.6-ns figures apply.
- Exactly one v2 capture; no rerun after seeing the numbers except for a documented infrastructure failure that produces no samples.

## Stop and labelling rules

As in v1: stop on a digest or status failure, Count timeout, missing VI edge, failed calibration, changed static RI or PI readback, or an incomplete capture; preserve every artifact. The result is a PHYS diagnostic labelled UNCLEAN with no independent review, and the strict verifier result decides whether it counts as an accepted capture.
