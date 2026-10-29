# RDRAM row-hit versus row-conflict kernel: one console boot, partial capture (SCO-154 / SCO-80)

**PHYS diagnostic, partial capture, UNCLEAN, no independent review.** Run by the Tensor64 Lead on 2026-10-29 at 15:10:24Z under the shared SC64 lock (locked session 9.4 s). The ROM was never run in an emulator before this (host build only); it crashed in its last stage, the Count-versus-VI clock calibration. All 168 timing samples were captured before the crash. The strict verifier could not pass (no DONE record, no calibration, no end readback), so this is a diagnostic, not an accepted measurement. No timing-register, firmware or power change.

## What ran

- ROM `t64_rdram_rowpair_probe.z64`, 196,608 bytes, SHA-256 `403e49b2ac6d8e226b2cc59cdb074f198e2a19e293327c5a784b31febc6c6dfa`, build `666a0827` (SCO-154; preregistration frozen before the capture: `2026-10-29_rdram_rowpair_preregistration_v1.md`).
- One acquisition through `scripts/run_rdram_probe_physical.py` (receipt dispatch from SCO-189), repository commit `2ab63b0d`, runner SHA-256 `b616c7f4c884834620957592c9dd1266920ff531b4022215314daa44d55600de`. ROM readback (196,608 bytes) equals the uploaded ROM. Teardown: `[sc64_session] Teardown: parked console on 019da4e5` (park upload).
- Private capture: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-rowpair/20261029T151022Z/` (raw `usb_raw.bin` SHA-256 `184f826a977eb24f033180785a258361c0d559da7275d8350f6348df060563bb`; guest payload SHA-256 `54aef30ebb5aee61949f8037fc0978829d7707531688c30b0cf021242da527de`; session log beside the directory).

## What failed

After the seventh repetition the guest called `display_init(RESOLUTION_320x240, ..., FILTERS_DISABLED)` for the VI calibration (`main.c` line 400). libdragon asserts that `FILTERS_DISABLED` is unsupported at widths of 320 or less: `T64BENCH,CRASH,kind=assertf,file=src/display.c,line=155,func=display_init,expr=res.width > 320`. The crash handler requested an automatic reboot; the runner then closed the capture, read back the ROM and parked the console. Calibration (prediction 5), the end readback and the DONE record are missing; `strict.json` records a verifier exception on the incomplete capture.

## Result (descriptive; 168 of 168 sample rows present, every row `status=1`, digests constant within each case)

Median over seven repetitions of paired (case minus cached-null) Count ticks, per one 32-bit uncached access (2,048 accesses per sample, nominal Count 46.875 MHz, unverified):

| Case (address A, partner B) | Load ticks/access | Store ticks/access |
|---|---:|---:|
| stock same row, +64 | 15.955 | 6.367 |
| geometry same row, XOR 8 | 15.954 | 6.363 |
| row conflict, +2 KiB (stock pair) | 19.769 | 11.675 |
| row conflict, +2 KiB (geometry pair) | 19.785 | 11.675 |
| bank crossing, 1 MiB | 15.954 | 6.366 |
| selector crossing, 2 MiB | 15.951 | 6.364 |

Row-conflict excess over same row: loads +3.81 and +3.83 ticks/access (+24%), stores +5.31 ticks/access (+83%). Per-case paired differences ranged within 0.4% of their medians across the seven repetitions.

## Preregistered predictions (frozen before this capture)

1. Load row-conflict excess 3.5 to 4.0 ticks/access: **observed 3.81 to 3.83, inside the range**, and close to the earlier 3.77 and 3.78.
2. Stock `+64` and geometry `XOR 8` same-row costs within 5%: **observed 15.955 versus 15.954**.
3. Bank and selector crossings within 5% of same row (loads): **observed 15.954 and 15.951 versus 15.954**.
4. Stores: conflict slower than same row (directional; exploratory range 5 to 25%), crossings within 5%: **observed conflict +83% (above the exploratory range), crossings within 0.1%**.
5. Count/VI calibration within 1% of 46.875 MHz: **not tested** (crash).

## What this does not show

Any absolute time (the Count-to-seconds conversion remains the nominal, unverified one, so the 80.6 ns comparison in the preregistration is open), that the penalty is a DRAM row-buffer effect rather than another address-dependent effect, anything at other timing settings, repeatability across boots, or anything about the model. Predictions 1 to 4 were frozen before the capture; any rerun after seeing these numbers is a replication, not a blind test.

## Next

Fix the calibration crash (use `FILTERS_RESAMPLE` or a wider mode), rebuild with a new receipt, pass an emulator smoke, preregister the rerun as calibration plus replication, and run it once.
