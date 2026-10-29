# RDRAM boundary-state stability: three console boots (SCO-164 / SCO-80)

**PHYS diagnostic, UNCLEAN, no independent review.** Run by the Tensor64 Lead on 2026-10-29 09:34Z under the shared SC64 lock. No timing claim, no throughput claim, no register write by the probe (zero matrix cases, zero stores).

## What ran

- ROM `t64_rdram_state_stability-ed6767c6.z64`, SHA-256 `c1cc2d04f66bd958f5cd43812a4732b04703375fe06a1a21f5d20bb83846a01d`, source `ed6767c6`, built by Source Worker A (SCO-164 report; preregistration `2026-10-29_rdram_state_stability_preregistration_sco164_v1.md`).
- Three separate upload-and-reboot acquisitions through `scripts/run_rdram_probe_physical.py` (guard passed with origin reachable through the host `gh` credential; no offline override). Each boot: 64 ordered snapshots of the same 35 words over about 46,874,870 Count ticks.
- Private captures: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-state-stability-sco164-hostonly-v1/lead-runs/sco164-20261029T093402Z/` (`boot-01..03`, runner logs, `classification.json`, `lead_execution_receipt.json`).

| Boot | ROM readback SHA-256 | `usb_raw.bin` SHA-256 | Strict verifier | Teardown |
|---|---|---|---|---|
| 01 | `c1cc2d04…01d` (match) | `bdf6d985fea5438ecfcbd88b2c4b984401615a4f36d83712ced38f4c916c2d77` | passed | `park_upload`, parked on `019da4e5` |
| 02 | `c1cc2d04…01d` (match) | `b75978ed66e5e5f9f5970a84f85f0d1eb0b5e24651ebb0228db6d654e27ce32c` | passed | `park_upload`, parked on `019da4e5` |
| 03 | `c1cc2d04…01d` (match) | `7d0e73680457a00511c1228e4ac16518ace63d230c958e939ea4ed9829893647` | passed | `park_upload`, parked on `019da4e5` |

## Result

Of 1,120 observed bits (35 words x 32), **1,116 were sample-stable in all three boots and 4 were dynamic in all three boots** (preregistered rule: dynamic in at least 2 of 3). All four changed with no stores, so the earlier matrix stops were not caused by the matrix's own stores.

| Word (address) | Bit | Transitions per 64 snapshots (boot 1/2/3) |
|---|---|---|
| RDRAM chip 0 MODE (`0xA3F0000C`) | 6 | 10 / 8 / 8 |
| RDRAM chip 0 MODE (`0xA3F0000C`) | 14 | 10 / 8 / 8 |
| RDRAM chip 2 MODE (`0xA3F0080C`) | 6 | 14 / 16 / 14 |
| `0xA4700010` (labelled `ri_select` in the probe) | 16 | 17 / 16 / 18 |

## What the bits are (documentation, not measurement)

- **Chip MODE bits 6 and 14** (as read, byte-swapped) are the low two bits of the 6-bit current-control (CC) field: libdragon `boot/rdram.c` defines `CCVALUE(cc) = bit0<<30 | bit1<<22 | bit2<<14 | bit3<<31 | bit4<<23 | bit5<<15` on the native word, which become bits 6, 14, 22, 7, 15, 23 as read here. Decoding the two values seen on chip 0 (`0x064080c0`, `0x0640c080`) gives CC = 29 and 30, so the field moves between neighbouring values. This is consistent with the earlier register inventory (`2026-10-20_rdram_physical_answers_v1.md`: onboard CC 30, Pak CC 26) and with auto-current calibration. The measurement shows the movement; the identification as auto-current calibration is the documented reading, not something this run isolates.
- **`0xA4700010` bit 16** is **RI_REFRESH, the refresh-bank bit** (r64emu `src/ri.rs`: `[16] refresh bank`; RI_REFRESH sits at offset 0x10). This run did not isolate the bank-toggle mechanism.
- **Label defect in the probe and verifier.** The probe reads the right addresses but names them one register off from `0xA470000C` onward: the word labelled `ri_current_load` (`0xA470000C`) is RI_SELECT (reads `0x14`), `ri_select` (`0xA4700010`) is RI_REFRESH, `ri_refresh` (`0xA4700014`) is RI_LATENCY, and `ri_latency` (`0xA4700018`) is the RI error register (sticky `0x7`). RI_CURRENT_LOAD at `0xA4700008` is write-only and not read. The labels are wrong; the addresses and the comparison are not.
- Expansion Pak chips (ids 4 and 6) were stable in all three boots here, although the two earlier matrix stops flagged them. So Pak MODE movement appears only in some boots or under some conditions; this run neither explains nor excludes it.

## Decision (Lead)

The preregistration requires exact-bit documentation before any mask. The sources above name the exact bits (CC field layout, RI_REFRESH bit 16). Next step, as a host-only task: amend the matrix ROM's state compare to **ignore the CC field bits of every chip's MODE register and RI_REFRESH bit 16 only**, while still logging the raw words and counting masked-bit transitions, so any change in a timing field (DELAY, RAS_INTERVAL, MIN_INTERVAL, RI fields other than bit 16) still stops the run. Correct the three RI labels. Then re-run the 1,089-case matrix once and explain any new stop before retrying.

## What this does not show

The cause of the CC movement, whether the Pak chips toggle under other conditions, that the matrix is now stable, any memory timing, speed or fit claim, or anything about model quality.
