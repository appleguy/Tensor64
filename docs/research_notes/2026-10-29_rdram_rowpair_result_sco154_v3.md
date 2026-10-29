# RDRAM row-hit versus row-conflict kernel: accepted diagnostic capture (SCO-154 / SCO-80)

**PHYS diagnostic, strict verifier passed, UNCLEAN, no independent review, not calibration-grade.** Run by the Tensor64 Lead on 2026-10-29. Three console boots in sequence, each a separate upload-and-reboot under the shared SC64 lock with ROM readback and park-ROM teardown: v1 (partial, calibration stage crashed), v2 (all samples and calibration, guest flagged a moving MODE bit) and v3 (strict pass). Earlier notes: `2026-10-29_rdram_rowpair_partial_result_sco154_v1.md`, preregistrations `..._rowpair_preregistration_v1.md`, `..._v2_preregistration_...`, `..._v3_preregistration_...`.

## The accepted run (v3)

- ROM `t64_rdram_rowpair_probe.z64` SHA-256 `7406a1b109be3713e2c62b25cd4b531bef2cbe44ba4622180332e0202200c527` (196,608 bytes, source `163a06cf`); readback equals the upload; runner commit `e09438e2`; locked session 3.5 s (15:19:04Z to 15:19:08Z).
- Guest: `DONE,status=passed,cases=12,reps=7,crc32=c8458bd4,readbacks_same=1,rdram_same=1,vi_off=1`. Strict verifier: passed, 168 sample rows, capture CRC matches, UUID marker matches. Teardown: `[sc64_session] Teardown: parked console on 019da4e5`.
- Private capture: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-rowpair/20261029T151903Z-v3/` (raw `usb_raw.bin` SHA-256 `1ea1bdd7f111bb80e673fe53645a9045e7054bed91358ca51d81864eee6fbf38`).

## Result

Median over seven repetitions of paired (case minus cached-null) Count ticks per one uncached 32-bit access (2,048 accesses per sample). Repetition spread of each paired difference is 0.04% to 0.37%. The other two boots agree with these within 0.15%.

| Pair (A, partner B) | Load ticks/access | Store ticks/access |
|---|---:|---:|
| same row, stock pair (+64 B) | 15.954 | 6.367 |
| same row, geometry pair (XOR 8) | 15.951 | 6.363 |
| row conflict, +2 KiB (stock) | 19.783 | 11.660 |
| row conflict, +2 KiB (geometry) | 19.783 | 11.659 |
| bank crossing, 1 MiB | 15.954 | 6.365 |
| selector crossing, 2 MiB | 15.952 | 6.363 |

- **Row conflict costs +3.83 ticks per load (+24.0%) and +5.30 ticks per store (+83%)** over the same-row cost. Crossing a 1 MiB bank boundary or a 2 MiB selector boundary costs nothing measurable (within 0.04%); neither does spacing 8 B versus 64 B inside a row.
- **Count calibration:** 94,023,328 Count ticks over 120 VI field rollovers at the nominal 59.94 Hz field rate gives 46,964,652 Hz, 0.19% above the nominal 46.875 MHz (v2: 46,964,655 Hz). That is inside the preregistered 1% band. It compares the Count clock with the VI clock on this console; it is not an SI-traceable frequency standard.
- With that estimate the row-conflict excess is about 81.5 ns per load, 1.1% above the historical 80.6 ns/access; an uncached same-row load is about 339.7 ns and a store about 135.5 ns. So the earlier "3.77 ticks versus 80.6 ns" difference is a window/kernel offset, not a different row penalty, as the preregistration suspected; the nominal Count conversion is good to about 0.2% on this unit.

## Preregistered predictions (v1 file, frozen before any capture)

1 load conflict excess 3.5 to 4.0 ticks: **3.83, inside**. 2 stock and geometry same-row within 5%: **equal to within 0.07%**. 3 bank and selector crossings within 5% of same row: **within 0.04%**. 4 stores: conflict slower (**+83%**, above the exploratory 5 to 25% range), crossings within 5% (**within 0.04%**). 5 Count within 1% of nominal: **+0.19%**. Predictions 1 to 4 were tested blind by v1; v2 and v3 are replications.

## What this does not show

That the penalty is a DRAM row-buffer effect (it is a same-bank, different-row, 2 KiB-apart penalty for uncached CPU accesses; the mechanism is not isolated), the penalty at other row distances, with cached or DMA traffic, at other PI settings or on another console, any SI-traceable time, or anything about model speed. Row placement matters for CPU-driven uncached access here; whether it matters for the bus-DMA and vector-unit streams the model actually uses is not tested by this kernel. One console, one session.
