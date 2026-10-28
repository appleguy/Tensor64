# RDRAM stock-timing probe: frozen prediction

Date: {{d}}. This prediction is frozen before any capture from the new ROM.

## Scope

Prepare one read-only stock-timing run on the identified 8 MiB N64 plus Expansion Pak setup. Blank VI before all timed cases. Do not write RI or RDRAM timing registers. Record raw CP0 Count start/end/delta, requested bytes, status, CRCs, and the address-to-selector map for slices 0, 2, 4, and 6. Use seven windows per case.

The standalone Tick event simulator is not a valid predictor for these microbenchmarks: it models a token program and does not expose CPU row-hit/miss, cache-fill, or standalone SP-DMA primitives at these case shapes. The numeric bounds below are frozen Count-tick forecasts anchored in the physical observations listed here; they are not SIM-TICK output. No physical run has occurred for this case set.

## Physical priors kept separate from new predictions

All priors are MEASURED-PHYS on console SC64A9NQ69 with 8 MiB RDRAM and the VI active except where marked VI-off. The source is `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` and the strict B-P2 v2 record. The old capture used a different ROM and is a prior, not evidence from this probe.

- Four 2 MiB slices map to selectors 0, 2, 4, and 6; decoded device IDs are 0, 2, 4, and 4. Each reports 2 banks, 512 rows, and 2 KiB pages.
- VI-off uncached sequential loads on slices 0 and 2 were 344.0 and 344.2 ns per access. A VI-off row-miss pair on slice 0 was 424.2 ns per access. The new forecast for slices 4 and 6 is extrapolated from the observed onboard/Pak similarity.
- VI-off 64 KiB cached fills were 413.5 ns per 16-byte line on slices 0 and 2. The all-slice equality statement in the old report is supporting prior evidence, not a same-profile four-slice replication.
- The prior uncached store cases on all slices were 111.5–123.3 ns per store; short store windows showed wider repeat variation than read cases.
- Prior 1 KiB SP-DMA read cases were 157.8–157.9 Count ticks on VI-off slices 0 and 2. VI-active 1 KiB cases across all slices were 158.1–172.6 ticks. Prior 4 KiB VI-active cases were 546.5–568.4 ticks.
- A 256 KiB PI-to-RDRAM case at PI timing 5/5/15/1 was 831,894–832,014 Count ticks. The new ROM leaves the captured PI boot tuple unchanged; score this PI prior only if the recorded tuple is 5/5/15/1.
- The project’s nominal Count conversion is 46,875,000 Hz. Store raw Count values as primary evidence; external time calibration is still required before treating converted seconds or MB/s as calibrated physical values.

## New prediction bands

These bands apply to the new ROM's exact fixed case shapes and VI-off state. Raw window totals remain the primary observation. Per-operation bands are for the seven-window median after the named loop-overhead subtraction, where that subtraction is available.

| Case family | Fixed work per window | Frozen median band | Evidence basis and limit |
| --- | --- | --- | --- |
| Row hit, uncached word | 2,048 loads within one 2 KiB row | 15.0–17.2 Count ticks/load after cached-hot loop control | VI-off load prior; new loop and all-slice mapping add uncertainty. |
| Row miss, uncached word | 2,048 alternating loads across adjacent rows in one bank | 18.0–21.5 Count ticks/load after cached-hot loop control | VI-off 424.2 ns prior; exact alternating sequence is new. |
| Cached line fill | 4,096 lines × 16 bytes | 18.0–21.0 Count ticks/line | VI-off 64 KiB prior on slices 0 and 2; Pak slices extrapolated. |
| Uncached sequential read | 16,384 words × 4 bytes | 15.0–18.0 Count ticks/word | Same-row and 2 KiB page priors; the 64 KiB walk is new. |
| Uncached sequential write | 16,384 words × 4 bytes | 4.8–7.5 Count ticks/store | Existing store prior widened for observed short-window variation and longer sequential writes. |
| PI-to-RDRAM | one 256 KiB transfer | 787,000–853,000 Count ticks, conditional on boot PI tuple 5/5/15/1 | Reuses prior prediction P16a; slice 0 is unmeasured and extrapolated. A tuple mismatch is out of domain, not a miss. |
| SP DMA RDRAM-to-DMEM | 256 × 1 KiB transfers | 125–215 Count ticks/transfer | Reuses prior prediction P13a; new aggregate window and per-slice checks. |
| SP DMA DMEM-to-RDRAM | 256 × 1 KiB transfers | 125–250 Count ticks/transfer | New directional-symmetry hypothesis; no physical write-direction prior. |

For row hit, cache fill, sequential read/write, PI, and SP read, the predicted maximum/minimum slice median ratio is 1.05. This is a broad falsifiable bound, not a population claim. The PI ratio bound is conditional on the matching PI tuple. No ratio is preregistered for SP write because direction symmetry has not been measured.

## Case and safety contract

- Four slices, each exactly 2 MiB, selectors 0/2/4/6, decoded IDs 0/2/4/4.
- Seven timed windows per case; fixed deterministic word pattern and PI payload; shuffled case order from a recorded seed.
- VI is disabled and read back as zero before any timed case.
- CPU cases use a 64 KiB region at slice base + 0x80000; SP cases use a separate 256 KiB region at slice base + 0xA0000; PI cases use a separate 256 KiB region at slice base + 0x100000. The startup inventory checks heap below 0x80000 and stack in the top 128 KiB of the 8 MiB image before those ranges are used.
- Capture RI and per-selector RDRAM timing registers before and after. Require identical timing-register values. Capture PI DOM1 values before and after and require them unchanged. Do not write timing registers.
- Stop and mark the run failed on a missing slice, unexpected map, timeout, DMA status error, data mismatch, changed timing register, VI readback mismatch, incomplete case set, or strict-verifier failure.
- Verification reports raw Count and bytes first. Decimal MB/s based on nominal Count Hz is explicitly labeled nominal and uncalibrated until the physical run receipt includes an external Count-time calibration.

The prediction remains frozen after build; any correction must be a new revision and cannot score the same run as a holdout.
