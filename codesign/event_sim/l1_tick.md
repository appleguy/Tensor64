# L1 Tick · PI performance contract

**Use PI Domain 1 LAT/PWD/PGS/RLS = 5/3/15/0 on the adopted E3fix cartridge (JED prefix ceea59df).** Use 5/4/15/0 on stock gateware. Identify the hardware independently. Never infer it from successful register writes. Unknown gateware gets no fast-profile qualification. Preserve this setting in every performance ROM, including after SD/library calls. Intentional controls must have their own result label. RI/RDRAM timing is separate.

| Cart | Observed basis | Decision |
|---|---|---|
| E3fix | Adopted soak H, clean 22.86 decimal MB/s, repeated Pebble d3-sr runs | Default Tick profile `e3fix` |
| Stock | Clean 19.46 MB/s. E3fix's PWD3 corrupted 42,817 words in the stock comparison and failed Pebble initialization | Explicit `stock` |
| Stock 5/5/15/1 | ~14.82 MB/s | Explicit `control` only |
| PWD2 on E3fix | Corrupt payload at multiple transfer sizes | Excluded |

Physical evidence with ROM and capture locators in the [E3fix bisect and adoption record](../../docs/research_notes/2026-12-08_sc64_e3_boot_bisect_plan.md#4-receipts) (measurement table immediately before section 4), [stock sweep](../../docs/research_notes/2026-10-24_fast_pi_soak_v1.md) and [stock timing fit](../../docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md). E3fix sweep F uses 68,845,637 CPU Count ticks per 32 MiB at **46.875 MHz**, 22.846 MB/s. 62.5 MHz would falsely suggest 30.5 MB/s. Workspace source `research/pebble-spec-k2-20261209/roofline-v2-and-clock-correction-20261209.md` also records a different Pebble replay at roughly 22 MB/s. These measurements do not certify an L1 ROM, other cartridges or other gateware.

For future hardware captures record ROM, cart and gateware hashes. Drain both IO_BUSY and DMA_BUSY before setting fields, guard against interrupts that start PI, and verify masked fields. Retain failures, raw timings and exact data checks. Pass an independently collected record to `codesign.event_sim.l1_pi.check_readbacks(record, profile)`. It requires gateware identity, decoded entry, after_sd, timed_start and timed_end arrays, exact_compare, pi_error and median_ticks_64k_idle. The ±8% isolated-transfer sanity check is a proposed regression alarm. It is not a confidence interval or a substitute for comparing the payload. This host function does not touch ROM or enforce a hardware build gate.
