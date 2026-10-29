# Pak RAS sense slow-control specification v1

**Status:** preregistered HOST specification; UNCLEAN. No candidate build has been run from this specification and no new PHYS result exists. Expected outcomes below are predictions for the Lead's later, separately authorized console run.

## Question and one-field change

Does a one-step slower RAS sense value on the Expansion Pak reproduce the known positive-control corruption while leaving the chip-0 recovery island intact?

- Boot RAS fields: precharge/sense/implicit restore/explicit restore = `1/7/10/4` (`0x040a1c10`).
- Candidate: `1/8/10/4`, changing only sense `7 → 8` through selector 4. Selectors 4 and 6 are the coupled Pak domain; selector 6 is readback only.
- Selector 0 is the recovery island. The linked-symbol isolation manifest and the v6 runtime address preflight must pass before the timing write. Any live code, stack, heap, global, buffer, descriptor or recovery address outside chip 0 aborts before the write.
- There is one bounded, short row-miss check window over 131,072 words in the Pak region. There is no 60-second dwell and no repeated candidate exposure. The ROM restores boot RAS immediately after the check window, then reads back selectors 0, 2, 4 and 6.

## Preregistered expected outcome

**PHYS prediction, not an observation:** Pak-region row-miss errors are expected. The 2026-10-21 chip-2 physical positive control reported 131,070 of 131,072 row-miss words wrong after sense `7 → 8`; this Pak run is expected to produce a similarly large error count, predicted as 131,070/131,072. The Pak count is unknown until a physical run. Any observed data errors must be within the Pak check window. The chip-0 canary and island must remain unchanged. Restoration must return all four selector readbacks to `1/7/10/4`.

The strict verifier treats a nonzero Pak-window mismatch count as the expected positive-control result. It fails if the error count is zero (the control did not reproduce), if an error is reported outside the Pak window, or if any integrity, restoration, readback, framing or record requirement below fails.

## Stop and failure rules

1. Do not write if the runtime address preflight, linked-symbol isolation, chip-0 canary initialization, or initial four-selector boot readback fails.
2. Change only sense through selector 4. If selector 4/6 do not both read back the encoded `1/8/10/4`, restore before reporting failure.
3. Stop after the single short check window. Do not dwell for 60 seconds or retry.
4. Restore `1/7/10/4` immediately after the check window. The exception/recovery callback and every software failure path write the boot value before emitting an error or terminal record.
5. Fail on a chip-0 canary/island change, any mismatch outside the Pak range, a missing or wrong restore, or failure to read back all selectors 0/2/4/6 at boot values.
6. Fail closed on timeout, exception, missing strict record, malformed or fused record, incorrect newline framing, record-count mismatch, or CRC mismatch. A failure path attempts restoration before it reports.

## Evidence and limits

- **HOST:** a build and offline preflight can show that the source, receipt, ROM identity, linker symbols and recorded configuration are internally consistent. It cannot show that the ROM executes on a console or that errors occur.
- **PHYS prediction:** the error count and confinement are predictions based on the chip-2 run, not a claim about Pak behavior.
- **UNCLEAN residuals:** one console and one Pak; no new physical run; the predicted Pak error count may differ; no independent reviewer; no population-wide safety claim.

## Source anchors

- Tensor64 prior physical result: `docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md`, chip-2 slow sense result and v1 capture; the Pak slow phase was not run.
- RAS field encoding and v6 recovery/isolation implementation: `benchmarks/n64/rdram_ras_probe/main.c` (`ras_make`, `ras_restore_duts_raw`, `confine_runtime_to_island`) and `scripts/build_rdram_ras_timing_write.go` (`verifyIsolation`).
- Sprint gate and one-field ladder: `docs/research_notes/2026-10-25_rdram_timing_sprint_plan_v1.md`.
