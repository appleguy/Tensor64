# Chip-2 RAS combo confirmation specification v1

**Status:** preregistered HOST specification; UNCLEAN. No build from this
specification has run when it was written.

## Question and one-setting change

Does the accepted onboard frontier, all four RAS fields at `1/1/1/1`, still
pass a full integrity and timing sweep on this console, with code and stack on
chip 0 and the Expansion Pak installed?

- Boot RAS fields (precharge/sense/implicit restore/explicit restore):
  `1/7/10/4` (`0x040a1c10`).
- Candidate: `1/1/1/1` (`0x10101010`), written once through selector 2.
- Selectors 0, 4 and 6 are readback controls. Selector 0 stays the recovery
  island. The Pak keeps its boot timing.
- The write is one short candidate exposure. No dwell, no second candidate, no
  known-bad tuple and no Pak setting is replayed.

## Measurements

1. Boot readback of all four selectors, then a 128 KiB four-chip pattern fill
   and check.
2. One seven-window stock timing panel on chip 2.
3. Candidate write, four-selector readback, a second 128 KiB four-chip pattern
   fill and check at candidate timing, then one seven-window candidate panel.
4. Restore `1/7/10/4` and read back all four selectors. A third 128 KiB
   four-chip fill and check and a third seven-window panel at restored boot
   timing give the drift control.
5. Final four-selector readback, island canaries before and after the write.

The timing panel is the ladder's fixed six metrics (row hit, row miss,
sequential cache fill, PI 64 KiB, SP 64 KiB, concurrent PI+SP) with seven raw
Count windows each. Medians are compared between `boot`, `candidate` and
`restored`; the clock is the nominal 46.875 MHz Count and is uncalibrated.

## Preregistered expected outcome

The historical chip-2 result (2026-10-21) passed at `1/1/1/1` with unchanged
latency. This run expects: four-selector boot readback `1/7/10/4`, candidate
readback `1/7/10/4` on selectors 0/4/6 and `1/1/1/1` on selector 2, zero
pattern mismatches in every stage, and a restore to `1/7/10/4` on all four
selectors. A resolved timing change is a median outside the matched stock
panel spread; the 2026-10-29 frontier run found none.

## Stop rules

1. Stop before the write on a wrong boot readback, a failed island canary, a
   failed chip-0 address preflight, or a failed PI reference.
2. Stop after the single exposure on any pattern mismatch, canary loss, PI/SP
   error, timeout, malformed or missing record.
3. Restore on every failure path. A failed restore or a missing four-selector
   readback ends the arm. No automatic retry or crash-loop replay.
4. Any non-`1/7/10/4` final readback on selectors 0/4/6, or any selector 2
   readback other than `1/7/10/4`, fails the arm.

## Evidence and limits

- **HOST:** source, receipt, ROM identity and linked island symbols can be
  checked before a console run; they cannot show that the setting passes.
- **PHYS:** the capture, readbacks and timing windows are the physical result.
- **Limits:** one console, one Pak, one cartridge, one cold boot, one nominal
  Count clock, no voltage or temperature control, no independent reviewer.
