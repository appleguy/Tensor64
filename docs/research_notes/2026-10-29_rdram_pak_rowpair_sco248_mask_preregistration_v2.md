# SCO-225 v2: preregistered RDRAM state-mask clarification

**Frozen before any new physical run. Evidence label: HOST / UNCLEAN.** This addendum covers only the Pak row-pair read-only comparison and its host verifier. The worker did not access the console, SummerCart64, shared lock, or upload path. There is no independent reviewer and no speed or quality claim.

## Why the first ROM stopped

The one-boot Nintendo 64 read-only memory (RDRAM) row-pair ROM stopped at the first stock-phase boundary with `stock_phase_start_state_mismatch`; it completed zero phases and zero samples. The raw boot and stock-start records show two moving fields: the refresh-row cursor (`REF_ROW`) changed on chips 0, 2, 4, and 6; the MODE current-control field changed on chips 0 and 2. The other recorded RDRAM fields, RDRAM Interface (RI) and Peripheral Interface (PI) readbacks, and canaries remained stable. The ROM had not written an RDRAM register. This is a comparator-policy mismatch, not evidence of a hardware fault or a store effect.

The previous verifier applied the mask directly to the logged MODE word. The guest logs a byte-swapped word, so the comparator must first convert that value back to register/as-read bit order. This changes only how equality is checked; raw MODE and REF_ROW words stay unchanged in the capture.

## Frozen comparison and visible counters

- Ignore the entire `REF_ROW` register (RDRAM register 5) in equality comparisons. For each chip, count each emitted non-boot snapshot whose raw REF_ROW differs from its boot value.
- For chips 0, 2, 4, and 6 only, byte-swap the logged MODE word for comparison, then ignore only mask `0x00C0C0C0` (bits 6, 7, 14, 15, 22, and 23) in that register/as-read order. Count each emitted non-boot snapshot where any of those bits differs from its boot value. Keep the raw MODE word in the capture.
- Compare every other bit and field exactly. `RAS_INTERVAL` remains exact at every boundary: selectors 4 and 6 must read back candidate tuple `1/2/2/2` in the candidate phase and the boot tuple `1/7/10/4` after restoration; selectors 0 and 2 remain at the boot tuple.
- Emit cumulative per-chip REF_ROW and MODE-current-control counters in every `STATE` record and final totals in `DONE`. The offline verifier independently recomputes and checks these counters against the raw records.

## Planned comparison and prediction

Compare the boot tuple `1/7/10/4` with the candidate tuple `1/2/2/2` on one Expansion Pak. The existing ROM uses 12 cases and 7 repetitions per phase, with the same deterministic case order and target/null control order replayed across phases. Its actual phase sequence is stock (A), candidate (B), restored stock (A); the task description calls this ABBA-style, but the executable ROM contains this three-phase A/B/A return-to-baseline sequence, which this change leaves intact.

**Preregistered hypothesis:** the candidate tuple reduces the same-bank, different-row penalty by at least 1.00 processor Count tick per uncached load (`H-effect`), and the restored phase returns within 0.50 tick of stock. This is a hypothesis for this kernel and one Pak, informed by the prior stock row-pair observation; it is not a performance claim. The existing preregistration retains the intermediate and no-detectable-change bands and their precedence.

A strict pass means all 504 samples complete, all existing integrity checks pass, all unmasked readable state stays at its expected value, the exact RAS restore is proven, and the verifier's raw words and tripwire counts agree. It would show only this run's protocol and state checks passed. It would not show that the ignored fields are harmless, generalize to another console or Pak, establish long-term stability, or demonstrate model speed or quality.

## Stop rule

Stop on any unmasked state difference, wrong `RAS_INTERVAL`, data or guard/canary mismatch, RI/PI readback failure, timeout, incomplete or ambiguous capture, candidate readback failure, or restore failure. Preserve the failed capture. Keep the existing bounded restore/readback behavior, then stop and let the Lead classify the result. Do not retry automatically, widen a mask, or reuse this pass criterion for a new unexplained difference. Any further comparison-policy change requires another preregistration decision.
