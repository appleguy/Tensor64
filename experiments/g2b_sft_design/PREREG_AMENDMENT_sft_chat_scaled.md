# Active amendment: supply-scaled all-chat SFT

The owner chose option A (Beads `t-train`, `platform-lead-outside` comment 2026-11-08 08:05 UTC): all-chat SFT sized to approved supply, up to four cumulative uses per approved answer, with chat reserved for SFT before decay. This amendment is active; it does not activate the conditional general-only stable fallback, authorize a run, or decide the seed count.

At the stable hold, bind admitted SFT records, source/rights/leakage receipts, and actual prior exposures. Reserve each eligible complete record's remaining uses up to four across all phases. Pack complete explicitly masked chat records into an epoch-ordered stream; keep paired neutral/Ultra answers adjacent where possible. With batch 32 and accumulation 16, SFT updates are `floor(eligible packed windows / 512)`. Drop the final partial update; if a pair is cut at that boundary, record the split pair and realized uses. Fewer than 16 updates skips SFT and records that outcome. No partial microbatches, general fill, or cap overruns in scaled SFT. Actual supervised valid targets depend on masks and are measured, not assumed from input slots.

SFT uses a fresh AdamW optimizer, Q15 QAT retained, LR 0.0001, warmup `min(128, ceil(0.10 × updates))`, WSD final 10% decaying to 0.1×, and existing other settings. Per-record uses, realized targets, skip status and checkpoint/resume state remain auditable. Decay may use only unreserved chat capacity. `fixed-1280` remains a comparison mode, not the owner-selected default.

For orientation only, the following **input-slot-equivalent** counts assume four uses and 131,072 valid assistant targets per update, which real chat masks do not guarantee. Actual record count and masks determine the run.

| Unique answer targets | Nominal full SFT updates | Approx. unallocated nominal targets |
|---:|---:|---:|
| 0.25M | 7 | 82,496 |
| 1M | 30 | 67,840 |
| 2M | 61 | 4,608 |
| 5M | 152 | 77,056 |
