# RDRAM read-only state-stability preregistration (SCO-164)

**Evidence class:** HOST design and verifier rules, written before any new
state-stability capture. This plan authorizes no console, SC64, upload, reset,
or lock operation; the Tensor64 Lead owns any later physical run.

## Question and scope

Determine which of the same 35 words read by the RDRAM boundary probe vary in
repeated no-case snapshots, and whether that variation is repeatable within a
boot. This is a state-stability check, not a timing benchmark. The hypothesis
that the existing comparison whitelist includes a changing status bit remains
unproven.

The selectable mode takes 64 consecutive snapshots over a nominal 46,875,000
CP0 Count ticks, using the existing `boundary_state()` reader. It executes no
matrix cases, memory-test store kernels, PI DMA, or SP DMA; it does not write
the matrix scratch ranges. The existing register reader still sets and clears
MI upper mode around odd RDRAM register reads. Normal stack, summary-buffer,
and USB logging writes remain part of program operation and are not represented
as matrix stores. Preserve the raw USB log. The ROM records the nominal Count
rate but does not calibrate it or make a wall-clock timing claim.

Label build and parser outputs **HOST**. Only a later Lead-run capture may be
labeled **PHYS**, with the raw capture and apparatus/teardown receipt. No
**EMU**, **SIM**, or **ANALYTIC** result is implied by this plan.

## Capture design

For each of three separate boots, capture exactly 64 snapshots in sequence
`0..63`. Each record carries a raw 32-bit Count tick and all 35 words in the
fixed source order. Each capture also carries one summary per word with its
address, distinct values in first-seen order, the first-seen Count tick, and
sample count. The strict verifier checks the ROM build ID, source commit, 8 MiB
Expansion Pak, USB logging flag, snapshot count/order/ticks/word syntax, all 35
summary rows and their recomputed values, and the completion record.

Assign the three runs explicit distinct labels (`boot01`, `boot02`, `boot03`)
in their capture filenames and verifier arguments. Keep each unmodified raw
capture separately. Bind every capture to the ROM SHA-256 and build receipt;
the SHA-256 is external because embedding a ROM's own hash would be circular.
An incomplete or invalid boot contributes no samples to classification.

## Classification rules

Assess each of the 32 bits of each word separately, retaining the whole-word
distinct-value summary.

- **Dynamic in sampled no-store conditions:** at least one adjacent-snapshot
  transition for the bit occurs in at least two of the three valid boots.
  Record the exact word/address, bit index, before/after word values, both
  Count ticks, and the boot label. This establishes observed variation only.
- **Sample-stable:** the bit has the same value in all 64 samples in each of
  all three boots, and that value is the same across boots.
- **Unresolved:** every other result, including a transition in only one boot,
  a difference only between boots, a missing/invalid boot, or a mismatch
  between a summary and the raw snapshots. Do not force an unresolved result
  into either category.

Never pool samples across boots before checking within-boot transitions. The
threshold is two of three boots; one repeatable-looking event in one boot is
not enough to call a bit dynamic.

## Mask versus matrix-bisect decision

Propose a comparison mask only for the exact word and bit classified dynamic
by the three-boot rule **and** only after an authoritative primary source
explicitly documents that exact bit as live/status/volatile with a meaning
consistent with the observed transition. Preserve all raw words and ticks.
Do not mask an entire word, infer status semantics from a name, or mask an
undocumented change. If the required primary-source support is absent, keep
strict comparison and investigate the change.

If a word is sample-stable in all three read-only boots but changes after
matrix stores, treat that as an unresolved store-associated observation and
plan a selector/store-count bisect; the stability capture alone does not prove
the cause. Use one selector per trial in ascending original selector order.
For each selector start at one store, then test store counts `2, 4, 8, ...`
until the first failing count or the selector's declared maximum. Each trial
starts from a fresh, recorded boot/baseline and records pre-store and
post-store snapshots, selector, exact store count, and the first changed word
and bit. Once a passing/failing bracket is found, bisect it and recheck the
candidate boundary and its adjacent counts. If pass/fail is non-monotonic or
intermittent, abandon binary search and test counts in ascending order while
preserving each outcome. Stop each trial at its first mismatch. Never replay
Pak timings `1/1/1/1` or all-zero timings.

## Explicit non-conclusions

These captures do not prove why a word changes, whether a store caused a
change, whether an undocumented bit can safely be ignored, that any timing
configuration is safe, or that the 1,089-case matrix is correct. They provide
no throughput or calibrated elapsed-time result. HOST build/verifier output,
EMU behavior, simulated output, and PHYS console evidence remain separate.
