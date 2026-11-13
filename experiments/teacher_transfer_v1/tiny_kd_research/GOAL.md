# Goal

Research actionable tiny-student distillation and held-out quality decisions, Bead t-train.10.6.

## Topic checklist
- [x] primary API and source contracts — deep, not saturated (source/text vs logits and token support mapped; local serialization proof remains open)
- [x] implementation and data/layout constraints — deep, not saturated (fixed text SFT, no distributions attributable to current arms (historical top-k store unverified/rejected), recurrent SeqKD precedent, student tokenizer/rendering requirements; inspect primary code/settings further)
- [x] negative cases and domain limits — deep, not saturated (capacity gap, replay counterexamples, seed instability and contamination limitations; exact target-regime evidence absent)
- [x] integration decision and testable next experiment — deep, not saturated (preregistered proposal and local constraints; refine metrics/power and source audit)

## Stopping rule
Stop when: All topics deep then saturated: two consecutive substantive passes per topic add no evidence changing conclusions, plus final three distinct search rounds with at least five queries each find no new relevant candidate. Preserve queries, actual opens, normalized URL identities, failed opens separately and negative results. Complete only after integration evidence and M1/M2 are accurately recorded; spent quota/pass cap is Incomplete, never Done. Each pass advances real evidence and implementation constraints, not repeated source totals.
