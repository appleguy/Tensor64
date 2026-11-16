Incomplete: topic coverage, third no-new-source search round, M1 review/M2, exact corpus dedup/quality audit, complete sibling Done sections, and integration remain.
Pass 43: two consecutive no-new-source search turns now hold, but this alone does not satisfy broad topic coverage or final research gates.
Local data evidence: builder exposes optional DROP_TSV and removed-document counters; live directory lacks its receipt/drop list and retained unique-byte/duplicate profile; no large bins scanned.
Recommendation: retain current mix/exposure pending provenance plus offline document/byte audit and fixed-heldout BPB/domain evaluation.
Next: continue uncovered topics and final search rounds; sibling results, Web rounds and integration remain open.
Pass 44: new close-batch optimizer benchmark + official delayed-QAT guidance; source streak reset. Keep AdamW/step-zero QAT baselines; compare AdEMAMix/D-Muon and 50%-horizon QAT only in exact-shape probes.
Pass 45: new batch-scaling evidence ties optimal/critical batch mainly to data horizon, not parameter count; small-batch beta2 should preserve token half-life, but tiny batches may reduce MFU. Keep 131K baseline; only test throughput-saturating adjacent batches with fixed-token comparisons.
Pass 46: current architecture supports 512 tokens, but launcher and live process train seq256 at 131K tokens/update; 125M fixed-compute evidence says optimal length is task-dependent. Preserve 256 baseline; compare 256/512 only with matched tokens and task-specific eval.

Pass 47: S264-S266 add LM-head rank/saturation evidence; retain rank-128 until exact D640 BPB/price evidence, and log head spectrum/isotropy. New sources reset saturation; M1/M2 and sibling Done sections remain open.

Pass 48: RLT/FLT and topology-agreement evidence favors preserving D640 recurrence while checking train/eval/generation parity, per-loop state/output and heldout quality. New sources reset saturation; siblings and M1/M2 remain pending.
