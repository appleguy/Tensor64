Incomplete: two consecutive search turns with no new relevant source are still required; Pass 51 found S280–S281.
Pass 43: two consecutive no-new-source search turns now hold, but this alone does not satisfy broad topic coverage or final research gates.
Local data evidence: builder exposes optional DROP_TSV and removed-document counters; live directory lacks its receipt/drop list and retained unique-byte/duplicate profile; no large bins scanned.
Recommendation: retain current mix/exposure pending provenance plus offline document/byte audit and fixed-heldout BPB/domain evaluation.
Next: continue uncovered topics and final search rounds; sibling results, Web rounds and integration remain open.
Pass 44: new close-batch optimizer benchmark + official delayed-QAT guidance; source streak reset. Keep AdamW/step-zero QAT baselines; compare AdEMAMix/D-Muon and 50%-horizon QAT only in exact-shape probes.
Pass 45: new batch-scaling evidence ties optimal/critical batch mainly to data horizon, not parameter count; small-batch beta2 should preserve token half-life, but tiny batches may reduce MFU. Keep 131K baseline; only test throughput-saturating adjacent batches with fixed-token comparisons.
Pass 46: current architecture supports 512 tokens, but launcher and live process train seq256 at 131K tokens/update; 125M fixed-compute evidence says optimal length is task-dependent. Preserve 256 baseline; compare 256/512 only with matched tokens and task-specific eval.

Pass 47: S264-S266 add LM-head rank/saturation evidence; retain rank-128 until exact D640 BPB/price evidence, and log head spectrum/isotropy. New sources reset saturation; M1/M2 and sibling Done sections remain open.

Pass 48: RLT/FLT and topology-agreement evidence favors preserving D640 recurrence while checking train/eval/generation parity, per-loop state/output and heldout quality. New sources reset saturation; siblings and M1/M2 remain pending.
Pass 49: S273-S278 add independent-WD/μP and Complete(d)P evidence. Keep current D640 LR/init baseline; only test mapped per-module multipliers and WD/warmup jointly in matched, D640-shaped probes; no direct transfer to tied recurrence/MoE/QAT.
Keep the coherent D640 topology/settings; switch to seq512 with VRAM-safe tokens/update and repair diagnostics first.
Ranked probes: fixed-heldout telemetry/parity; mapped LR-init-WD transfer only in exact-shape proxy; 15% vs 33% WSD and data-exposure audit.
Reject direct μP multipliers, untrained same-token route replacement, and full-KV swap; evidence and local checks are in RECIPE.md.
Integration: tensor64-lead, Beads b-913l.9; sibling recipe sections were present and retained.
Pass 50: repeated-token scaling S279 refines data-exposure audit; retain mix pending unique-token and repeat-distribution profile. No-new-source streak resets to 0.
Pass 51: looped variable-depth and single-pass fallback studies are adjacent but do not transfer to D640 fixed two-loop scratch training.
Pass 52: official proceedings record duplicated S146; no new relevant conclusion. First no-new-source turn after Pass 51 (streak 1/2); continue one fresh search turn and audit remaining topics.
Pass 53: S283 adds adjacent CED/terminal-KV evidence; no direct D640 change, retain cache-path parity probe. Source streak reset to 0.
Pass 54: S284-S285 add adjacent fixed-point/terminal-KV evidence; maintain fixed-loop D640 settings and cache parity gate; source streak reset to 0.
Pass 55: S286-S287 add adjacent curriculum/low-data recurrence findings; S288 is a duplicate CBS record. Consider fixed-sample ordering only after data and stability audit. Source streak remains 0.
M1 draft queued as t64/67-t64-train-recipe-draft.md; Beads b-913l.9 commented and M1 summary sent to tensor64-lead; awaiting authoritative Web review before M2.
