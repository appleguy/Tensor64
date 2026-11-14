Incomplete: pass 1, T1 ground truth and T2 low-scale precedent advanced, 3 opened sources, next T2 dose/saturation

Current best answer is provisional option A: use the owner-selected all-chat post-hoc SFT amendment (fresh AdamW, LR 1e-4, assistant-only masked targets, exact tokenizer-bound EOS, complete-record packing, four cumulative uses max, 10% WSD tail), first on paired seeds 1996/1997 if all admission and production gates clear. The shipped model's SFT stage was skipped due to empty supply; a 1.189567M-label store now exists but its receipt explicitly does not establish eligibility/rights or actual production targets. Don't add anti-loop terms absent a paired ordinary-SFT residual, and defer decay-mix and SeqKD pending stronger evidence.

Local deliverable: `experiments/g2b_sft_design/SFT_RECIPE_RESEARCH.md`. Opened sources: `SFT_RECIPE_SOURCES.tsv` (3). The SmolLM2 paper provides a near-scale precedent (135M) but does not give a small-model-specific SFT recipe in the paper section; the official repo points to the small config. This pass does not establish data-dose saturation, anti-loop effect, mixing advantage, teacher-response benefit or final recipe.

Integration target: t64-tok-sonnet, Beads b-913l.3. No integration comment or GPU run requested in this pass. Search saturation and the M1/M2 Web milestones remain open. Lane AO_PROMPT prohibits writes/commits outside the Tensor64 repository; lane-side LEDGER/RESULT/CURSOR and Web queue/handoff remain unsynchronized and must be handled only if authorized without violating that boundary.

Next-difficulty: 3.0 cross-source evidence needed across six topics; ensure local receipt/branch specifics and public low-scale studies change a concrete decision rather than merely increase source count.
