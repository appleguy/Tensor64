Done: experiments/g2b_sft_design/retro_run/d640/RECIPE_MOE.md 7a637f73

## Top five recommendations
1. Keep the current 10-expert top-1 + shared-FFN baseline and aux_coef=.01 / capacity factor 2.0; add per-expert/per-loop counts before changing balance settings. Sources: S001–S005, S059–S062, S219–S220.
2. Keep detached previous-token execution routing and current per-layer router sharing until matched, trained route alternatives demonstrate quality and bytes gains. The checkpoint's same-token swap is an untrained +0.547±0.009 CE intervention. Sources: S006–S010, S031–S035, S050–S057, S159–S163, S180; CHECKPOINT_EVALS.md §a.
3. Keep experts and shared FFN trainable; do not default to freezing, expert-specific LR, expert dropout, or separate specialist pretraining. Treat upcycling as a matched-token/compute canary. Sources: S011–S015, S043, S074–S076, S109–S112, S210–S215.
4. Keep QAT conditional on exact N64 packed-path support and paired deployment evaluation; float vs fake-QAT does not measure packed-INT4 benefit. Sources: S020, S044–S046, S096–S100, S168–S173, S296–S297; CHECKPOINT_EVALS.md §c.
5. Prioritize loop-indexed route/load telemetry, route-agreement and heldout-CE probes, and exact packed-path checks before proposing MoE architecture changes. Sources: S050–S057, S103–S107, S219–S220, S230, S289; local CHECKPOINT_EVALS.md.

## Scope and evidence
The source ledger contains 211 rows including duplicate opens. See SOURCES.tsv, source notes, CURSOR.md, RECIPE_MOE.md, and CHECKPOINT_EVALS.md. The lead's GOAL.md Finalize directive closed research and superseded the earlier saturation and Web-round requirements; this result does not claim independent search saturation, M1 review, or M2 completion. No GPU jobs were run.

Integration is recorded in CURSOR.md: Beads b-913l.9, t64-train-recipe handoff, Agent Mail 3909. The lead-integrated RECIPE.md already includes the MoE section. Remaining evidence gaps are per-expert/per-loop live telemetry, trained matched routing/loop-sharing canaries, and exact packed N64 quantized evaluation.

Next-difficulty: 1.0 — the sourced recipe is complete; remaining gaps require a separately scoped D640 experiment rather than further recipe editing.
