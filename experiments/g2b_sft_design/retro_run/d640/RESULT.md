Done: `experiments/g2b_sft_design/retro_run/d640/RECIPE_MOE.md` — committed as `970acda6` (`Finalize D640 MoE training recipe`).

## Final verdicts

The source-linked recipe is complete and reconciled with the committed local checkpoint evaluations and stage decision. The current D640 settings remain the baseline; literature alone does not justify changing live training. No numeric D640 quality gain is claimed. The local checkpoint checks do not contradict the recipe: the same-token route swap was not a separately trained router comparison, and fake-QAT versus float did not measure packed N64 INT4.

Top five recommendations (full ranked analysis, risks, expected effects, and cheapest checks are in `RECIPE_MOE.md`):

1. **Needs a run — loop routing:** keep the current routing baseline; instrument route turnover and compare a matched per-loop-router canary. Cross-scale looped-MoE evidence motivates the test but does not establish D640 benefit (`S050–S057, S106, S144–S146, S230, S298, S302–S306, S339–S347`).
2. **Keep — prediction-ahead routing:** retain `prev_token_early` as executed routing until a trained matched comparison; keep same-token route prediction limited to speculative prefetch absent route-agreement and paired-loss evidence (`S006–S010, S031–S035, S103–S105, S159–S163, S180`).
3. **Keep, instrument — balancing/capacity:** retain `aux_coef=0.01` and CF=2; aggregate aux near 1.01 is not per-expert health. Add per-layer/per-loop expert counts, drops, load scope, and heldout CE before tuning (`S001–S005, S059–S062, S114–S118, S219–S220`).
4. **Reject as default — freezing, per-expert LR, and expert dropout:** keep experts/shared FFN jointly trainable; consider dense upcycling only as a matched canary with exact conversion and token/compute checks (`S011–S015, S043, S074–S076, S109–S112, S210–S215, S237–S239, S314–S316, S325–S329`).
5. **Conditional — QAT/INT4:** only use fake-QAT if it matches the actual N64 packed expert path and improves paired deployment evaluation; compare route IDs/margins, per-expert output error, and heldout CE (`S020, S044–S046, S096–S100, S168–S173, S296–S297, S299–S300, S330–S334`).

## Research status and blocker

The archive contains 261 opened-source records (including repeat page accesses) and 58 logged search rounds. All six topics have sourced recommendations, but the research saturation rule is **not met**: recent rounds found relevant sources, the final three no-new-candidate rounds are absent, and no M1 response has been reviewed. Per the lead's latest Finalize-only instruction, no further searches or sources were added in this continuation.

**Blocker:** Web pump ticket `df8d70` is still queued and unsent (`sent:false`, position 5); no conversation URL is available. Therefore M1 review and the same-thread M2 round cannot truthfully be marked complete. The pump says not to retry. **Resume:** when the pump dispatches the ticket and supplies its conversation URL, review the actual M1 reply/gaps and run the required final round; alternatively resume on explicit lead settlement or milestone change. Details are in `PARK.md`.

Integration handoff is already recorded: Beads `b-913l.9`, t64-train-recipe INBOX pointer, Agent Mail 3909. The final recipe commit is `970acda6`; this result/blocker update is committed separately. No D640 GPU job was run, and no AO workspace file was written. Read first: `RECIPE_MOE.md`, then `CHECKPOINT_EVALS.md` and `CURSOR.md`; source notes and index are `sources/S*.md` and `SOURCES.tsv`.

Next-difficulty: 4.0 — local synthesis is complete; remaining work is contingent on Web-pump dispatch or explicit lead settlement, followed by real M1/M2 review and integration.
