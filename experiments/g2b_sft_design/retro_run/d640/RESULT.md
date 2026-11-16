Incomplete: Blocker: the owner-directed final Extra High Web round cannot be issued until queued M1 ticket df8d70 is sent and exposes its conversation URL. Resume: use that same thread after the pump sends it, or tensor64-lead explicitly changes the same-thread requirement/settles the ticket.

Verdicts (see RECIPE_MOE.md; local evidence is in CHECKPOINT_EVALS.md and SEQ512_SWITCH.md):
1. Adopt the current 10-expert top-1 plus shared-FFN shape as baseline, not as a general sparse-over-dense claim. Closest small top-1 evidence is mixed; no numeric D640 gain is established. Sources: S001–S005, S181–S185, S237–S239.
2. Adopt aux_coef=.01 and CF=2 for now; do not infer expert health from aggregate aux≈1.01 or sampled zero drops. Add per-expert/per-loop counts and verify balance scope before adjusting. Sources: S001–S005, S059–S062, S219–S220.
3. Adopt the existing previous-token execution path pending a trained comparison; reject reading the same-token swap (+0.547±0.009 CE) as a trained same-token-router result. Preserve speculative prefetch/execution distinction. Sources: S006–S010, S031–S035, S159–S163, S180; CHECKPOINT_EVALS.md §a.
4. Adopt shared per-layer router as baseline; defer per-loop copies to a token/FLOP-matched canary logging route turnover and heldout quality. Sources: S050–S057, S078–S080, S106, S144–S146, S230.
5. Reject freeze, separate per-expert LR, and routine expert dropout as defaults; keep MoE components jointly trainable. Treat dense-to-MoE upcycling only as an optional matched canary. Sources: S011–S015, S043, S074–S076, S109–S112, S210–S215, S237–S239.
6. Keep QAT conditional on exact N64 packed-path evidence; fake-QAT trails float by 0.037±0.002 CE but that is not a packed-INT4 comparison. Sources: S020, S044–S046, S096–S100, S168–S173; CHECKPOINT_EVALS.md §c.

No contradiction with the lead-integrated RECIPE.md was found; the checkpoint results constrain interpretation rather than establish alternate trained MoE settings. Integration is handed off in Beads b-913l.9, t64-train-recipe/INBOX.md, and Agent Mail 3909. No new searches/sources or GPU jobs this turn.
Next-difficulty: 2.5 — after the named Web-thread trigger, run the final review and integrate its reply; do not retry the queued M1 send.
