Incomplete: finalization recorded, but the research stop condition and required M1 review/M2 Web round remain unmet; no further search was run under the lead's Finalize-only directive.

## Final verdicts

- **Small Top-1 (keep as baseline; no universal gain claim):** retain the built 10-expert Top-1 plus shared-FFN topology pending a matched D640 Top-1/Top-2 and dense comparison. The closest 124M Top-1 study and the 80M GMoE result support feasibility, but the latter trails stronger sparse variants and is not parameter/topology matched (`S366`, `S390–S391`).
- **Balancing/capacity (keep current settings; add telemetry):** keep `aux_coef=0.01`, balance plus `0.1*z`, and capacity factor 2.0. Aggregate aux near 1.01 is not per-expert health; measure layer/group expert counts, drops and balance-loss scope before changing settings (`S219–S220`, `S356`, `S376`, `S379`).
- **Previous-token routing (keep execution; needs trained comparison):** the +0.547±0.009 CE same-token route swap is an untrained intervention, not evidence against a trained alternative. Preserve execution and separate speculative prefetch from route selection; compare paired heldout CE and real transfer cost (`CHECKPOINT_EVALS.md` §a; `S384–S386`, `S392`).
- **Loop routing (keep replay baseline; needs matched canary):** current code computes routes at the first loop and reuses them, so `loop_expert_reuse=1` is structurally forced. Compare route replay with recomputation/per-loop routers at matched tokens/FLOPs, checking quality and N64 bytes (`S298`, `S339–S347`; local implementation).
- **Staging/freezing/dropout (reject as default):** train experts and shared FFN jointly/trainably. Dense-to-MoE conversion is only a canary with logit-equality and matched-token/compute checks; evidence does not justify freezing, per-expert LR or expert dropout defaults (`S011–S015`, `S043`, `S074–S076`, `S368–S369`).
- **Expert QAT/INT4 (conditional; needs deployment-path validation):** retain fake-QAT only if it matches the exact N64 packed path. The measured float/fake-QAT gap is not a packed-INT4 comparison; require route/quantization diagnostics and paired heldout loss (`CHECKPOINT_EVALS.md` §c; `S168–S173`, `S377`).

## Five prioritized recommendations

1. Instrument route identity, per-loop overlap, per-expert counts, heldout CE and transfer bytes; only then test loop-specific routing against forced route replay (`S298`, `S339–S347`).
2. Shadow-evaluate previous-token versus same-token routing and early same-token prefetch. Track useful coverage, misses, bytes and paired CE; do not substitute predicted routes into execution without a trained comparison (`S384–S386`; `CHECKPOINT_EVALS.md` §a).
3. Keep aux/capacity unchanged while adding per-expert and loss-scope telemetry; test one balancing change at a time only if imbalance or drops are verified (`S219–S220`, `S356`, `S376`, `S379`).
4. Keep joint trainable MoE as the default; treat dense upcycling as a small, matched post-coherence experiment with copied experts first and no arbitrary perturbation (`S368–S369`).
5. Validate exact exported N64 expert quantization against float and fake-QAT before deciding whether expert-only QAT or a precision change helps (`S168–S173`, `S377`; `CHECKPOINT_EVALS.md` §c).

The recipe is deliberately conservative: no sourced paper or local result isolates a numeric quality gain for a proposed D640 MoE change. Local checkpoint evidence also shows the same-token route swap is not a trained-router experiment, float/fake-QAT is not packed INT4, and the 256-token-trained checkpoint degrades at longer positions; follow the separately recorded seq-512 stage decision (`CHECKPOINT_EVALS.md`; `SEQ512_SWITCH.md`). No GPU jobs were run.

Research remains incomplete: `SOURCES.tsv` contains 312 opened-page/access records and `SEARCHES.tsv` contains 71 logged rounds. Pass 71 added no sources, but Pass 70 did; the two-consecutive-no-new-source rule is not met. Per the latest lead Finalize-only note, no new search was run this pass. The six-topic research stop condition and required M1 review/M2 remain unmet. Pass 70 adds upcycling and quantization-routing evidence (`S394–S398`); passes 67–70 added relevant evidence, while pass 71 found no new source; the two-consecutive-no-new-source saturation criterion is unmet. The repository recipe is delivered and already committed as `970acda6`; this pass records finalization status only. The active native goal still requires saturation and real M1/M2 review, so the lead Finalize-only note is not evidence those conditions occurred. M1 review and M2 are not claimed.

Blocker: Web ticket `df8d70` is still queued and unsent (`sent:false`, position 5); the pump reports 7 unresolved turns over its cap of 2 and says not to retry. There is no conversation URL, so the actual M1 reply cannot be reviewed and the same-thread M2 round cannot be fired.

Resume: inspect the existing ticket only; resume M1 review and same-thread M2 if the pump dispatches it and exposes its conversation URL. Otherwise resume on an explicit lead settlement or a changed pump constraint. Continue local research meanwhile; do not requeue.

Integration: Beads `b-913l.9`; recipe integration commit `970acda6`; prior t64-train-recipe Agent Mail handoff `3909` and INBOX pointer are recorded in the lane cursor. No change contradicts the integrated `RECIPE.md`; the recipe adds qualifications and matched-canary requirements.



## Pass 72: finalization status

- Re-read the authoritative task/goal/cursor and existing recipe/source artifacts. The latest lead note directs Finalize-only and prohibits new searches; no sources or search rounds were added.
- Recipe `RECIPE_MOE.md` remains committed (`970acda6`); its six verdicts, ranked checks and rejected ideas are preserved. Integration target `t64-train-recipe` already has the Beads comment, Agent Mail handoff and INBOX pointer recorded above.
- M1 ticket `df8d70` remains queued/unsent (`sent:false`, position 5); no conversation URL or actual M1 reply is available. M1 review and same-thread M2 are not claimed. The repository RESULT therefore remains Incomplete under the active native goal despite the lead Finalize-only note.

Next-difficulty: 4.0 — remaining research needs a Web-pump dispatch plus cross-topic matched D640 experiments and deployment-path QAT validation.
