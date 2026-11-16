Done: `experiments/g2b_sft_design/retro_run/d640/RECIPE_MOE.md` — commit `6617139d` (Tensor64).

## Final topic verdicts

1. **Small top-1 MoE — keep as baseline; needs a matched run before changing.** Controlled six-layer 27M evidence favors top-2 by 0.1016±0.0025 validation loss over three 20M-token seeds, but expert count and width change together and the model is far smaller than D640. Add a topology-matched top-1/top-2 canary only if training bandwidth and N64 cost allow. No numeric D640 gain is supportable. (S376, S380–S381)
2. **Balance/capacity — keep current aux=0.01 and capacity factor 2; add expertwise and scope telemetry.** Aggregate aux≈1.01 cannot rule out dead/skewed experts. Do not retune without per-expert/per-loop counts, drop rates, loss-scope validation and heldout quality. (S374–S379; local telemetry in RECIPE_MOE.md)
3. **Previous-token routing — keep deployed path; needs a trained comparison.** The same-token route swap costs +0.547±0.009 CE on this checkpoint, but its router was trained on previous-token state, so that intervention is not a fair trained alternative. Compare routes, paired CE and prefetch bytes in a matched trained canary; distinguish speculative prefetch from executed routing. (S373, S382; CHECKPOINT_EVALS.md §a)
4. **Loop routing — keep current route replay; needs an isolated canary.** The logged reuse=1 is structurally forced by the implementation, not evidence of natural route agreement. Compare replay against recomputation and, separately, loop-specific router copies with heldout quality and N64-byte accounting. (S298, S302–S306, S339–S347; local implementation)
5. **Staging/freezing/dropout — reject as defaults.** Jointly train experts and shared FFN; do not add expert freezing, per-expert LR or expert dropout without a D640 matched result. Upcycling remains an optional post-coherence experiment, not a demonstrated default. (S368–S369, S372)
6. **QAT/INT4 — conditional; needs exact deployment-path validation.** The measured float/fake-QAT gap does not measure packed INT4. Require export/packed-kernel parity, expertwise quantization error and paired heldout CE before changing the QAT policy. (S371, S377; CHECKPOINT_EVALS.md §c)

## Top recommendations / local reconciliation

- Preserve the live top-1, `prev_token_early`, `route_mode=per_layer`, balance loss and capacity settings until isolated comparisons show a quality/bytes improvement.
- Improve telemetry first: expert and loop route counts, global-vs-local balance scope, drops, router margins, and heldout/domain CE.
- Keep QAT conditional on the exact N64 packed path; route agreement alone is not a quality metric.
- Separately, the lead's seq-512 restart decision is supported by the local position-loss curve; under current VRAM use `--seq-len 512 --perf-coalesce 1 --grad-accum 32` as documented in `SEQ512_SWITCH.md`.
- The new small top-2 result challenges any broad claim that top-1 is universally best, but does **not** contradict the integrated `RECIPE.md` or this section's cautious D640 baseline: it is a 27M, different-topology study and both documents defer a D640 change pending a matched canary. The +0.547 route swap likewise does not contradict keeping the trained previous-token path because the swapped route is not a separately trained alternative.

## Completion and remaining external dependency

The recipe and source archive are committed in Tensor64 (`6617139d`). Prior handoff is recorded for Beads `b-913l.9`, integration commit `970acda6`, and Agent Mail message `3909`. The requested final same-thread Web round could not be fired: existing M1 ticket `df8d70` remains queued, `sent:false`, with no conversation URL, and its pump instruction says do not retry. Therefore no M1 reply review or M2 is claimed. Resume that external step only after actual dispatch supplies the conversation URL (or the lead explicitly settles the milestone). No GPU jobs were run.

Next-difficulty: 3.0 — remaining work depends on dispatched Web feedback and matched D640 canary results across routing, balance and packed-QAT behavior.
