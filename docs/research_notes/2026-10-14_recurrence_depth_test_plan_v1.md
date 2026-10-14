# Recurrence depth test plan v1 (2026-10-14)

## Question
Is recurrence depth 8 actually beneficial for the resident-core T64-CS (3 physical blocks, shared weights, kv_share_loops, head_rank 128), versus 4?

## Hypotheses
- H1 (inference depth): at a fixed checkpoint, more loops lower NLL and improve factual/coherence scores, with diminishing returns.
- H2 (trained depth): a model trained at 8 (L100) beats one trained at 4 (L80) when each runs at its own trained depth; the extra loops cost RSP time only because weights stay resident.
- H3 (variable depth): training with depth sampled uniformly from 2-8 (L140, evaluated at 8) yields one model usable at every depth, enabling adaptive compute on N64. A model trained at fixed depth is expected to degrade or stay flat when run deeper than trained.

## Method (cheap, eval-only after training)
- Queue file `experiments/t64_quality/wave6_depth.json`: L140 training (1B tokens, `loops_train_range [2,8]`) plus 12 eval-only jobs: L80, L100, L140 at depths 2, 4, 6, 8, each depending on its training job.
- Each job runs the locked 48x128 generation eval and a val NLL on the locked-eval-excluded general/reasoning validation set, via `eval_english_facts_qat_bits_v1.py --loops D`.
- Depth <= trained: a prefix of the recurrence (`active_loops`). Depth > trained (L80 at 6 or 8): the per-step tables (step embeddings, per-step routers, loop gates) are extended by reusing the last trained loop's row. Blocks are shared, and with kv_share_loops later loops attend over loop-0 K/V, so the extra loops are well defined. This is a clamp-to-last convention, not a trained behavior, so treat L80@6 and L80@8 as extrapolation.
- Seed noise: decoding is frozen (seed 1996); where budget allows re-run one cell with two other decode seeds.

## Decision rule
Depth d is "beneficial" at a checkpoint if both hold:
1. Factual and coherence scores on 48x128 improve over depth d-2 by more than seed noise, and
2. val NLL drops by at least 0.02 versus d-2.

Trained-depth effect: compare L100@8 with L80@4 using the same two criteria. Random-depth value: L140 is adequate if its NLL at each depth is within 0.02 of the matching fixed-depth specialist at depth 4 and 8, while L80 and L100 degrade off their trained depth. If NLL improves but scores do not, report depth as NLL-only and do not spend N64 RSP time on it.

## Literature
- Dehghani et al., Universal Transformers, arXiv:1807.03819 (ICLR 2019): shared-weight recurrence over depth with per-step embeddings and dynamic halting. Checked on arXiv 2026-10-14 (abstract).
- Geiping et al., Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach, arXiv:2502.05171 (2025): a recurrent block unrolled to arbitrary depth at test time; training samples the iteration count from a log-normal Poisson distribution (their Fig. 3), the model behind our `loops_train_range`. Checked abstract and text on arXiv 2026-10-14. Note it recurs on a latent state with a different architecture and scale (3.5B), so effect sizes need not transfer.
