# SCO-635 — Router capacity: what explains the 0.456–0.571 expert-drop on tiny batches

**Status:** complete (analysis + HOST probe + tests). **Scope:** explanation and one
recommendation for the matched r128 vs r192 CE run. No edits to `rank_pair_v1/v2`,
model code, or checkpoints. Not a quality comparison. Not PHYS evidence.

## 1. Question

The SCO-513 champion-shaped r128/r192 readiness run (DECISION.md §6) observed
`expert_drop_frac` ≈ 0.456–0.571 on tiny batches (192 padded positions per update).
Is that expected small-batch capacity overflow, or a defect?

Observed values (HOST, `qualification/EXECUTE_v1_AGGREGATE.json`):

| step | r128 | r192 |
|---:|---:|---:|
| 0 | 0.4557291567325592 | 0.4557291567325592 |
| 1 | 0.5291666388511658 | 0.5291666388511658 |
| 2 | 0.4885416626930237 | 0.4911458194255829 |
| 3 | 0.5713541507720947 | 0.5625 |

Steps 0–1 are bit-identical across arms (shared initial router weights + shared data,
deterministic routing); the arms diverge from step 2 as their heads start changing the
shared body. Readiness geometry: 192 padded positions per update
(`qualification/rank_pair_v2.py:185`, 4 steps × 192 per arm), 10 experts, top-1,
capacity factor 2.0, `prev_token_early` per-layer routing (10 routed calls/forward).

## 2. Exact code facts (canonical checkout, main)

- Capacity (training): `C = max(1, ceil(f · n · k / E))` with `n = b·s` — **allocated
  positions including padding** (`experiments/t64_quality/t64cs_hybrid.py:572-573`;
  eval mode hardcodes `capacity = n`, line 573 else-branch).
- Drop counting: token-major first-come-keep per expert, `dropped = 1 - mean(keep)`
  over **all** positions (`t64cs_hybrid.py:270-313`, drop term at :313). No pad mask
  exists anywhere in routing, capacity, balance, z-loss, or the drop metric.
- Step metric: mean of per-call drops (`t64cs_hybrid.py:715`).
- Routing source: `prev_token_early` shifts the early-layer hidden state by one token
  (`experiments/t64_quality/moe_lookahead.py:77-83`), so position t is routed by
  position t−1's early state (first position by a learned default).

## 3. Analytic expected drops (ANALYTIC, exact log-space binomial tails)

Uniform independent top-1 routing, p_e = 0.1: E[drop] = (1/n)·Σ_e E[(Bin(n,0.1)−C)_+].

| n | f | C | uniform E[drop] | one expert q=0.70 | ⅔ pads → one expert |
|---:|---:|---:|---:|---:|---:|
| 64 | 1.0 | 7 | 0.1075 | 0.5909 | 0.5814 |
| 64 | 1.25 | 8 | 0.0594 | 0.5750 | 0.5656 |
| 64 | 2.0 | 13 | 0.00091 | 0.4969 | 0.4875 |
| 192 | 1.0 | 20 | 0.0673 | 0.5958 | 0.5958 |
| 192 | 1.25 | 24 | 0.0147 | 0.5750 | 0.5750 |
| **192** | **2.0** | **39** | **5.3e-07** | **0.4969** | **0.4969** |
| 512 | 1.0 | 52 | 0.0455 | 0.5984 | 0.5979 |
| 512 | 1.25 | 64 | 0.00184 | 0.5750 | 0.5744 |
| 512 | 2.0 | 103 | 9.4e-14 | 0.4988 | 0.4982 |
| 2048 | 1.0 | 205 | 0.0260 | ~0 | 0.5998 |
| 2048 | 1.25 | 256 | 2.2e-06 | ~0 | 0.5749 |
| 2048 | 2.0 | 410 | 3.5e-44 | ~0 | 0.4997 |
| 8192 | 1.0 | 820 | 0.0127 | ~0 | 0.5999 |
| 8192 | 1.25 | 1024 | 7.0e-16 | ~0 | 0.5750 |
| 8192 | 2.0 | 1639 | 1.3e-163 | ~0 | 0.4999 |

At the readiness shape (n=192, f=2.0) **uniform overflow is 5.3e-07** — batch size
alone cannot produce a 0.456–0.571 drop. The maximum uniform value anywhere in the
grid is 0.1075 (n=64, f=1.0). A single dominant expert (q≈0.66–0.77) or ⅔ identical
pads routed to one expert both land at ≈0.50 for any n.

## 4. HOST measurement with the SAME router/capacity/dispatch code

`router_capacity_probe_v1.py`: real `T64CSHybrid` (reduced d_model 64; identical
10-expert top-1 `prev_token_early` per-layer shape), random init seeds 0–4, no_grad
train-mode forwards, n ∈ {64,192,512,2048,8192} × f ∈ {1.0,1.25,2.0} × {full,
padded (⅓ valid, ⅔ PAD id=1)}; per-call top-1 indices captured with a read-only
temporary wrapper; telemetry reconciled per cell (150/150 within 1e-6).
torch 2.1.1, CPU, 4 threads, 10.6 s.

Measured drop (mean over seeds) vs analytic uniform, all 30 cells:

| n | f | mode | analytic uniform | **measured** | max expert share | pad share of dropped | valid-only counterfactual |
|---:|---:|---|---:|---:|---:|---:|---:|
| 64 | 1.0 | full | 0.1075 | **0.4622** | 0.438 | 0 | 0.4622 |
| 64 | 1.0 | padded | 0.1075 | **0.6569** | 0.748 | 0.932 | 0.4027 |
| 64 | 1.25 | full | 0.0594 | **0.4191** | 0.438 | 0 | 0.4191 |
| 64 | 1.25 | padded | 0.0594 | **0.6344** | 0.748 | 0.950 | 0.4027 |
| 64 | 2.0 | full | 0.00091 | **0.2612** | 0.438 | 0 | 0.2612 |
| 64 | 2.0 | padded | 0.00091 | **0.5472** | 0.748 | 0.988 | 0.2445 |
| 192 | 1.0 | full | 0.0673 | **0.4787** | 0.449 | 0 | 0.4787 |
| 192 | 1.0 | padded | 0.0673 | **0.6808** | 0.767 | 0.933 | 0.4684 |
| 192 | 1.25 | full | 0.0147 | **0.4232** | 0.449 | 0 | 0.4232 |
| 192 | 1.25 | padded | 0.0147 | **0.6525** | 0.767 | 0.956 | 0.4278 |
| 192 | 2.0 | full | 5.3e-07 | **0.2760** | 0.449 | 0 | 0.2760 |
| 192 | 2.0 | padded | 5.3e-07 | **0.5658** | 0.767 | 0.995 | 0.2772 |
| 512 | 1.0 | full | 0.0455 | **0.4821** | 0.444 | 0 | 0.4821 |
| 512 | 1.0 | padded | 0.0455 | **0.6859** | 0.769 | 0.931 | 0.4723 |
| 512 | 1.25 | full | 0.00184 | **0.4193** | 0.444 | 0 | 0.4193 |
| 512 | 1.25 | padded | 0.00184 | **0.6550** | 0.769 | 0.955 | 0.4105 |
| 512 | 2.0 | full | 9.4e-14 | **0.2732** | 0.444 | 0 | 0.2732 |
| 512 | 2.0 | padded | 9.4e-14 | **0.5696** | 0.769 | 0.994 | 0.2675 |
| 2048 | 1.0 | full | 0.0260 | **0.4859** | 0.442 | 0 | 0.4859 |
| 2048 | 1.0 | padded | 0.0260 | **0.6872** | 0.766 | 0.864 | 0.4837 |
| 2048 | 1.25 | full | 2.2e-06 | **0.4177** | 0.442 | 0 | 0.4177 |
| 2048 | 1.25 | padded | 2.2e-06 | **0.6538** | 0.766 | 0.870 | 0.4145 |
| 2048 | 2.0 | full | 3.5e-44 | **0.2748** | 0.442 | 0 | 0.2748 |
| 2048 | 2.0 | padded | 3.5e-44 | **0.5688** | 0.766 | 0.875 | 0.2729 |
| 8192 | 1.0 | full | 0.0127 | **0.4868** | 0.441 | 0 | 0.4868 |
| 8192 | 1.0 | padded | 0.0127 | **0.6879** | 0.768 | 0.845 | 0.4858 |
| 8192 | 1.25 | full | 7.0e-16 | **0.4189** | 0.441 | 0 | 0.4189 |
| 8192 | 1.25 | padded | 7.0e-16 | **0.6544** | 0.768 | 0.858 | 0.4179 |
| 8192 | 2.0 | full | 1.3e-163 | **0.2762** | 0.441 | 0 | 0.2762 |
| 8192 | 2.0 | padded | 1.3e-163 | **0.5700** | 0.768 | 0.867 | 0.2753 |

Two HOST facts dominate:

1. **The router is concentrated, not uniform, even at random init.** One expert takes
   ≈44% of top-1 assignments in every full-mode cell (max share 0.438–0.449), so the
   measured drop is 5e5× the analytic uniform value at n=192/f=2.0 (0.2760 vs 5.3e-07)
   and stays ≈0.276 **flat from n=64 to n=8192** — batch size does not cure it.
2. **Pads are routed, consume capacity, and are counted as drops.** In padded cells
   the pads land almost all on one expert (max share 0.75–0.77); the reported drop
   rises to ≈0.55–0.69 with **86–99.5% of dropped positions being pads**, while the
   valid-only masked counterfactual stays at the full-mode level (≈0.27 at f=2.0).

## 5. Counting-rule verification (the metric itself is not buggy)

- **Zeroed-router parity (HOST, 18/18 exact):** zeroed router weights → all
  positions top-1 to expert 0 → drop must equal (n−C)/n. The model reports exactly
  that (float32) for every n∈{64,192,512} × f × mode, e.g. n=192,f=2.0: expected
  0.796875, model 0.796875.
- **Telemetry reconciliation (HOST, 150/150):** recomputed per-call
  Σ_e(X_e−C)_+/n from captured indices equals `last_stats["expert_drop_frac"]`
  within 1e-6 in every cell.

So `expert_drop_frac` faithfully counts what the code dispatches. There is no
counting or capacity-floor bug; the drops are real drops under the written capacity
formula applied to concentrated, pad-inclusive assignments.

## 6. Verdict on the observed 0.456–0.571

**Not explained by batch size within ±0.05 — it points to two design traps, both
confirmed in code and measured in the same dispatch code:**

1. **Concentrated top-1 routing** (`prev_token_early`, small deterministic inputs):
   the single-expert share q implied by the four observed steps at n=192/f=2.0 is
   q ≈ 0.659, 0.732, 0.692, 0.774 (ANALYTIC fit, `readiness_q_fit` in the probe
   JSON) — a dominant expert, consistent with the HOST-measured 0.44 share at random
   init being a *floor* (the readiness model's real early weights concentrate more).
2. **Padding routed and counted** (`t64cs_hybrid.py:572-573, 313`): the readiness run
   pads every update to 192 positions (`rank_pair_v2.py:185`); the HOST padded cell at
   the exact readiness shape (n=192, f=2.0) measures **0.5658** — inside the observed
   band (within 0.005 of step-3 r128's 0.5714), with 99.5% of dropped positions being
   pads.

The combination (real early-weight concentration + ⅓–⅔ pads) covers the full observed
range 0.456–0.571; uniform overflow (5.3e-07) and any batch-size-only story do not.
Eval-mode `capacity = n` (:573) additionally means any eval drop of zero is automatic
and not evidence of healthy routing.

This matches the independent ChatGPT Web second opinion
(`/Volumes/NVM/AI_Agent_Runtime/web-runs/sco627-qwen-tech-20261104/q1-router-drop.chatgpt.md`,
saved 2026-11-04): uniform overflow decisively inconsistent; concentrated/pad
assignment the best hypothesis; same capacity factor and ≥4096-real-token
recommendation direction. Our HOST probe adds the measured concentration floor
(0.44 share / 0.276 drop at random init) and the pad-share split (99.5%) that the
second opinion could only model.

## 7. Recommendation (RECOMMENDATION — not an applied change)

For the matched r128 vs r192 CE run:

1. **Keep capacity factor 2.0 on both arms.** It is ample for a balanced router
   (uniform E[drop] ≤ 0.001 for all n ≥ 64 here); raising it only masks skew.
2. **Minimum 4096 real (non-pad) tokens per individual routed forward** (8192–32768
   preferred; gradient accumulation does not count). This kills uniform overflow
   (≤3.5e-44) and is the ChatGPT second opinion's gate as well. Note the HOST
   measurement: with the current concentrated router, drop stays ≈0.27 even at 8192 —
   so this gate addresses overflow, not the concentration below.
3. **Exclude padding from routing, capacity, aux losses, and the drop numerator and
   denominator** (mask before dispatch; `C` from valid count). This is the single
   change that removes the pad-induced ≈half of the observed readiness drop and makes
   the metric comparable across packings.
4. **Acceptance gate for the CE run: ≤1% valid-token drop per routed call** (plus
   step aggregate and supervised-target drop reported), in both arms, before any
   head-rank quality conclusion is drawn.
5. **Before running, capture the discriminating trace** on one real readiness
   microbatch (exact b/s/token IDs/mask, current router weights): per-call expert
   counts split valid/pad, adjacent-same-expert rate (independent-uniform baseline
   0.1), logged drop vs count-referenced drop, valid-only masked counterfactual.
   Decision rule: logged≠referenced → dispatch/metric bug (not found in this probe's
   geometry); pads dominate overload → padding fix (item 3) suffices for the metric;
   valid assignments still overloaded → router concentration must be fixed
   (balanced routing / trained router) before quality claims are meaningful.

## 8. Provenance

- Evidence classes: ANALYTIC (exact binomial-tail expectations, §3, q-fits), HOST
  (CPU measurement on Mac Pro, torch 2.1.1, §4–5). No PHYS, no SIM, no GPU, no
  training/inference of the readiness model. Extrapolations are labelled as such.
- Deliverables (new paths only, canonical checkout main):
  - `missions/.../study-v2/followups/router_capacity_probe_v1.py`
    SHA-256 `2f2c8579a88927dcee70e85d6c8a159da9c9fe30e9df9b941c3e9067b25720e0`
  - `missions/.../study-v2/followups/test_router_capacity_probe_v1.py`
    SHA-256 `e499f356902d237f55de8939ac146004d11bde14d153201eefb1911f75aa871a`
  - this report: `missions/.../study-v2/followups/ROUTER_CAPACITY_v1.md` (SHA in
    the issue comment / private manifest)
- Private evidence: `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/82b6417c-f441-4568-9227-3c7de445b7e6/`
  - `probe_results_v1/probe_results_v1.json` (150 cells + analytic + parity, 10.6 s)
    SHA-256 `2c8ada3e8832d0a8ad940427ef18f5e5f48bae673b6640def5870158b33bce49`
  - `test_run_v1.log` `225d07bc…` (prior run), `test_run_v2.log` `65e46918…` (prior
    run), `test_run_v3.log` `acf31c45…` (this run: 6/6 PASS, 0.39 s)
- Acceptance: test suite on CPU in 0.39 s < 5 min, 6/6 pass (test_run_v3.log).
  Environment note: the README's `uv run --offline` pattern cannot resolve numpy/torch
  (not in the offline cache), so runs used Homebrew python3.11 + torch 2.1.1 — the
  same environment the earlier runs of this issue recorded.
- Inputs: `study-v2/DECISION.md` §6, `qualification/READINESS_RESULTS.md`,
  `qualification/EXECUTE_v1_AGGREGATE.json`, `qualification/rank_pair_v2.py`; model
  code `experiments/t64_quality/t64cs_hybrid.py` (:572-573, :270-313, :715),
  `experiments/t64_quality/moe_lookahead.py` (:77-83).

## 9. Limitations

- Reduced d_model (64 vs 512) changes router logits, not the dispatch shape;
  concentration magnitude at random init is a floor, not the readiness model's exact
  per-expert counts (the q-fits bound the real run: 0.66–0.77).
- The discriminating trace on the *actual* readiness microbatch (item 7.5) is the
  remaining evidence to split padding vs real-token contribution exactly; it needs
  the readiness checkpoint/inputs and is written up as the next step, not executed
  here (CPU-only rule, no GPU job).
