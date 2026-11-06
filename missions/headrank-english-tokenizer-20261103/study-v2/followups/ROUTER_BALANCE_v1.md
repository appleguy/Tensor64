# SCO-828 — Router balance: can a cheap router change break the concentrated `prev_token_early` top-1 routing?

**Status:** complete (HOST toy study + ANALYTIC ceilings + tests). **Scope:** one CPU-only toy
comparison of router variants on the SAME dispatch code as SCO-635. No edits to model code,
`moe_lookahead.py`, `t64cs_hybrid.py`, checkpoints or runners (the study subclasses `T64CSHybrid`).
No GPU, lease, SC64, network or paid API.

> **This is a toy CPU result. It is not evidence about the trained Tensor64 model, not a quality
> comparison, and not PHYS evidence.** Toy size: d_model 64, vocabulary 256, 10 experts, top-1,
> f=2.0, at most 300 optimiser steps, 3 seeds, synthetic Zipfian token data. The readiness model
> uses vocabularies of 8K-16K and a trained body.

## 0. Evidence labels used in every table and sentence

| label | meaning |
|---|---|
| **HOST** | measured on the Mac Pro CPU with the real `T64CSHybrid` router / capacity / dispatch code (forward passes or the toy training run). Mean +/- half-range over seeds 0-2 unless stated. |
| **ANALYTIC** | arithmetic on the exact Zipf token probabilities (token-deterministic routing ceilings, hash share distribution) or the SCO-635 binomial formulas. No model run. |

There is no PHYS (real N64) and no SIM number anywhere in this report. Where a cell below is not
labelled, its table caption carries the label.

## 1. Verdict

**No variant brings the max-expert share below 0.2 within 300 toy steps on all three seeds. The
cheapest-passing variant is therefore "none"** (`pick_cheapest` returns `null`, `all_passing = []`).
Pass rule: share after step 300 below 0.2 for EVERY seed (upper end of the range), cheapest =
lowest cost rank (0 config/init only, 1 extra training-time op, 2 replaces the router), then declared order.

- HOST: the stock router starts at share 0.493 +/- 0.042 (single expert), drop 0.323 +/- 0.047, and
  reaches 0.276 +/- 0.025 / 0.084 +/- 0.025 after 300 steps (lr 2e-3).
- HOST: closest to the target, still not below it: `v5_aux_x10_lr6e-4` (aux coefficient x10, lr 6e-4)
  at 0.209 +/- 0.010 (worst seed 0.216), then `v0_current_lr6e-4` at 0.222 +/- 0.008 (worst seed 0.233).
- HOST: the spec variants (jitter, z-loss, zero-init / small-std, hashed) land at 0.228-0.278; none
  changes the picture by more than about 0.05 against variant 0.
- HOST, at init only the hashed router changes balance (0.228 vs 0.493). Zero-init is the worst
  start (share 1.000, drop 0.800). Jitter, z-loss and small-std leave the init share unchanged
  (jitter is training-only; small-std keeps the same argmax; z-loss is a training-time term).
- ANALYTIC: a hashed prev-token router cannot reach 0.2 reliably on this Zipf-1.0 stream. The head
  token alone is 16.35% of prev tokens, so any token-deterministic router has max share >= 0.1635
  (optimal bin-packing / LPT table: 0.1635), and a random hash salt gives mean 0.249 (range
  0.184-0.421 over 2000 salts; only 4.2% of salts are below 0.2). A salt-searched or table-based
  assignment could pass; that was NOT measured here.

If the lead needs a ranked answer to "what is cheapest": nothing passes; if a looser, mean-share
reading is wanted (HOST, 3-seed mean < 0.2), nothing passes under that either (best mean 0.209).

## 2. Variants (what was changed, what was held fixed)

Held fixed across all variants (HOST): experts, top-1, capacity factor f=2.0, capacity formula
`C = max(1, ceil(f*n*k/E))`, data, optimiser, steps, eval batch. Changed: only the routing step
(`BalanceModel(T64CSHybrid)` overrides `_route` and `forward`). The v0 wrapper is bit-identical to the stock model (test).

| variant | change | cost rank | note |
|---|---|---:|---|
| `v0_current` | router as-is (init std 0.02, aux = balance + 0.1 z) | 0 | baseline, lr 2e-3 |
| `v0_current_lr6e-4` | as v0 at the repo-default lr 6e-4 | 0 | added so lr is not confounded |
| `v1_jitter_0p01` | multiplicative uniform jitter 0.01 on router input, training only | 1 | Switch-Transformer default |
| `v1_jitter_0p5` | same, jitter 0.5 | 1 | strong |
| `v2_zloss_x10` | z-loss term inside the model aux scaled x10 | 0 | stock aux already has 0.1 z |
| `v3_zero_init` | router weights exactly 0 | 0 | |
| `v3_small_std` | router weights x0.1 (std 0.002) | 0 | same argmax as v0 at init (test) |
| `v4_hash_prevtok` | hashed prev-token id (uint32 avalanche + per-seed/layer salt) mod 10, gate 1.0, no learned router | 2 | balance ceiling; aux n/a |
| `v5_aux_x10` | aux coefficient 0.01 -> 0.1 | 0 | **post-hoc**, see section 7 |
| `v5_aux_x10_lr6e-4` | aux x10 at lr 6e-4 | 0 | **post-hoc**, see section 7 |

Data (HOST): synthetic Zipf, **exponent 1.0** (fitted top-30 exponent 0.993), ranks 1..254 mapped to
token ids 2..255 by a fixed permutation, with a sticky repeat (P=0.3) that keeps the marginal and the
prev-token distribution exactly Zipf. Top token probability 0.1635 (ANALYTIC). Position 0 uses the
learned default as in the stock model. Toy training: AdamW (betas 0.9/0.95, wd 0), lr 2e-3 with a
10-step warmup unless the variant says 6e-4, clip 1.0, loss = CE + aux_coef * model aux,
aux_coef 0.01, train batch 8x128 (n=1024). Evaluation: fixed 16x128 batch (n=2048, seed 20261105),
train-mode `no_grad` so capacity is the real training capacity (eval mode uses capacity n, which hides drop),
jitter OFF (an extra jitter-ON number is given in section 3).

## 3. Results (HOST, 3 seeds, mean +/- half-range)

Share = max-expert share of top-1 assignments, averaged over the 10 routed calls of a forward pass.
Drop = fraction of tokens over capacity. Aux = model aux (balance + 0.1 z). Cost = rank from section 2.

| variant | share init | share @300 | worst seed @300 | drop init | drop @300 | aux init | aux @300 | cost |
|---|---|---|---:|---|---|---|---|---:|
| v0_current | 0.493 +/- 0.042 | 0.276 +/- 0.025 | 0.302 | 0.323 +/- 0.047 | 0.084 +/- 0.025 | 1.673 +/- 0.020 | 1.134 +/- 0.036 | 0 |
| v0_current_lr6e-4 | 0.493 +/- 0.042 | 0.222 +/- 0.008 | 0.233 | 0.323 +/- 0.047 | 0.032 +/- 0.009 | 1.673 +/- 0.020 | 1.097 +/- 0.040 | 0 |
| v1_jitter_0p01 | 0.493 +/- 0.042 | 0.242 +/- 0.011 | 0.253 | 0.323 +/- 0.047 | 0.050 +/- 0.006 | 1.673 +/- 0.020 | 1.133 +/- 0.022 | 1 |
| v1_jitter_0p5 | 0.493 +/- 0.042 | 0.242 +/- 0.003 | 0.244 | 0.323 +/- 0.047 | 0.050 +/- 0.004 | 1.673 +/- 0.020 | 1.115 +/- 0.013 | 1 |
| v2_zloss_x10 | 0.493 +/- 0.042 | 0.278 +/- 0.017 | 0.290 | 0.323 +/- 0.047 | 0.089 +/- 0.011 | 6.465 +/- 0.023 | 1.099 +/- 0.008 | 0 |
| v3_zero_init | 1.000 +/- 0.000 | 0.244 +/- 0.005 | 0.248 | 0.800 +/- 0.000 | 0.058 +/- 0.009 | 1.530 +/- 0.000 | 1.153 +/- 0.005 | 0 |
| v3_small_std | 0.493 +/- 0.042 | 0.232 +/- 0.006 | 0.236 | 0.323 +/- 0.047 | 0.042 +/- 0.008 | 1.543 +/- 0.002 | 1.123 +/- 0.036 | 0 |
| v4_hash_prevtok | 0.228 +/- 0.005 | 0.228 +/- 0.005 | 0.234 | 0.033 +/- 0.007 | 0.033 +/- 0.007 | n/a | n/a | 2 |
| v5_aux_x10 (post-hoc) | 0.493 +/- 0.042 | 0.228 +/- 0.010 | 0.239 | 0.323 +/- 0.047 | 0.037 +/- 0.005 | 1.673 +/- 0.020 | 1.022 +/- 0.007 | 0 |
| v5_aux_x10_lr6e-4 (post-hoc) | 0.493 +/- 0.042 | 0.209 +/- 0.010 | 0.216 | 0.323 +/- 0.047 | 0.019 +/- 0.008 | 1.673 +/- 0.020 | 1.007 +/- 0.001 | 0 |

Reading notes (all HOST):

- The z-loss x10 aux at init (6.465) is 1.673 + 9 * 0.1 * z (z_init 5.32); the extra is just the scaled z term. z falls to 0.61 at step 300 (v0: 1.00).
- Aux (balance part) ends at 1.003-1.038 for every learned router, where perfect soft balance is 1.0. The differentiable balance loss is nearly satisfied while the hard top-1 share is still 0.21-0.28, so a near-1.0 aux does not imply share < 0.2.
- Worst single routed call (not the mean over the 10 calls) at step 300: v0 0.437, v0 lr 6e-4 0.308, jitter 0.355 / 0.321, z-loss x10 0.439, zero-init 0.321, small-std 0.326, hash 0.273, aux x10 0.320, aux x10 lr 6e-4 0.271. Under a worst-call reading no variant is near 0.2 (init worst call: 0.776 for the stock router, 1.000 for zero-init, 0.273 hashed).
- Jitter evaluated WITH noise on (HOST, `share_final_noisy`): jitter 0.01 gives 0.242 +/- 0.011, jitter 0.5 gives 0.218 +/- 0.007; still above 0.2, and noisy evaluation is not what dispatch would use at inference.
- Training NLL is the same for every variant within noise (first-10-step mean 5.19-5.30, last-10 3.62-3.70, lr 6e-4 slightly higher at 300 steps). The toy cannot distinguish variants on quality, and no quality claim is made.

### Share trajectory (HOST, mean over seeds, mean over 10 routed calls)

| variant | s0 | s2 | s4 | s10 | s25 | s50 | s100 | s150 | s200 | s250 | s300 | first step <0.2 on all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v0_current | 0.493 | 0.449 | 0.340 | 0.253 | 0.246 | 0.254 | 0.258 | 0.265 | 0.251 | 0.259 | 0.276 | never |
| v0_current_lr6e-4 | 0.493 | 0.481 | 0.448 | 0.256 | 0.187 | 0.185 | 0.211 | 0.204 | 0.223 | 0.227 | 0.222 | 25 (transient) |
| v1_jitter_0p01 | 0.493 | 0.449 | 0.340 | 0.255 | 0.249 | 0.257 | 0.262 | 0.243 | 0.248 | 0.261 | 0.242 | never |
| v1_jitter_0p5 | 0.493 | 0.454 | 0.359 | 0.255 | 0.248 | 0.244 | 0.258 | 0.242 | 0.252 | 0.257 | 0.242 | never |
| v2_zloss_x10 | 0.493 | 0.493 | 0.490 | 0.391 | 0.353 | 0.288 | 0.283 | 0.290 | 0.275 | 0.268 | 0.278 | never |
| v3_zero_init | 1.000 | 0.995 | 0.992 | 0.989 | 0.371 | 0.287 | 0.263 | 0.265 | 0.263 | 0.263 | 0.244 | never |
| v3_small_std | 0.493 | 0.386 | 0.445 | 0.316 | 0.321 | 0.327 | 0.270 | 0.236 | 0.255 | 0.284 | 0.232 | never |
| v4_hash_prevtok | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | never |
| v5_aux_x10 | 0.493 | 0.417 | 0.296 | 0.239 | 0.242 | 0.252 | 0.235 | 0.227 | 0.233 | 0.230 | 0.228 | never |
| v5_aux_x10_lr6e-4 | 0.493 | 0.470 | 0.418 | 0.254 | 0.194 | 0.202 | 0.179 | 0.202 | 0.198 | 0.192 | 0.209 | 100 (transient) |

The checkpoint-to-checkpoint wiggle (about +/-0.01-0.02 from the fixed eval batch plus training noise)
is as large as the gap to 0.2, so "first step below 0.2" is fragile. `v0_current_lr6e-4` dips to
0.185-0.187 at steps 25-50 and then drifts back up to 0.222; that dip is not a pass.

## 4. Why variant 0 starts concentrated (HOST diagnostics) and what that implies

- HOST: the router input carries a large common direction. ||mean_t h_t||^2 / mean_t ||h_t||^2, averaged over the 10 routed calls, is
  0.55 / 0.44 / 0.57 (seeds 0/1/2, Zipf data) and 0.53 / 0.44 / 0.55 (uniform tokens). About half the squared norm of
  the router input is one shared vector, so every position scores the experts nearly alike and the argmax often agrees.
- HOST: scaling the router weights does not change the argmax, so `v3_small_std` has the SAME init
  share as v0 (0.493). That is the reason init-scale tweaks are not a balance fix; only the learned
  weights, a different input, or a different router can change it. Zero-init removes the learned
  asymmetry but ties break to expert 0, so all positions pick expert 0 (share 1.000, drop 0.800),
  which matches the zeroed-router parity from SCO-635.
- HOST: the stock aux (balance coefficient 0.01) pulls the share down quickly in the first ~10 steps at lr 2e-3
  (0.493 -> 0.253) and then plateaus at 0.25-0.28; ten times the coefficient plateaus lower (0.228), and
  a smaller lr plus aux x10 gets to 0.209. The levers that help are optimiser-side (aux strength, lr), not
  router-side.
- HOST, Zipf exponent sweep at init (3 seeds, no training; v0 share / hashed share / hashed drop):
  exponent 0.0: 0.470 / 0.135 / 0.000; 0.8: 0.482 / 0.183 / 0.002; 1.0: 0.493 / 0.228 / 0.033;
  1.2: 0.514 / 0.297 / 0.107; 1.5: 0.580 / 0.433 / 0.250. The stock router is concentrated (0.47) even on a flat token
  distribution; Zipf skew only raises it. The hashed router tracks the head token and degrades with skew.
- ANALYTIC ceilings by exponent (top-token prob / LPT table min max-share / random-hash mean share over salts):
  0.0: 0.004 / 0.102 / 0.132; 0.8: 0.093 / 0.101 / 0.189; 1.0: 0.163 / 0.163 / 0.249; 1.2: 0.254 / 0.254 / 0.330;
  1.5: 0.402 / 0.402 / 0.463. With a head token above about 20% of prev tokens, no token-deterministic router can pass; at
  exponent 1.0 it is possible only with a table or a salt search, not a random hash.
- Caveat on the bound: it applies to token-deterministic routers (the hash). The learned `prev_token_early` router also sees context
  through the first resident pass, so it is not bounded by 0.1635; its floor in this toy is empirical (0.21-0.28 after 300 steps), not analytic.

## 5. Reproduction of the SCO-635 numbers (acceptance check, HOST)

Variant 0 through the SCO-635 harness (`run_cell`, seeds 0-4, uniform tokens, full mode), torch 2.14.1:

| n | share (mean) | drop (mean) | SCO-635 reference | within tolerance |
|---:|---|---|---|---|
| 64 | 0.4375 | 0.2613 | share 0.438, drop 0.2612 (`ROUTER_CAPACITY_v1.md`, f=2.0 full) | yes |
| 8192 | 0.4410 | 0.2762 | share 0.441, drop 0.2762 | yes |

The drop is flat in n (0.261 at n=64, 0.276 at n=8192) and both cells match the SCO-635 figures to
within 0.001 even though SCO-635 ran torch 2.1.1; this study ran torch 2.14.1. Test:
`test_variant0_reproduces_sco635_init_share_and_flat_drop`.

## 6. What this does and does not support

Supported (HOST, toy): (a) with the stock router, concentration is present at init regardless of the
token distribution and is partly removed by a few training steps under the existing aux; (b) none of
jitter, z-loss x10, zero-init or small-std gets the share below 0.2, and zero-init is worse at init; (c) a hashed
prev-token router fixes init balance (0.228, drop 0.033) but sits above 0.2 on Zipf-1.0 prev tokens; (d)
aux-strength and lr change the post-training share more than any router-side change tested.

Not supported: any claim about the trained Tensor64 model, the readiness r128/r192 run, other
vocabularies (toy 256 vs 8K-16K), other depths or the real data distribution; any quality claim;
anything about a table-based or salt-searched hash (ANALYTIC only); anything beyond 300 steps.

Recommended next step (not launched; no GPU was used): if a balance change is wanted in the
readiness run, the cheapest candidate to test on the real model is rank 0 (config only): a stronger
balance coefficient and a smaller lr, measured on the real data with the SCO-635 drop metric. Treat the
toy ordering as a hypothesis only. A hashed router is rank 2 and cannot be expected to reach 0.2 at
Zipf-1.0 without an assignment table.

## 7. Deviations and disclosures

1. **No variant passes**, so the "cheapest variant that brings share below 0.2" is not defined. The report says so rather than relaxing the threshold.
2. **v5 variants were added post-hoc.** The first full run (8 variants, private `results_v1/`) found no pass, so `v5_aux_x10` and
   `v5_aux_x10_lr6e-4` were added and the study was re-run in full (private `results_v2/`, canonical). The shared 8 variants are identical
   between the two runs (checked: share init/final and drop final match exactly). v5 is outside the spec's variants (0-4) and is labelled post-hoc; a quick
   seed-0 grid (scratch only) of aux coefficient {0.1, 1.0} x lr {2e-3, 6e-4} preceded the choice. Share @300: (0.1, 2e-3) 0.229; (0.1, 6e-4) 0.196;
   (1.0, 2e-3) 0.265; (1.0, 6e-4) 0.213. Only (0.1, 6e-4) was below 0.2, and only on seed 0. That grid is exploratory and not in the tables.
3. **lr 2e-3 for the toy** (variants 0-4) is a toy choice for fast learning in 300 steps; the repo default is 6e-4, so `v0_current_lr6e-4` and `v5_aux_x10_lr6e-4` were added to separate lr from router changes.
4. **Wall time.** Canonical run: toy-optimisation elapsed 329.0 s (5.5 min, 6 processes, 1 thread each); total 334.9 s. The serial sum of
   per-run seconds is 1202.8 s (20.05 min), inflated by machine load (about 18 on 24 cores; one 300-step run is about 30 s unloaded, 33-50 s observed). The preliminary
   run took 159.6 s elapsed (917 s serial sum), and scratch exploration plus smoke runs added under a minute. Cumulative elapsed toy time is about 9 minutes; cumulative serial-CPU time exceeds 20 minutes. If the "under 20 minutes" cap is read as serial CPU time, the extra runs exceed it; as elapsed wall time it holds.
5. **Share definition.** "Max-expert share" is the mean over the 10 routed calls of the per-call max-expert fraction; the worst call is reported separately in section 3.
6. **torch 2.14.1**, not SCO-635's 2.1.1 (offline uv cache; `filelock<=4.2.6` pin so the cached torch resolves). Python via `uv run --offline --no-project`, no installs outside uv's cache.
7. **Hash aux** is n/a (no router; gate weight 1.0, balance 0, z 0). The hash salt is per seed and per layer, so the 3 seeds sample 3 salts (mean 0.228, below the analytic salt mean 0.249 by chance).
8. **Seeds:** 3 for the toy runs, 5 for the SCO-635 reproduction, 3 for the exponent sweep (hash share analytic over 500 salts there, 2000 for the headline).

## 8. Files and reproduction

Repo (new files only, uncommitted): `router_balance_v1.py`, `test_router_balance_v1.py`, `ROUTER_BALANCE_v1.md` in this directory.
Private raw outputs and manifest: `/Volumes/NVM/Tensor64-Private/working/overnight-sco574-qwen/SCO-828/`
(`results_v2/results_v1.json` and `table_v1.md` are canonical; `SHA256_MANIFEST.json`; `README.txt`).

```
cd <this directory>
uv run --offline --no-project --python 3.13 --with numpy --with "torch==2.14.1" --with "filelock<=4.2.6" --with pytest \
  python -B router_balance_v1.py --out <NEW private dir> --workers 6      # out dir must not exist
uv run ... python -B -m pytest -p no:cacheprovider -q test_router_balance_v1.py
```

Tests (13): SCO-635 reproduction; wrapper bit-identical to the stock model; Zipf stream exponent / marginal / prev-token distribution;
analytic ceilings; identical capacity and top-k across variants; zero-init sends every position to expert 0; small-std keeps the argmax;
jitter is training-only and flag-controlled; z-loss variant scales only the z term; hash router is deterministic prev-token-only with no router gradient;
toy-training smoke for all variants; `pick_cheapest` ordering and all-seed rule; common-direction fraction is a fraction.
