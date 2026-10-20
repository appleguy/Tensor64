# W5 X3/X4 MoE training fault: diagnosis (2026-10-20, Sonnet worker for t64-codesign)

Status: **fault NOT reproduced on CPU**; one real defect found (top-1 router gets no task-loss gradient); one lead (prev_token routing collapse under the X3-like config). Evidence labels: MEASURED (CPU repro), CODE-READ, HYPOTHESIS. Repro outputs: `/Volumes/NVM/Tensor64-Private/working/w5_moe_fault_v1/` (`repro.py`, logs, JSON curves). Everything is host CPU on byte-level docs text, not N64 and not the real corpus.

## What was measured
Repro: `repro.py VARIANT STEPS`, byte vocab 256, per_layer routing, top-1, 8 experts, WSD (15 warmup, 10% cooldown), peak lr 3e-3, AdamW wd 0.1 on decay group only, clip 1.0, aux coef 0.01. Dense control has FFN = shared+expert width.

| config | dense | current | prev_token (X3 path) | prev_token_early | prev_token passes=2 | prev_token no-detach |
|---|---|---|---|---|---|---|
| d128, 2L x3 loops, 150 steps, val NLL (MEASURED, `d128_150/`) | 3.000 | 2.967 | 3.068 | 3.032 | - | - |
| d256, 2L x3 loops, 1200 steps, val NLL (MEASURED, `d256_1200/`) | 1.945 | 2.093 | 2.086 | 2.069 | 2.072 | 2.019 |

- **No flat-loss plateau in any variant**; prev_token curves track current/early (train loss at step 1000: 2.27 / 2.31 / 2.30). Router entropy is 0.94-0.99 in the *healthy* runs too, so "entropy ~0.98, aux ~1.02" in the X3 log is **not diagnostic** of the fault.
- At this scale MoE with random-ish top-1 routing is no better than dense (dense best by 0.07-0.15 NLL). That matches the real controls (L120/L130 only beat dense L100 by 0.03 at 1B tokens).
- X3-like config (3 layers x 4 loops, engram_v2 on, CPU bf16 autocast, d256, `*_x3like.log`, stopped at step 100 for CPU budget): `current` recovers from the initial collapse (entropy 0.38 -> 0.86, drop 0.59 -> 0.18 by step 75) but **`prev_token` stays collapsed: entropy 0.35 -> 0.19-0.38, expert_drop_frac 0.55-0.72, consecutive reuse 0.7-0.8, aux 1.64-1.75** through step 100 (loss 3.33-3.81 vs dense 3.0-3.45 and current 3.28-3.56 at steps 75-100). Not run to completion and the three confounders (3x4 loops, engram, bf16) were not separated. This is a real lead but not a reproduction of the 6.5 plateau.

## Defects / risks (CODE-READ unless noted)
1. **Top-1 router receives no task-loss gradient (MEASURED).** `t64cs_hybrid.py:399` renormalises the top-k weights; for `top_k=1` the gate is exactly 1.0. CE-only router grad norm = 7.6e-11 (current) / 3.6e-11 (prev_token). Only aux (balance + 0.1 z, coef 0.01, `train_t64cs.py:818`) trains routers, and balance pushes toward uniform. X3/X4/L120/L130 all share this, so it cannot alone explain X3 vs L120, but it means routing is a fixed hash of the (prev) hidden state plus balance pressure, and experts cannot specialise via learned routing. Patch below.
2. **prev_token vs prev_token_early:** L120 (the "working" MoE prev-token result, 3.43) used `prev_token_early` (one exact parallel pass, route from step-0 resident state, `moe_lookahead.py:11-16`). X3/X4 use `prev_token`, the 3-pass detached Jacobi iteration (`t64cs_hybrid.py:436-448`, `moe_prev_passes=3`). Routes in the trained pass come from h_final of a *different-route* pass, final-norm output (large shared component) fed to a std-0.02 router; pass 0 routes every token to the same expert via `default_h`. The X3-like repro above shows this mode collapsing where `current` does not. There was never a working 8x512/`prev_token` precedent; the "MoE works" evidence does not cover this mode.
3. Capacity drops with bad balance (`StreamedExpertPool`, capacity 1.5x): dropped tokens get zero expert output, i.e. shared FFN of only 512 hidden (half of control). With collapse (drop 0.55-0.7) the model is effectively a half-width dense net plus noise. HYPOTHESIS that this explains loss far above control; still does not by itself explain 6.5.
4. Compute-match change: X3 halves the shared FFN (1024 -> 512) and relies on the expert for the rest; L120/L130 kept shared 1024. Any dropped/mis-routed token therefore costs half the FFN. Plausible amplifier of 3.
5. Not found as causes: expert init (`w_down` matches "down" -> 0.004 std, same as dense; `_init_weights` ok), param_groups (routers/experts in decayed group, lr_mult 1; `default_h` no decay), aux sign (balance minimised, correct), engram_v2 under 3 forwards (only `touched` bookkeeping buffers/stats), QAT (starts at 85% of steps, after the plateau), uncommitted trainer edits (diff has no MoE/aux/route lines).

## Ranked causes of the real 6.5 plateau (all HYPOTHESIS beyond what is marked)
1. `prev_token` 3-pass routing collapse/instability at real scale (d512, 131k-token batch, bf16 on CUDA) with half-width shared FFN: partial MEASURED support above (collapse in X3-like prev_token only). The Lead's logged entropy ~0.98 argues against permanent collapse, so this would be a transient or intermittent one; check `expert_drop_frac` and per-step entropy in X3's `progress.jsonl` (not available to me).
2. bf16 on CUDA affecting route flips/capacity in the iterated passes (untested on GPU; CPU bf16 was confounded).
3. LR 1e-3 instability specific to the expert bmm path (repro at 3e-3 on small d was fine, weak evidence against).
4. Item 1 (router without CE gradient) as an amplifier, not primary.

## Minimal fix (patch only; `t64cs_hybrid.py` not edited)
`docs/research_notes/2026-10-20_w5_moe_fault_top1_router_grad_v1.diff`: renormalise top-k gate weights only when `top_k > 1`, so the top-1 router gets the raw gate prob (Switch-style). Test `experiments/t64_quality/test_moe_top1_router_grad_v1.py`: **fails on current code** (2 failures), **passes with the patch** (`T64CS_HYBRID_PATH=<patched copy> PYTHONPATH=. python3 -m unittest experiments.t64_quality.test_moe_top1_router_grad_v1`). Caveat: this changes output scale (~1/E at init) and breaks bit-compatibility with L120/L130 checkpoints, so it needs a flag if those must keep loading.

## What a GPU re-run of X3 should change (recommended, 50M budget, ~381 steps each)
- Log `expert_drop_frac`, `moe_entropy_mean/min`, `loop_expert_reuse` every step window from the existing `last_stats`; the plateau should show drop_frac or entropy_min anomalies if cause 1 holds.
- A: X3 with `moe_route_source=prev_token_early` (the L120 mode); B: X3 with `current`; C: X3 + shared FFN 1024 / expert 512 (undo the compute-match halving); D: X3 + the top-1 patch; E: `capacity_factor` 4.0. If A/B recover to ~4.1 and X3 does not, the iterated `prev_token` path is the cause; if C recovers, the half-width shared FFN under drops is.
- Treat the earlier X3/X4 numbers as invalid for architecture ranking until one of these explains the plateau.
