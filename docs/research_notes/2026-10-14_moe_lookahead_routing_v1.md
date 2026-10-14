# Prefetchable MoE routing (moe_route_source) v1 — 2026-10-14

Labels: MEASURED = observed on Mac CPU in this session; ANALYTIC = arithmetic/state math; HYP = untested hypothesis.
No trained-model result exists yet; every quality statement is HYP until L120/L130 evals land.

## Problem
Experts stream over PI (~14 MB/s). With the router at the consuming layer, fetch starts after the router runs, so PI time serializes behind compute (principal note v2 section 3; Colibri principle 4 in USER_REQUIREMENTS.md). Prefetch is advisory; the TRUE selected expert always executes, so none of the options below can mispredict.

## Implemented (experiments/t64_quality/moe_lookahead.py + minimal hooks in t64cs_hybrid.py)
Config `moe_route_source`:
- `current` (default): no new parameters, forward unchanged. MEASURED: golden test (param count 239168, 36 state keys, logits sum/first values, aux) equals the pre-change code; `moe_telemetry=True` does not change outputs.
- `prev_token`: every MoE step's router reads token t-1's final (post final_norm, pre-head) hidden state. Position 0 uses a learned default hidden vector. Route is exact and known one full token of compute ahead. Works for top-1 and top-2; balance + z aux loss retained (from the final pass).
- `early_layer`: routers for all MoE steps read RMSNorm(x after step 0's attention + shared FFN) at token t (Pre-gated MoE style). Step 0's own experts get zero lead; later steps get the remaining compute as lead.

Training prev_token: h_{t-1} depends on routes at t-1, so one parallel pass is impossible. The model runs `moe_prev_passes` (default 3) fixed-point passes: pass 0 routes from the learned default, pass j from shift(H_{j-1}); only the last pass receives loss. `moe_route_detach=True` runs earlier passes under no_grad (cheap); False keeps the graph through the shifted hidden (memory x passes). ANALYTIC: after j passes positions < j equal true sequential inference exactly; for a 256-token sequence 3 passes are only approximately consistent with deployment (HYP: small quality loss; the mismatch is a confound in the L120-vs-L130 comparison, so also eval L120 at higher passes later). MEASURED (tiny model): passes = S reproduces prefix-by-prefix inference at every position; 2 passes does not.

## Causality tests (MEASURED, Mac CPU, all pass)
- prev_token, top-2, 3 passes: for every cut j, changing tokens >= j leaves logits at t < j and the routes of every router for positions <= j unchanged (route at t depends only on tokens <= t-1).
- early_layer, top-1 and top-2: same logits/route prefix invariance.
- Gradient reaches routers, learned default (prev_token), early_norm (early_layer); detach True/False both run.
- Validation rejects bad source, non-current without MoE, passes < 2.
Suite: test_moe_lookahead.py (11 tests) + existing test_t64cs_hybrid / test_queue_long_v2_append: 23 pass.

## Telemetry (`moe_telemetry=True`; `model.moe_telemetry` has per-step lists, `last_stats` scalars logged by the trainer)
Per routed step: expert-utilization entropy (normalized by log E), would-overflow fraction at the training capacity (ceil(1.5 n k / E)), consecutive-token reuse (selected expert is in token t-1's set at the same step). Bytes fetched/token (INT4, scale included) for an RDRAM cache of C = 0/1/2 expert slots per layer; the cache keeps the last floor(C/k) tokens' experts, so it is a lower-bound window model of LRU (hits could only be higher). Position 0 excluded. Works for `current` too, so L130 is the like-for-like control. MEASURED only at random init (reuse 0.55-0.77 on random data is an init artefact, not evidence).

## Queue: wave5_moe_lookahead.json (format = wave2; validated by q.append_jobs in the test)
Both: resident core (n_groups 1, phys 3, loops 4, d512, head_rank 128, shared FFN 1024, kv_share_loops), 16 experts/layer top-1, expert hidden 320, `moe_telemetry` on. Same 1B-token recipe and evals as every queued job (command comes from the runner).
- L120_rcsk_moe_prevtoken_early: `prev_token_early` (supersedes the 3-pass `prev_token` job; see below).
- L130_rcsk_moe_current: `current` (control for routing-lag cost; difference includes the 3-pass train/inference mismatch).

State math (ANALYTIC, from footprint_report): expert = 3 x 512 x 320 = 491,520 params = 247,680 B INT4 (slab >= 16 KiB). per_step routing: 12 routed steps x top-1 = 12 loads/token = 2.97 MB; plus factorized head 0.56 MB = 3.53 MB streamed/token. PI time at 14 MB/s = 212 ms experts (253 ms with head); bus-bound ceiling ~4 tok/s at 14 MB/s. Cart SDRAM 16.0 MB (3 physical layers x 16 experts = 48 experts = 11.9 MB, plus head and resident). Resident INT4 weights 3.59 MB; double buffer 0.5 MB. Params 35.7 M total.
Cache effect (ANALYTIC): bytes/token = 2.97 MB x (1 - reuse). With reuse r=0.5, ~1.5 MB (106 ms at 14 MB/s); the real r is the L120/L130 measurement to watch. HYP: prev_token may raise consecutive reuse because adjacent hidden states are similar, but nothing forces it; entropy/overflow will show whether routing collapses.

GPU fit (ANALYTIC; no measurement because the 4090 was busy: 9.75 / 24.6 GB used by the running queue job): 35.7M params x 16 B (fp32 + Adam) = 0.57 GB; activations at 64 x 256 tokens est. 6-8 GB, prev_token adds transient no_grad passes only (peak unchanged with detach=True). Fits 24 GB alone; queue is serial. Time cost: MEASURED CPU fwd+bwd 128 tokens x2: 3.0 s prev_token vs 1.5 s current (~2x; ANALYTIC 1.7x on GPU from 2 extra no_grad passes). Expect L120 to take ~1.7-2x L130 wall time.

## WRX80
ssh WRX80, repo T:\z-scratch\t64q1\repo at 952d26d, clean working tree. `git pull --ff-only` performed after the push (see report); then `runner --append-jobs experiments/t64_quality/wave5_moe_lookahead.json` is the remaining step. Job rows chain after the current last row.

## Open risks / next
1. If L120 loses badly to L130, test passes=5 / non-detach before concluding the lag itself costs quality.
2. early_layer is implemented and tested but not queued (step-0 experts still serialize); queue it only if prev_token loses.
3. Deploy side: the N64 runtime must implement the same default hidden vector at position 0 and the identical final_norm output as router input.

## prev_token_early (added later 2026-10-14)

`moe_route_source="prev_token_early"`: routers for ALL MoE steps at token t read token t-1's hidden state taken after step 0's attention + shared FFN (before any MoE layer), through `early_norm`, shifted by one position; position 0 uses the learned `default_h`. That state is route-independent, so training is ONE exact parallel pass (no fixed-point passes, no train/inference mismatch). MEASURED (tiny model, top-1 and top-2): single-pass logits equal prefix-by-prefix inference (atol 1e-5) at every position; changing tokens >= j leaves logits < j and routes at positions <= j unchanged; one `_forward_impl` call per forward; grads reach routers, `default_h`, `early_norm`. Default `current` behaviour, engram_v2 and depth tests unchanged (27 tests pass). Prefetch lead is ~one token of compute (step 0 no longer special). Quality vs L130 is HYP until evals land.
