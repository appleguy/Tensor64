Reviewer: GLM-5.3 Full (Colibri int4-g64, Mac Pro, merged build e9859d7d; reasoning effort high); W4 request 0898b3e (messages_sha256 17fb8070de2d3773e824549dcb8a107bbdac9ff073304b686e726ae67f08b890; same System+User text as Fable/Sol). Started 19:37 PDT 2026-10-19, done 23:28 PDT (13,864 s wall), 3,382 prompt + 10,507 completion tokens (2,987 visible), finish stop. Local inference, no paid spend. Verbatim copy of strategic-review/t64-jit-runs/w4-capacity-review-0898b3e-r3/request/answer.md (sha256 16d3a23880748079877908cfe65cb36e067dca9c107dea5c420dd0aafb282226); everything below this header is unedited.

## Q1 — Ranking by quality-gain per ms/token (300 w)

Ground truth anchors (all MEASURED): L257 shows FFN width buys NLL (−0.068) but not knowledge (MC600 −0.030); Engram row-scaling deltas are replicated but tiny (−0.017); MoE at 1.0B tokens lost to Engram by 0.25 NLL; CPU+RSP run serially with 169 ms of CPU stages hiding-able.

**Top 3:**
1. **(f) CPU+RSP concurrency.** MEASURED 169 ms CPU stages currently serialized behind 270 ms RSP wall. Overlap recovers up to ~170 ms (~38% of 447.5, DERIVED) at zero parameter cost, which can then buy loops/rows/width. Requires an OS/driver change, not training.
2. **(g) RSP kernel redesign.** 24% of vector-issue peak (MEASURED) leaves ~190 ms of pure GEMV headroom; even 40% sustained halves GEMV (211.8→~105, DERIVED). Enables (h) later.
3. **(d) Lookup memories.** The only family with a replicated *positive* MC600-relevant direction (rows 1x→1.5x, 3 seeds), and the cheapest in ms: C1 costs +7.6 ms (DERIVED 455.1−447.5) vs +74 to +91 ms for C2/C3/C4.

**Drop:**
- **(a) wider/deeper resident dense:** L257 is disqualifying evidence — MC600 went down and it doesn't fit RDRAM (9.32 MB, MEASURED).
- **(c) MoE:** 1.0B history (3.422 vs Engram 3.170) plus +88 ms (DERIVED) and RDRAM at the limit; nothing replicated suggests a win.
- **(e) INT2:** unquantified quality loss, kernel unmeasured, full retrain — highest variance bet.

**(b) C3** defers to (a)'s evidence pattern (params without compute per token); **(h)** speculative decode only becomes attractive after (g) batch-k exists.

## Q2 — Pre-registration (deltas vs L255: NLL 3.0917, MC600 .308)

| Cand. | Δms/tok (DERIVED) | ΔNLL point [80%] | ΔMC600 point [80%] |
|---|---|---|---|
| C1 4x rows | +7.6 | −0.012 [−0.025, +0.001] | +0.004 [−0.012, +0.022] |
| C1 12x rows | +7.6 | −0.017 [−0.032, −0.004] | +0.006 [−0.012, +0.026] |
| C2a MoE-8 | +87.9 | −0.005 [−0.060, +0.050] | 0.000 [−0.030, +0.030] |
| C2b MoE-32 | +91.2 | +0.010 [−0.050, +0.070] | −0.005 [−0.035, +0.025] |
| C3 ping-pong | +79.4 | −0.055 [−0.095, −0.020] | −0.010 [−0.040, +0.020] |
| C4 FFN 1344 | +74.4 | −0.034 [−0.052, −0.016] | −0.012 [−0.038, +0.012] |
| C5 6 loops | +197.2 | −0.015 [−0.035, +0.005] | 0.000 [−0.015, +0.015] |

Rationale (one line each): C1 extrapolates the MEASURED log-decay (−0.017/−0.018); C3 doubles core params (6.69→13.4M) vs L257's smaller add; C4 = half of L257's step; C2 from the 1.0B MoE history (MoE beat only the weak dense control); C5 from loop-reuse saturation.

**Proxy budget:** 650M first matches the 2.8B ordering for {C1, C4, C5} (dense-capacity and row-scaling terms transferable). C2/C3 ordering will **not** be reliable before 2.8B: MoE routing warm-up and ping-pong's doubled training cost are exactly the regimes where rank transfer is unvalidated.

## Q3 — Where capacity should go (250 w)

L257 is the decisive MEASURED datapoint: −0.068 NLL with MC600 −0.030 [−.060, +.002] and IF SFT essentially flat. Two live explanations: (i) FFN width at this scale models local statistics, not stored facts — knowledge capacity should go to lookup memory (Engram rows, per-layer embeddings) or depth; (ii) nothing at 11-16M dense params moves MC600 and the eval is data-bound (2.8B tokens), so the L257 delta is noise-adjacent. Note Engram's own replicated deltas (−0.017) are an order below L257's NLL gain, so neither family has yet demonstrated MC600 movement above noise (CI half-width ≈0.03).

**Discriminating experiment:** 650M-token twins, 3 seeds, equal GPU-hours: L257 vs L255+4x-Engram-rows, scored on MC600 + a free-form factual-recall set (not just acc_norm). 650M because MC600 CIs need seeds and the row-scaling term is cheap to train. Predictions: if (i) is right, the rows twin gains MC600 while L257 gains NLL only; if (ii) is right, both move MC600 by ≤0.01 and the correct next lever is data, not architecture. Either outcome retires one branch cleanly.

Implication meanwhile: do not spend RDRAM/SDRAM budget on FFN width (C4 ranks below C1 in expected MC600/ms) until this runs.

## Q4 — Kernel ceilings (pre-reg + 250 w)

Current: 120.7 MMAC/s (MEASURED), 24% of 500 MMAC/s issue peak. Limits today are unpack overhead + DMEM refill + serial CPU-RSP, not MAC issue.

Predicted best sustained rates (HYPOTHESIS, point + 80% interval):
- Per-row-scale symmetric INT4: **165 [135, 205] MMAC/s** — removes per-element dequant blend, keeps GEMV shape.
- Batch-4 GEMM: **260 [180, 330] MMAC/s** — amortizes each weight unpack over 4 activation columns; only pays off with multi-column workloads (prefill, speculative verify).
- INT2: **240 [150, 330] MMAC/s** — 2x weight density per DMEM word, but new unpack kernel + full INT2 QAT retrain.

Biggest single Pareto lever: **CPU+RSP concurrency** (0.169 s CPU stages, MEASURED) — a potential ~38% cut on every candidate with no training change; second is batch-k, which additionally unlocks speculative decoding. Requirements of training: none for concurrency; per-row-scale needs a QAT re-run (cheap, INT4 stays); batch-k needs none at training time but needs a draft/verify path; INT2 needs a full retrain and an unmeasured kernel — do it last.

## Q5 — Streaming, SDRAM split, MoE pre-reg (300 w)

**(a) Routing source:** previous-token routing (equivalently a hash of the last emitted token-ID). It is fully known before the layer's compute starts, so the PI fetch (~85 ms/layer, DERIVED 1.25 MB / 14.76 MB/s) hides under the ~149 ms/layer budget (DERIVED 447.5/3). Token-ID-hash-of-current is unknowable; early-layer routing gives only partial prefetch; at-layer routing would expose ~85 ms/layer and blow the 667 ms target when combined with candidate overheads.

**(b) SDRAM split (58.7 MB budget, ANALYTIC):** hold **Engram table at 1x rows (35.65 MB) + C2a experts (18.9 MB) = 54.55 MB**, ~4 MB margin. C2b's 75.5 MB experts cannot reside; putting the table on SD to host C2b forces Engram lookups onto 793 µs random reads and forfeits the proven 1.5x gain (−0.017, MEASURED replicated). Accept the +0.017 NLL cost of 1.5x→1x; do not buy expert count with table residency.

**(c) Pre-registration:** P(top-1 MoE + shared expert beats equal-active-MAC dense control at 2.8B) = **0.35 [0.20, 0.50]**. Basis: at 1.0B the only MoE win was vs the weak dense control (3.422 vs 3.460, MEASURED), both far behind Engram (3.170); routing at 8 heads / d512 with tiny expert batches is high-variance; L257 says extra non-lookup params don't move task metrics. I would not gate the roadmap on C2 winning.

## Q6 — SD card use (150 w)

Build **C1 at 4x rows only**; skip 12x and prompt-time banks. Costs: +7.6 ms/token (DERIVED) and 143 MB SD (fits 512 MB with ~3.5x headroom). Prompt-time staged banks fail on physics: staging 143 MB at 22.2 MB/s bulk = 6.4 s prompt latency (DERIVED), plus SD reads serialize behind PI DMA (MEASURED).

**Main failure mode of C1:** table undertraining — 285M table params (4x) vs 2.8B training tokens ≈ <10 tokens/param, so the replicated decay (−0.018 → −0.017) may flatten to ≈0 or reverse from hash collisions.

**Cheap test:** one 200M-token 3x-rows run; fit the per-row delta power law through the MEASURED 0.5x/1x/1.5x points plus this point. If the fitted 4x delta is <0.005 NLL, cancel the 2.8B run.

## Q7 — Two physical experiments (200 w)

1. **CPU+RSP concurrency on SOL5** (one firmware branch, dummy weights): MEASURED 169 ms CPU stages are the largest untested lever, and C2a/C2b are CPU-stages-bound in SIM (extrapolated term). Frozen prediction: total 447.5 → 320-380 ms; validates/invalidates the CPU overlap term for every candidate and decides whether C2a's 535 ms is real.
2. **One physical streamed ping-pong token (C3 skeleton):** the streamed-FFN fit was fitted only on 1.6/3.2/6.3 MB banks (MEASURED); C3 extrapolates to 7.11 MB/token plus slot-reuse. Frozen predictions to check: 66 ms exposed PI wait, RDRAM 6.82 MB, 526.9 ms.

Runner-up I'd skip: C4 FFN 1344 — the sim's dense-width terms are the best-calibrated (in-sample −0.08%) and L257's physical cousin is known; least decision value per GPU-hour. These two experiments instead attack the two *extrapolated* terms (overlap, streaming) that gate C2 and C3, and both are reusable for any future candidate.

## Q8 — What we're missing (200 w)

1. **Token budget, not architecture.** 2.8B tokens for 11.4M dense + 100.7M table params is ~25 tok/param — far below saturation; replicated deltas (−0.017) look like early-training noise. Cheap test: L255 at 650M and 1.4B (two runs, rank-transfer curve already planned); if MC600 and NLL both still falling steeply, data is the lever.
2. **Context length.** ctx 128 (MEASURED spec) is marginal for instruction following and any multi-turn use; IF SFT gains (+.025 prompt-strict) may be capped by it. Cheap test: 50M-token ctx-512 variant, prompt-strict IF eval.
3. **Component attribution in eval.** MC600 .308 vs chance .25 (MEASURED) barely separates candidates; we never ablate. Cheap test: at 50M, run L255 with Engram output zeroed at eval; if MC600 drops, lookups are the knowledge store and row-scaling deserves its C1 budget; if not, Engram is a regularizer and C1/12x is dead.

EOS hygiene (L257 .957) suggests post-training is also under-controlled, but it's per-model, not a family lever.