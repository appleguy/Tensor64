Reviewer: Fable 5 (one scoped run; owner selector 15:3x 10-19); prompt sha256 93654fa2d57ca08f9c000dc83a4afa5bd781c6c1e8d48da26189b2b42432ae16 (System+User verbatim plus a 3-line blind-reviewer preamble). Returned 2026-10-19 ~17:10 PDT; 67,098 subagent tokens, 0 tool uses, 465.6 s. The Agent call requested isolation "remote" but ran in a local locked worktree (Tensor64-claude-agent-a97681f9c2116104b-20261019). Answer below is verbatim, ungraded.

## Q1 — Ranking by quality per ms at 1.0 tok/s

Headroom: 1000 − 455.1 = 545 ms/token (DERIVED). Streamed weights cost 56.7/1.59 ≈ 36 ms/MB (DERIVED); PI hides 14.76 MB/token at 1000 ms (DERIVED); so the headroom buys ≈14 MB ≈ 28M extra INT4 params/token (DERIVED). That frames the ranking: time is not binding, capacity is.

**Top 3**
1. **(d) Lookup memories.** ≈0 ms (SD lookups +6.5–7.6 ms, MEASURED-PHYS), replicated monotone gains (−0.018, −0.017, MEASURED-GPU), and the only family with a large effect in your history (Engram vs none ≈ −0.29 at 1B, MEASURED-GPU, unmatched). Low ceiling (≈−0.05 more, HYPOTHESIS) but free, so first.
2. **(b) Streamed core groups.** The only lever that converts the 545 ms into unique dense parameters (C3: +6.7M for +72 ms, SIM; scales toward the 14 MB/token PI limit). Loop-shared parameters are your weakest measured capacity (dense 8-loop was the worst 1B run, 3.460, not compute-matched), so unsharing should beat C4/C5 per ms.
3. **(c) Top-1 MoE + shared expert.** Best parameters per PI byte (19–75M for 1.25 MB/token, SIM), fetch hidden behind a full token (Q5). Third because evidence at d512 is thin (+0.012 prev-token penalty, 1B only) and 512-wide experts reused across 4 loops may not specialise.

**Enablers, not quality:** (f) CPU+RSP overlap returns up to 169 ms (MEASURED-PHYS) and cuts the 2.2x streaming multiplier, which multiplies (b)/(c) — do it. (g) kernel redesign returns ms only (50% of peak ⇒ GEMV 211.8 → ~102 ms, DERIVED); worth it only once (b) is PI-bound.

**Drop**
- (a) Resident dense: RDRAM caps it at +1.5M params (C4) or +190 ms for zero params (C5); L257 shows width buys NLL, not MC.
- (e) INT2: at 11M params the QAT penalty likely exceeds the gain from doubled residency (HYPOTHESIS; BitNet b1.58, Ma et al. 2024, matches FP16 only at ≥700M). Gate on a 650M QAT test before further kernel work.
- (h) Speculative decoding: zero quality, and you are not latency-bound. Keep only as a prefill fix (Q4).

## Q2 — Pre-registration (vs L255, 2.8B tokens, matched data)

| Candidate | Δ val NLL point [80%] | Δ MC600 acc_norm point [80%] | Basis |
|---|---|---|---|
| C1 4x rows (SD) | −0.028 [−0.045, −0.012] | +0.005 [−0.020, +0.030] | ≈−0.02/doubling × 1.42 doublings (DERIVED from −0.018, −0.017) |
| C1 12x rows (SD) | −0.045 [−0.075, −0.015] | +0.008 [−0.020, +0.035] | 3 doublings, diminishing as collisions vanish (HYPOTHESIS) |
| C2a MoE 8×512 + shared 512 | −0.020 [−0.050, +0.015] | +0.005 [−0.025, +0.030] | MoE −0.038 vs dense at 1B, minus +0.012 prev-token, smaller experts (HYPOTHESIS) |
| C2b MoE 32×512 + shared 512 | −0.028 [−0.065, +0.015] | +0.005 [−0.025, +0.030] | 2.8B/32 = 88M tokens/expert (DERIVED) thins routing |
| C3 ping-pong 2×2 | −0.045 [−0.075, −0.015] | +0.010 [−0.020, +0.035] | +6.7M unshared params at equal compute; L257 got −0.068 for +4.7M FFN-only (MEASURED-GPU) |
| C4 FFN 1344 | −0.025 [−0.040, −0.010] | −0.005 [−0.030, +0.020] | log2(1344/1024) = 0.39 of L257's doubling (DERIVED) |
| C5 6 loops | −0.020 [−0.045, +0.005] | +0.005 [−0.020, +0.030] | looped compute, weakest form in history |
| Predicted 2.8B NLL order | C3 ≈ C1-12x > C1-4x ≈ C2b > C4 ≈ C2a ≈ C5 | all MC deltas inside ±0.03 noise (SE 0.019, DERIVED) | |
| Proxy where C1–C5 order first matches 2.8B | **650M** (p ≈ 0.45); 200M p ≈ 0.20; 50M p ≈ 0.05 | C1/C2 are systematically underrated below 650M because table/expert coverage grows with tokens seen (HYPOTHESIS) | |

## Q3 — L257 (250 words)

MC600 SE = √(.308×.692/600) = 0.019 (DERIVED): −0.030 is 1.6 SE and the paired interval includes zero, while −0.068 NLL is 11× the seed spread (DERIVED). So doubling width improved distributional fit without improving answer discrimination, and MC600 cannot separate "no effect" from "small harm". Two explanations remain: (A) at 11M params, width buys fluency/frequent-token fit, while factual discrimination is limited elsewhere (16% facts data, 8192 vocab, ctx 128); then extra capacity should be content-addressed (Engram rows, experts) rather than dense FFN, with depth/loops reserved for IF, which did respond (+.025 prompt-strict). (B) the gain is uniform and MC600 is noise; then dense width is fine and the instrument must change. Either way, do not spend the last RDRAM on C4 on NLL evidence alone.

Discriminating experiment (no training): re-score the existing L255 and L257 checkpoints with stratified NLL — (i) answer-span tokens of a ≥5k-item factual cloze set, (ii) their non-answer tokens, (iii) general val — each ≥50k tokens so SE < 0.005 (HYPOTHESIS on variance). If L257's gain sits in (ii)/(iii) with ≤−0.01 in (i), (A) holds: route capacity to C1/C2/C3 and drop C4. If the gain is uniform, (B) holds: keep dense width in play and replace MC600 with the cloze metric as the ranking criterion for Q2.

## Q4 — RSP kernel (pre-registration + 250 words)

Pre-registration (sustained INT4-weight MMAC/s; vector-issue peak 500):
- Per-row-scale symmetric INT4: **150 [128, 185]** (30% of peak).
- Batch-4 GEMM: **320 [240, 400]** counting all four columns (one column's time ≈ 1.5× today's GEMV for 4× the work, DERIVED).
- INT2: **125 [95, 160]** (≈1.0× INT4).

Reasoning: at 24% of peak the kernel is bound by nibble unpack and SP-DMA weight traffic into 4 KB DMEM, not by MAC issue (HYPOTHESIS). Per-row scale only removes the per-group scale/zero ops from the inner loop, so ≤+50%. Batch-4 amortises unpack and weight DMA 4× and is bounded by DMEM tiling and accumulator spills. INT2 needs more extraction ops per weight than nibbles; halved DMA bytes roughly cancel. INT2 is a bytes lever, not a speed lever.

Lever that moves the frontier most: **INT2, conditional on QAT**, because capacity, not time, is binding (545 ms spare, DERIVED). INT2 on L257's 11.4M block params saves 2.85 MB RDRAM (DERIVED), more than its 1.4–1.7 MB excess (DERIVED), so FFN 2048 would fit; and it halves PI bytes per streamed parameter, doubling what (b)/(c) get per ms. Training requirement: INT2/ternary QAT from scratch (not PTQ), per-row scales, head kept INT4, and a 650M-token penalty test — reject if >0.03 NLL vs INT4 (HYPOTHESIS: at 11M the penalty is 0.03–0.08). If INT2 fails, batch-4 is the fallback and needs no training if the Engram 2/3-gram tables serve as the drafter (verify ≤3 drafted tokens per pass); an MTP head (Gloeckle et al. 2024) raises acceptance but needs training. Batch-4's clear win is prefill: a 128-token prompt at GEMV rate is 128 × 440 ≈ 56 s (DERIVED; HYPOTHESIS that prefill uses the decode path), which batch-4 cuts ≈2.7× on the GEMV share.

## Q5 — Streaming and SDRAM (300 words)

**(a) Routing: at-layer routing of the previous token.** Block k's router reads token t's hidden state at block k (last loop) and fetches token t+1's expert during the rest of token t. Window ≈ one token (~450 ms) ≫ 3 experts × 28.5 ms = 85 ms (DERIVED from 0.42 MB / 14.76 MB/s); measured penalty +0.012 NLL (MEASURED-GPU, 1B). Reject token-ID hash: no hidden-state information, equivalent to a larger embedding, which Engram already is. Reject early-layer (same-token block-1 hidden): the first expert is needed ~20 ms after the route (pass ≈ 439.8/12 = 36.7 ms, DERIVED) vs a 28.5 ms fetch, plus SD reads that serialize with PI. Reject at-layer: 85 ms exposed per token. Fallback if the previous-token penalty grows at 2.8B: two-token lag.

**(b) SDRAM split: Engram rows entirely on SD** (7.6 ms/token, MEASURED-PHYS, zero PI); the ~58.7 MB SDRAM goes to PI-streamed weights that cannot tolerate SD latency: 6.1 MB dense copy + up to 37.8 MB experts (C2b) + 3.5 MB second core group (C3) + ≥8 MB staging/double buffers = 55.4 MB, 3.3 MB spare (DERIVED). Keeping a 1x table (35.65 MB) in SDRAM saves 7.6 ms but leaves ~17 MB, i.e. C2a-sized experts only; bad trade. Schedule the 8 SD reads at embedding time before expert DMAs start, because SD and PI DMA serialize (MEASURED-PHYS).

**(c) Probability** top-1 + shared beats the equal-active-MAC dense control on val NLL at 2.8B: **C2a 0.70, C2b 0.65**; beats on MC600 beyond noise: 0.5. For: your 16-expert top-1 beat a higher-compute dense (8 loops) by 0.038 at 1B (MEASURED-GPU); MoE > dense at equal active params is robust (Fedus et al. 2022; Dai et al. 2024). Against: 512-wide experts reused across loops, prev-token routing, and only 88M tokens per expert at 32 (DERIVED).

## Q6 — 512 MB SD (150 words)

Build **C1 (per-token Engram rows on SD)**: the only SD use with a measured cost (+6.5–7.6 ms, MEASURED-PHYS), zero PI load and a replicated gain. Reject prompt-time topic banks: a 10 MB bank costs 0.45 s to stage (DERIVED at 22.2 MB/s), needs a topic selector and a training recipe that teaches bank switching; nothing in the brief supports it. Main failure mode of C1: tail latency — p50 793 µs says nothing about p99.9 (card garbage collection can stall tens of ms, HYPOTHESIS), and SD reads serialize with PI DMA once C2/C3 streaming is added, so a stall lands on the critical path. Cheap test: 100k random 512 B reads on the console, with and without concurrent 7 MB/token PI streaming, logging p99/p99.9/max; accept if 8 × p99.9 < 30 ms. Quality side: histogram row visits of 4x/12x hashing over the corpus (CPU minutes) to see whether gains saturate.

## Q7 — Two frozen-prediction physical experiments (200 words)

1. **C2a synthetic execution plan on the console** (random INT4 experts, no training): previous-token prefetch of three 0.42 MB experts with slot reuse, 8 SD Engram reads per token; frozen prediction 535.4 [489, 582] ms, 6.5 MB RDRAM. It tests all three extrapolated simulator terms at once (MoE, SD lookup + PI contention, slot reuse). C2, C3 and C4 sit within 17 ms of each other (522–539 ms, SIM), so a 10% miss on CPU stages reorders them, and a slot-reuse failure means C2 does not fit at all.
2. **C3 ping-pong with Engram on SD** (7.11 MB/token, frozen 526.9 [488, 566], 66 ms exposed wait): the largest PI load, 12% beyond the fitted bank range (DERIVED), and the first physical test of the exposed-wait model and of SD/PI serialization under continuous streaming. If the exposed wait is ≥2× predicted, (b) loses to (c) in Q1 and the combined 8.4 MB/token design is dead.

Low value: C5 (held-out FFN 1536/6-loop shape already within +2.9%), C4 (RDRAM model within 32 B on held-out; 0.31 MB margin, DERIVED), C1 (already measured).

## Q8 — What is most likely missing (200 words)

1. **Data diet.** 78% general web-style English is the wrong diet for 11M params; simplified, high-density English (TinyStories, Eldan & Li 2023; Gunasekar et al. 2023) gives far more coherent generation and better IF at 10–100M. Test: 200M proxy with 40% of general swapped for synthetic simple-English QA/dialogue, same SFT; accept if prompt-strict +0.03 and clean-EOS ≥ .98 (the .957 failure is format data, not capacity, HYPOTHESIS).
2. **Teacher distillation.** No KD appears in the recipe; at this scale top-k logit KD from a ~0.5–1B English teacher is usually worth more than any single row of the Q2 table (HYPOTHESIS, 0.05–0.10 NLL-equivalent). Test: 650M run with KD vs L255-650M; accept if ΔNLL < −0.04 and the cloze metric moves.
3. **Instrument.** MC600 cannot resolve the deltas you are deciding on (SE 0.019, DERIVED). Build a ≥5k-item answer-span cloze NLL set and a ≥1k-item IF set. Test: metric seed spread over L255's three seeds must be < 1/3 of the L257 delta before any candidate is ranked on it.
