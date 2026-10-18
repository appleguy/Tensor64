# GLM-5.3 Full bounded r1: coordinator triage (2026-10-17)

Source: `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/strategic-review/full-bounded-r1/request/answer.md`
(bounded prompt `2026-10-17_glm_full_bounded_prompt_v1.md` @402c235; 1,209 in / 5,768 out tokens, 3h28m on Mac, 0.47 tok/s decode).

**Usefulness: high, clearly better than Flash R4.** Stayed in scope, labelled MEASURED/DERIVED/HYPOTHESIS, arithmetic checks out
(667 ms budget, 234 ms slack, 3.45 MB/token PI overlap budget, 512/34 = 15 INT4 rows/sector). Not a strict A/B with Flash R4 (different prompt).

## Accepted
- **Q1 ranking (a) two-tier Engram > (c) bank swaps > (b) streamed experts**, with the reason that (b)'s only measured precedent
  (+56-238 ms slab streaming) is negative. Add Full's cheapest probe for (b) to Luna D's SD/streaming probe list: a dummy
  1 MB/token continuous PI DMA on the *deployed* pipeline, kill (b) if Δ >= 56 ms. Its (a) probe (one 4 KiB SD read mid-token
  for 1,000 tokens, Δ < 20 ms and 0 FPGA errors) matches our P-A and is the gating experiment.
- **Q3 decision metrics** for the Engram capacity sweep: (1) held-out loss threshold >= 0.5% for 1.0x -> 1.5x rows and < 0.3% INT4
  vs INT8; (2) row-utilization / new-row hit rate from the host simulator; (3) tail-item factual accuracy (>= 2,000 items). Pursue the
  SD tail only if all three pass. Our first-pass evals (L240-L242) already show (1)-style evidence is the right next read: MC/FF
  differences are within CI, so val-NLL is pending.
- **Q2 falsifiable target** for the first 50M-token KD/constraint arm: prompt-strict 22-30%, instruction-strict 40-50%, MC >= 0.29,
  EOS >= 98%; < 15% => exposure ruled out, capacity/context binding. Recorded as the pre-registered prediction.
- **Context-collision check:** prompt + answer must fit 128 tokens; teacher answers capped ~70 tokens. Covered by diagnostic D3
  (Luna A item 5) plus the owner's "<= 128 tokens when asked" rule.

## Already in place / no action
- 40/40/20 single/two/three-constraint mix, verifier filtering, low-temperature teacher: same as the IF generator handoff.

## Caveats
- Full r1 ran with the indexer absent (dense fallback; DSA off) - quality effect unmeasured. Correction (Root, 2026-10-17):
  total sequence reached 6,977 tokens (1,209 prompt + 5,768 generated), so the >2,048-token sparse-reference equivalence gap
  applies to most of the generation; treat r1 as a dense-fallback answer, not a verified-DSA reference.
