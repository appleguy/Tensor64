# W6 answer G

# Q1 — Family ranking by quality-per-ms at 1.0 tok/s (~1000 ms/token budget)

Full order: **c > a > b > d > g > f > e > h.**

**Top 3:**

1. **(c) Top-1 streamed MoE + shared expert.** Only family with direct evidence of beating dense at matched scale (MoE 3.422 vs dense 3.460, 1B tokens), and the streaming cost is bounded and measured: top-1/8 with shared 512 ran 523.5 ms vs same-build CTRL 442.4 (+~80 ms) for 8× expert capacity — the largest unique params per added millisecond of any family, and it feeds the 1000-ms budget directly (SIM pick 482.7 ms).
2. **(a) Wider/deeper resident dense.** The cleanest quality lever on the board: L257 shows FFN width buys −0.068 NLL; C4 is already measured at +65 ms/token (495.4 vs 430.3) and fits. Low risk, immediate product gain.
3. **(b) Streamed core groups.** RING proved the mechanism (492.4 vs 430.3, only 51.6 ms exposed PI wait) for 2× core params. Slightly below (c) only because there is no quality datapoint for trading looped passes against distinct groups (L258 pending).

**Keep, not top:** (d) Engram rows — replicated gains are small (−0.017 to −0.018 NLL) and the SD table already runs near parity (440.1); (g) RSP kernel redesign — only 0.084 of 0.518 cycles/MAC unattributed, ≤~30 ms/token, an optimization not a lever.

**Drop:**
- **(e) INT2/ternary:** measured INT2 unpack is *slower* than INT4 and quality strictly worse — negative on both axes.
- **(f) CPU+RSP concurrent GEMV:** arithmetic is 33× unfavorable (P3: 1/32 of body rows = 0.8M MACs at 3.6 MMAC/s ≈ 222 ms CPU vs 6.6 ms RSP saved).
- **(h) Speculative verify:** buys latency, not quality-per-ms at a fixed decode budget, and its enabling batched-GEMV rate is unmeasured.

# Q2 — Pre-registration: C1–C5 vs L255 at 2.8B tokens

| Candidate | Δ val NLL (80% CI) | Δ MC600 acc_norm (80% CI) |
|---|---|---|
| C1 Engram 4× rows (SD) | −0.020 [−0.045, +0.005] | +0.008 [−0.006, +0.022] |
| C1 Engram 12× rows (SD) | −0.028 [−0.060, +0.005] | +0.010 [−0.005, +0.025] |
| C2a top-1/8 experts | −0.030 [−0.065, +0.005] | +0.012 [−0.008, +0.032] |
| C2b top-1/32 experts | −0.040 [−0.080, +0.005] | +0.015 [−0.010, +0.038] |
| C3 ping-pong cores | −0.040 [−0.080, +0.000] | +0.015 [−0.005, +0.035] |
| C4 FFN 1344 | −0.025 [−0.045, −0.005] | +0.008 [−0.008, +0.022] |
| C5 L258 (6 loops) | −0.010 [−0.030, +0.010] | +0.005 [−0.010, +0.018] |

Basis: per-doubling Engram gain −0.018 (replicated, decaying); MoE-vs-dense gap −0.038 at 1B scaled to compute-matched; C3 anchored on L257's param-gain slope (−0.068 at 1.6× FFN params) discounted for loop-sharing risk; C4 interpolated from L257; C5 small positive (more compute, no new params) with symmetric risk since looping returns are unknown.

**Ranking-match budget: 200M tokens.** Capacity effects (C2/C3 vs C4/C5 ordering) compress at 50M; by 200M the data-hungry candidates (C1, C2) pull ahead of the pure-compute candidate (C5) in the same order as 2.8B.

# Q3 — CPU/RSP overlap schedule

**Answer: yes, but ~60 ms/token, not the full 168.8 ms.**

**Schedule.** The overlap opportunity is the RSP GEMV windows (211.8 ms/token), and the only mechanism that opens them is P2-style chunking: split gate/up into 4×256-row chunks; while the RSP computes chunk k+1, the CPU runs chunk k's dequant epilogue, SwiGLU, and the fused quantization of the (k+1)-st chunk's input. Per pass that hides ~1.4 ms epilogue + ~2–3 ms SwiGLU/quant under ~10.5 ms of RSP gate/up GEMV. Feed the down GEMV directly from integer staging as in the 638.8 ms experiment — but *without* that experiment's mistakes (its loss came from RSP softmax/RMSNorm, both measured slower on RSP: 93.7 vs 50.3 and 40.0 vs 21.8).

**What the CPU does during RSP GEMVs:** epilogues, SwiGLU, residual adds, norm+quant of the next GEMV's input, RoPE, query quantization (~115 ms/token total, of which ~85–95 is genuinely hideable). P1 adds little: RSP only offers 24.2 ms of key/value-dot time against 50.3 ms of softmax, and per-head tiles run at 28–29 MMAC/s.

**Limits:** (i) dependency chain — softmax and the pre-down-GEMV quantization have no RSP work to hide behind (~45 ms exposed); (ii) per-command sync, ~20 µs × ~48 chunk commands ≈ 1 ms; (iii) RDRAM contention — P4 measures it, but RSP GEMV at ~60 MB/s weight traffic (DERIVED from 120.7 MMAC/s × 0.5 B/MAC) should tolerate the CPU; (iv) cache maintenance on streamed builds (5.34 ms/MB/pass) is CPU time that competes with hidden work.

**Lower bound ≈ 320 ms/token** (RSP 270.4 serial on one RSP, plus ~26 ms softmax excess and 18.9 ms down-quant that cannot hide, plus sync). **Expected ≈ 390 ms/token [370, 410]** for P6.

# Q4 — "Keep RDRAM and PI ~always running?"

**PI: mostly yes.** PI is nearly free co-resident: ×1.003 during RSP GEMV, ×1.003 with CPU scalar GEMV, no per-transfer setup cost. Wrong condition: when there are no useful bytes left to move. The PI-only floor for RING is 460 ms of a ~500 ms budget — if exposed PI wait reaches ~0 (P5), idle PI is unavoidable, and the correct response is to buy quality with more streamed bytes (C2/C3), not to manufacture traffic.

**RDRAM: no as a principle.** RDRAM is a contended, arbitrated resource, not a keep-warm asset. The data contradict blanket utilization: CPU uncached streaming and SP DMA fully serialize; CPU cold streaming during PI costs +3.3–3.8%; and cache maintenance (5.34 ms/MB/pass) means aggressive prefetch can *add* RDRAM work that lands on the critical path. Keep RDRAM saturated only when (i) the consumers hit different dies (SP×PI: ×1.04–1.06) or the RSP is in its compute-bound GEMV phase (×1.00 during PI), and (ii) the added traffic is not paid back by saved latency. It is wrong when the next unit of RDRAM work is dependency-serial (a ~20 µs submit-and-wait for a 32×64 tile that runs at 28–29 MMAC/s) or triggers cache maintenance that exceeds the prefetch benefit — in those cases an idle RDRAM beat is cheaper than the work.

# Q5 — Pre-registration

| Probe | Median ms/token (80% CI) |
|---|---|
| CTRL | 439.8 [433, 446] |
| P1 | 434 [423, 446] |
| P2 | 396 [383, 409] |
| P3 | 655 [615, 700] |
| P5 | 462 [452, 475] |
| P6 | 389 [373, 405] |

P1 rationale: RSP offers only 24.2 ms of dot time vs 50.3 ms softmax, small per-head tiles run at 28–29 MMAC/s, and 16 extra commands × ~20 µs × 12 passes — small net gain, possibly none. P2: hide ~16.8 epilogue + most of SwiGLU under gate/up chunks (~45–50 ms). P3: RSP saves 6.6 ms; CPU adds 0.8M MACs × 12... 25.6M/32 = 0.8M MACs at 3.6 MMAC/s ≈ 222 ms/token. P5: recovers most of RING's 51.6 ms exposed wait.

| P4 pair | Rate retained (% of alone, 80% CI) |
|---|---|
| R with Cm | 95% [87, 100] |
| R with P | 100% [98, 102] (cf. measured ×1.00) |
| R with Cm+P | 94% [84, 100] |
| Cm with R | 86% [72, 98] |
| Cm with R+P | 80% [64, 95] |
| P with R+Cm | 99% [92, 102] |

# Q6 — Which capacity pick benefits most

The **MoE pick in the 1000-ms budget (C2, 32-expert variant, SIM 482.7 ms)**. It has the most RSP GEMV time per token — shared + routed expert GEMVs across all 12 passes — and therefore the most CPU epilogue/SwiGLU time to hide under P2-style chunking; its ~80 ms overhead over CTRL is the same structure P6 attacks, so ~40–60 ms of it is recoverable, pulling the MoE comfortably under budget at higher capacity than any resident alternative. Streamed-cores (C3, 687.2 ms pick) gains less because its critical path is PI floor time (6.79 MB/token ≈ 460 ms), which no CPU overlap shortens.

Spend the ~50 ms on **more routed expert capacity** — top-2-of-8 routing or wider expert FFNs streamed over PI — not on the resident FFN or the head: MoE capacity showed the cleanest quality signal (3.422 vs 3.460 at 1B), while rank-128 head compression is measured harmful (+0.10 NLL) and Engram row scaling is in diminishing returns.

# Q7 — Missing probe

**Batched-activation GEMV on the RSP: run the INT4 GEMV with k = 1, 2, 4 activation columns through the same weight unpack.** This settles the one number every other roadmap item depends on but nothing in P1–P6 measures: **batch-4 GEMV throughput in MMAC/s**, i.e., whether verifying 4 tokens costs ~1 GEMV-pass or ~4. The brief already says each extra activation column adds ~160 MMAC/s of *potential* (129.4 → ~450 at k=2 before hitting the 500 MMAC/s issue peak); the physical probe would confirm how much of that survives the unpack bottleneck at 0.19 RSP cycles/MAC and whether RDRAM weight traffic (reused across columns) stays off the critical path. It is the decisive feasibility number for (h): if batch-4 runs ≥3× single-token rate, speculative decoding becomes nearly free quality-preserving latency; if it runs ≤2×, drop (h) permanently.
