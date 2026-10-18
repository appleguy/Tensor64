# Grade: GLM-5.3 Flash (WRX80 4090) on bounded prompt @402c235 (2026-10-18)

Source: `AI Agent Runtime/benchmarks/colibri-optimization-20261014/wrx80-owner/wrx-results-20261018/flash-402c235/answer.md`
Run: 1209 prompt / 5801 completion / 2043 final tokens, 71.5 min, decode 1.55 tok/s (vs Mac Full r1 0.47 tok/s, 3.5 h).
Comparison target: Full r1 (`2026-10-17_glm_full_bounded_r1_triage_v1.md`). Not a strict A/B (different engine/host).

| Criterion | Grade | Notes |
|---|---|---|
| Labels (MEASURED/DERIVED/HYPOTHESIS) | pass | Arithmetic verified: RDRAM headroom 372,791 B; 3.45 MB/token PI budget; 1.57 MB INT8 expert = 106 ms PI. |
| Falsifiable decisions with thresholds | pass | Q1 ranking (a)>(c)>(b) with probes; Q2 >=25% prompt-strict prediction (<15% falsifies); Q3 three thresholds. |
| No restating, within caps | pass | Tight. |
| Actionable next week | pass, one weaker spot | Q3's primary metric is MC600 (SE 0.018, insensitive at 1B); Full's held-out-loss threshold is better and is what we use. |

**Overall: useful, on par with Full r1, at ~3x lower wall time on a 4090.** Flash is more decisive on Q1(b) (rejects streamed
experts on arithmetic: one INT8 expert per loop x 4 loops = 424 ms > 234 ms headroom).

**New, actionable idea (accepted):** Q2's diagnosis that prompt-strict fails mostly on constraints that require echoing the
prompt (keywords, quotes, start/end phrases, repeat_prompt), which concise c96 SFT trains against. Cheap test: per-constraint-
family pass rates from existing IFEval-lite outputs of L96f / L98b / L99b (no GPU). If echo-type families are near 0 while
length/format families pass, weight the teacher constraint set toward echo families.

Rejected/unchanged: (b) streamed experts were already ranked last; Q3 metric 1 replaced by held-out loss (Full's 0.5% bar).
Caveat: the brief did not include Flash's (agy) measured 0% SD/PI overlap (~5.3 ms SD stall behind PI DMA); the (a) concurrency
probe remains the gating experiment (Flash agy is rerunning probes on the console now).
