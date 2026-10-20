# W6 owning-Lead prior (t64-codesign), frozen with the prompt, never shown to panelists

All ANALYTIC from the MEASURED-PHYS facts in `prompt.txt`; scored with the panel against the P1-P6 console runs.
Point [80%] ms/token, same-build CTRL.

| Plan | Prior | Reasoning (one line) |
|---|---|---|
| CTRL | 432 [425, 445] | three recent builds 430.3-442.4 |
| P1 | CTRL - 18 [-28, -6] | 24.2 ms of RSP dots hide under 50.3 ms CPU softmax per head; minus pipeline fill (~1/8 per pass, ~3 ms), ~14 extra commands/pass x 12 passes (~3 ms), per-query-head KV re-DMA (~5 ms RSP, hidden) |
| P2 | CTRL - 33 [-48, -15] | gate/up GEMV ~104 ms (49% of body MACs) covers SwiGLU ~40 + gate/up epilogues ~10 ms; last chunk exposed (1/4); 6 extra commands/pass; chunk outputs need cache invalidation |
| P3 | CTRL + 4 [-6, +20] | 1/32 of 25.6M MACs at 3.6 MMAC/s = 222 ms CPU vs 31/32 at 120.7 = 205 ms RSP: CPU becomes the per-GEMV critical path; optimum share ~2.9% saves only ~6 ms |
| P5 | 470 [462, 485] | RING PI busy ~460 of 492.4 ms; chaining removes the idle gap after a DMA completes mid-pass; residual idle only when no slot is free |
| P6 | CTRL - 51 [-75, -25] | P1 + P2 savings roughly additive (different pass phases) |

P4 (% of rate alone): R with Cm 97 [92, 100]; R with P 99.5 [98, 100]; R with Cm+P 96 [90, 100]; Cm with R 85 [70, 97];
Cm with R+P 82 [65, 95]; P with R+Cm 99 [97, 100]. Reasoning: RSP GEMV is compute-bound (~60 MB/s of weight DMA); measured
uncached CPU + SP DMA serialize, so the CPU's line fills pay for SP DMA bursts more than the reverse; PI is near-immune (x1.003).

Lower bound for CTRL with full overlap: RSP 270 ms + the CPU chain that no schedule can hide (norm + quantization before each GEMV,
RoPE, query quantization, finalize, last-chunk epilogues; roughly 50-60 ms) = ~320-330 ms; expected buildable ~380 ms (P6).
