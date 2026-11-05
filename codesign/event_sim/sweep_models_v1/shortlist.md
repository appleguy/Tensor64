# Shortlist for real training before Nov 30

Planning only: launch nothing. Recommended budget is **200,015,872 positions/seed (ANALYTIC plan)** with **seeds 1996 and 1997 (ANALYTIC paired plan)**, one leased RTX 4090, sequential runs. This is the historical CE/KD exposure used for a controlled first comparison; it is not a claim that this budget is sufficient. The prior measured Arch A rate was 29,443 positions/s (MEASURED); that rate implies about 1.89 GPU-hours/seed (ANALYTIC estimate) on that architecture. Other shapes are extrapolations and must be re-estimated after a fresh lease and runtime admission.

All displayed candidate BPB and tok/s are ANALYTIC (extrapolated), not quality claims. These picks are based on coverage and strict-tier ledger fit, not on uncalibrated absolute latency ranking. Use the same evaluation documents; retain plan-30d rev 5 as tokenizer of record, hash any vocabulary variant, and compare BPB per original UTF-8 byte.

| Pick | Row | Positions/seed (ANALYTIC plan) | Seeds (ANALYTIC paired plan) | BPB (ANALYTIC) | Tok/s (ANALYTIC) | RDRAM bytes (t64calc arithmetic) | Reason |
|---|---|---:|---|---:|---:|---:|---|
| Dense control | CH-009 | 200015872 | 1996, 1997 | 1.707009323 | 0.911720 | 4458960 | Clean dense control at the standard vocabulary/head point; establishes the shared-loop/MoE comparisons. |
| Shared-loop recurrence | CH-063 | 200015872 | 1996, 1997 | 1.688997513 | 0.396664 | 4753872 | Tests whether extra shared-loop depth buys useful quality at a similar parameter footprint; the predictor cannot resolve this effect. |
| A2 MoE reproduction | CH-153 | 200015872 | 1996, 1997 | 1.550825500 | 0.508022 | 5742032 | Closest architecture control to the measured A2 family and the best bridge to compare its measured 8K anchor with a matched 16K run. |
| Matched top-2 MoE | CH-135 | 200015872 | 1996, 1997 | 1.601457769 | 0.508180 | 5741008 | Keeps selected expert FFN width matched to A2 while changing expert count and top-k; isolates routing/coverage value. |
| Engram matched ablation | CH-154 | 200015872 | 1996, 1997 | 1.550825500 | 0.508022 | 5750224 | Pairs directly with the A2 MoE reproduction to measure Engram's quality contribution; the current fit cannot assign an Engram benefit. |

All five comparisons share seeds and positions; the single leased RTX 4090 runs them one at a time. There is no training launch in this work. At the prior measured baseline rate, ten seed runs project to about 18.9 GPU-hours (ANALYTIC estimate), before architecture-specific throughput changes. G3-A/B/C remain fixed rows in the sweep and retain SCO-885 as their write-up owner.
