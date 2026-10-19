# W5 co-design proxy specs v1: capacity candidates for the post-L256 GPU chain (2026-10-19, Co-design Lead)

Queue rows (append format, 16 jobs): `experiments/t64_quality/w5_codesign_proxy_ladder_v1.json`. IDs are `W5P_*`; the T64 Lead assigns
L-numbers and lanes (queue, lanes and admission are the T64 Lead's). Ladder per `2026-10-19_experiment_compute_audit_v1.md` §1:
50M tokens = broken-run screen, 200M = ranking; 650M only for arms that pass the 200M rule below.

## Recipe (matched to L255 except the one changed field)
L255 arch + train block from `queue_long_v2_append_wave27_l255_wsd.json` (data roots, mix, family exposure caps, policy exclusion,
seed, WSD with 10% cooldown, QAT from 85%). Scaled for proxy: steps = tokens / 131,072 (L255: 2.8B / 21,360) = 381 (50M) and 1,526
(200M); warmup 5% (min 20); one final checkpoint; val every 100 / 250 steps. Seed 1996 for every arm, plus X0 at seed 1997 at both
budgets (T64 Lead review 16:5x: the 0.006 seed spread was measured at 1B; proxies need their own noise floor). Train only; no
factual/IF jobs at proxy. Trainer composition: T64 Lead CPU smoke 16:5x passed for all 7 archs (fwd+bwd on QAT, finite loss, all
params get grads); total params X0 112.1M, X1 279.9M, X2 816.7M, X3 128.6M, X4 185.3M, X5 118.8M, X6 113.6M; X4 fwd+bwd ~7x X0 on
CPU (MoE arms slower); X2 GPU memory ~21 of 24 GB (T64 Lead runs a 20-step cuda:1 smoke).

## Arms
| Arm | One change vs L255 | Unique params (dense / table / experts) | N64 fit (SIM, W1 v2.1 9ce99fd, SOL5-calibrated, no held-out; Engram table on SD unless noted) | Trainer |
|---|---|---|---|---|
| X0 | none (matched control) | 11.4M / 100.7M / 0 | 455.1 [426, 484] ms, RDRAM 6.50 MB, table on SD (53 MB); as-is on SDRAM 447.5 ms but SC64 payload 59.5 MB > 58.7 MB budget | ready |
| X1 | Engram rows 4x, table on SD | 11.4M / 268M / 0 | 455.1 [426, 484] ms, RDRAM 6.50 MB, SD 143 MB | ready (rows field) |
| X2 | Engram rows 12x, table on SD | 11.4M / ~805M / 0 | 455.1 [426, 484] ms, RDRAM 6.50 MB, SD 428 MB | ready; GPU memory check |
| X3 | shared FFN 512 + MoE 8x512 top-1, prev_token route, per_layer | ~9.1M / 100.7M / 18.9M | 535.4 [489, 582] ms (CPU-stage bound), PI 1.25 MB/token; RDRAM 7.76 MB with a full next-token expert set (over by 0.16 MB) -> ~6.5 MB with the 3-slot reuse schedule (ANALYTIC, see note) | ready (smoke passed) |
| X4 | as X3 with 32 experts | ~9.1M / 100.7M / 75.5M | 538.7 [492, 585] ms; SC64 44.9 MB with the table on SD; RDRAM as X3 | ready (smoke passed) |
| X5 | ping-pong cores: n_groups 2, loops 2, core_resident False | ~18.1M / 100.7M / 0 | 526.9 [488, 566] ms, PI 7.11 MB/token (~91% PI busy), 66 ms exposed PI wait, RDRAM 6.82 MB (single core buffer) | ready (smoke passed) |
| X6 | FFN 1344 | ~12.9M / 100.7M / 0 | 521.9 [484, 560] ms, RDRAM 7.29 MB (SD table) / 7.57 MB (SDRAM table) | ready |

N64 fit notes. All arms are <= 667 ms/token (1.5 tok/s) at the SIM median and inside RDRAM except as noted. Source: exact arm
configs: `python3 codesign/tools/capacity_candidates_v1.py --candidates codesign/tools/w5_arms_candidates_v1.json --out-dir codesign/results/w5-arms-sim-v1` (private results dir).
MoE 3-slot schedule (ANALYTIC, not in the tool): keep one held expert per layer (3 slots); after layer l's last use in the final loop,
prefetch the next token's layer-l expert into that slot (window >= head + 2 passes ~ 100 ms vs ~28 ms per 0.42 MB expert at
14.76 MB/s). This removes the second expert set the tool charges, at the cost of routing the next token before its layer-l first use.
Every number is SIM; a held-out physical case per chosen family is W2.

## Pre-registered predictions (frozen in this commit; Co-design Lead priors, graded at 200M and, where run, 650M)
Fixed-set val_rescore_v1 general NLL delta vs X0 at the same token budget (negative = better), 80% interval:
- X1 Engram 4x: -0.010 [-0.025, +0.003] at 200M; larger at 650M (table gains grow with tokens).
- X2 Engram 12x: -0.008 [-0.030, +0.010] at 200M (rows too sparse to train at 200M; do not reject before 650M).
- X3 MoE 8 matched: -0.015 [-0.035, +0.005].
- X4 MoE 32 matched: -0.020 [-0.045, +0.005].
- X5 ping-pong: -0.035 [-0.060, -0.010].
- X6 FFN 1344: -0.012 [-0.025, 0.000].

## Advancement rule (pre-registered; amended before any run, T64 Lead review 16:5x)
Noise floor: s = |X0(s1996) - X0(s1997)| at each budget; an arm's delta counts only if |delta| > max(2s, 0.006).
50M is a broken-run screen only (diverged / NaN / >0.05 worse than X0); it never rejects an arm on quality.
At 200M: advance a non-table arm to 650M if its NLL delta vs X0 <= -0.010 and beyond the noise floor.
Table-scaling arms X1/X2 (4x/12x rows at the same tokens => 4-12x fewer updates per row): advance on 200M only, if
(a) delta(200M) <= +0.005, or (b) its 50M->200M NLL gain exceeds X0's 50M->200M gain by more than the noise floor (the arm is
catching up); never on the 50M delta.
At 650M: the best two arms plus X0 are candidates for a 2.8B finalist run, subject to the N64 SIM fit check (ms/token <= 667 for
1.5 tok/s or <= 1000 for 1.0 tok/s, RDRAM <= 7,597,480 B) recorded BEFORE launch. Arms that fail the fit check are not launched at 2.8B
regardless of quality.
