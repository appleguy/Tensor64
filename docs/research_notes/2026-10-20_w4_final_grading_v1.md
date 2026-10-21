# W4 capacity review: final grading of all four reviewers (2026-10-20)

t64-codesign, 18:5x PDT 2026-10-20. Supersedes the interim Fable + Sol grading (`2026-10-19_w4_fable_vs_sol_interim_grading_v1.md`,
ledger 2026-10-19 19:40). Closes the charter evidence item "blind reviews merged and graded in the ledger" for W4.

**Reviewers** (same System+User text, request 0898b3e, frozen before every measurement used here):

| Reviewer | Answer (verbatim) | Cost |
|---|---|---|
| Fable 5 (one scoped paid run, owner 15:3x 10-19) | `2026-10-19_w4_review_fable_v1.md` | 67,098 subagent tokens, 465.6 s (the one authorized paid run) |
| Sol 6.1 xhigh (Codex) | `2026-10-19_w4_review_sol_v1.md` | Codex subscription; tokens not recorded |
| GLM-5.3 Full (Mac Pro, Colibri) | `2026-10-19_w4_review_glm_full_v1.md` | local, 0 spend; 3.85 h wall of the Mac at full model memory; 10,507 completion tokens |
| GLM-5.3 Flash (WRX80 3090) | `2026-10-19_w4_review_glm_flash_v1.md` | local, 0 spend; 67 min wall; 8,205 completion tokens |

**Method.** Numeric forecasts: transcribed into `2026-10-19_w4_reviewer_predictions_v1.json` (GLM rows added today from the
verbatim copies), scored by `codesign/tools/score_w4_predictions_v1.py` against `2026-10-20_w4_measured_evidence_v1.json` (rules R1-R7
in the script docstring, fixed before its first run; tests `codesign/tools/test_score_w4_predictions_v1.py`). Categorical claims: graded
below with the evidence path and label. No measurement -> PENDING. Neither GLM run nor Fable/Sol could see any of the measurements.

## 1. Merged table (claims -> verdict -> evidence)

| Q | Claim | Fable | Sol | GLM Full | GLM Flash | Evidence (label) |
|---|---|---|---|---|---|---|
| Q1 | (d) lookup memories near the top | #1 | #1 | #3 | #3 | Per-token SD cost CONFIRMED small: 8 reads = +7.1 ms alone, +9.7/+9.8 ms under MoE / ping-pong streaming; Engram-on-SD SIM residual -1.5% (MEASURED-PHYS: SD tail note, score_v23/score_b24, ROM A 166f4ec). Quality gain: PENDING (cloud ladder C1 12x at 650M) |
| Q1 | (b) streamed cores | #2 | #2 | not top 3 | DROP ("worst per-MAC rate") | Briefed 2x3x2 schedule costs +414 ms with SD (853.2 ms; 399 ms exposed PI wait) (MEASURED-PHYS b24): cost was far above every forecast. A different 3-group ring schedule runs 492.4 ms (MEASURED-PHYS x5 v3), so the family is feasible. Quality: PENDING (ladder C3) |
| Q1 | (c) MoE | #3 | #6 | DROP (+88 ms, CPU-bound) | DROP (CPU-bound at 535 ms) | Slot-resident MoE costs +29 / +35 / +39 ms over control, not +82-91 (MEASURED-PHYS score_v23): the GLMs' cost reason is CONTRADICTED. Quality: PENDING (ladder C2) |
| Q1 | (f) CPU+RSP concurrency | enabler, "up to 169 ms" | #7: defer until a row-partition probe nets a gain | #1 lever, ~170 ms | #2, 60-120 ms | Overlapping non-GEMV CPU work saves 38.6 ms (9%); CPU taking GEMV rows costs +217 ms (MEASURED-PHYS W7 ROM A). Sol CONFIRMED; GLM Full and Flash magnitudes CONTRADICTED; Fable's bound holds but is 4x optimistic |
| Q1 | (g) RSP kernel redesign | worth it only once (b) is PI-bound | #4 enabler | #2 ("40% of peak halves GEMV") | #1 | Three attempts gained nothing: per-row scale no gain (ROM 1a), SOL6 0.4-1.6% slower, SOL7 RSP bracket 16-21% slower (MEASURED-PHYS). GLM ranking CONTRADICTED so far; Fable/Sol placement CONFIRMED. Open lever: batch-k (~160 MMAC/s per extra column) needs multi-column work |
| Q1 | (e) INT2 | DROP | #5 | DROP | last resort | INT2 decode is slower than INT4 (MEASURED-PHYS ROM 1a): INT2 buys capacity / PI bytes only. Dropping it for speed CONFIRMED; the capacity case stays open |
| Q1 | (a) resident dense | DROP (width buys NLL, not MC) | #3 | DROP (L257) | (via C4/C5) | L258 (C5, 6 loops) at 2.8B: -0.011 NLL, MC600 -0.038, NOT ADOPTED (MEASURED-GPU, ledger 10-19 20:25). Supports Fable/GLM Full; weakens Sol's #3 |
| Q2 | Pre-registered deltas at 2.8B | see section 2 | | | | Only C5 has a matched 2.8B run. NLL: Fable, Sol, GLM Full intervals HIT (GLM Full point closest, -0.004); Flash MISS. MC600: all four MISS (all predicted flat or up; measured -0.038; MC600 base-model noise unmeasured) |
| Q3 | Experiment to explain L257 | no-training stratified cloze re-score | capacity-by-data factorial | 650M twins x3 seeds, L257 vs rows | L258 at 2.8B + MC600 length-norm audit | Only Flash's experiment has a result: L258 NLL down slightly, MC down (its branch ii, MC fell rather than held flat). Its calibration audit matches the T64 Lead's later suspicion that MC600 acc_norm is calibration-sensitive (ledger 10-19 20:25). Fable's re-score: NOT RUN (still the cheapest, no training) |
| Q4 | Kernel forecasts | section 2 | | | | Direction only (absolute rates PENDING on the ROM 1a v3 null-command baseline). Per-row gain: all four points MISS; only Flash's interval admits no gain. INT2: only Fable's point right. Batch-4 (PROVISIONAL, ANALYTIC 148-151): only Flash's interval holds it |
| Q5a | Routing source | prev-token | prev-token | prev-token | prev-token | Choice CONFIRMED at 50M: prev_token_early 4.152 vs dense 4.125/4.123 and no-look-ahead 4.221; the original look-ahead implementation was broken (6.3-6.8) (MEASURED-GPU W5D rescore). No reviewer could see the bug |
| Q5b | SDRAM split | table on SD, SDRAM for experts | same | table 1x in SDRAM + C2a experts; reject table on SD | same as GLM Full | Table on SD costs <= 10 ms/token even under streaming (MEASURED-PHYS): Fable/Sol CONFIRMED, the GLMs' reason CONTRADICTED. GLM Full also counts C2a experts as 18.9 MB (params, not INT4 bytes; ~9.5 MB, Flash right) (ANALYTIC error) |
| Q5c | P(MoE beats dense at 2.8B) | 0.70 / 0.65 | 0.55 | 0.35 | 0.40 | PENDING (no 2.8B MoE run; ladder C2 at 650M is a proxy) |
| Q6 | SD card plan | per-token; risk = tail stalls; accept if 8 x p99.9 < 30 ms | per-token; risk = undertrained rows | C1 4x per-token only; risk = undertraining | prompt-time staged banks; per-token + streaming = "unbounded stall (MEASURED)" | 201,600 reads, 0 failures, max 1.327 ms, 8 x p99.9 = 9.4-9.5 ms (MEASURED-PHYS SD tail note). Fable's build rule MET, its tail-stall risk did not occur. Flash CONTRADICTED, and it labelled a hypothesis MEASURED. Sol/GLM Full undertraining risk: PENDING (ladder C1 12x) |
| Q7 | Which two physical runs | MoE slot-reuse + SD; ping-pong + SD | same | CPU+RSP concurrency; C3 skeleton | C2a end to end; C3 | All chosen runs were done (W2 iii, W7) and each changed a decision: ping-pong was the largest SIM miss (+38%), MoE the second (-13%), W7 killed CPU GEMV rows. Choices CONFIRMED for all four |
| Q7 | ms/token forecasts | section 2 | | | | All MISS: MoE over-predicted (SIM's streamed-bank term does not apply to slot-resident experts), ping-pong under-predicted ~1.6x. Fable and GLM Full reused the brief's SIM numbers; Sol's own forecasts missed in the same directions |
| Q8 | Missing pieces | data diet, distillation, larger cloze/IF evals | (not graded) | token budget, ctx length, Engram-zeroed eval | distillation, facts upsampling, EOS calibration | Not graded: agenda items for the T64 Lead / Data Lead lanes. EOS was later fixed by DPO (EOS .9855/.992, ledger 10-20 07:1x), not by EOS-weighted SFT |

## 2. Scorer output (verbatim)

`python3 codesign/tools/score_w4_predictions_v1.py` (also saved at
`/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/w4_score_output_20261020.txt`):

```
Q4 per-row INT4 (direction)    fable     point MISS / interval MISS implies +24.3% vs measured <= +0.1%
Q4 INT2 (direction)            fable     point HIT / interval HIT implies +3.6% vs measured INT2 slower than INT4
Q4 batch-4 (PROVISIONAL)       fable     MISS                   320 [240, 400] vs ANALYTIC [148.0, 151.1]
Q4 per-row INT4 (direction)    sol       point MISS / interval MISS implies +36.7% vs measured <= +0.1%
Q4 INT2 (direction)            sol       point MISS / interval HIT implies +32.6% vs measured INT2 slower than INT4
Q4 batch-4 (PROVISIONAL)       sol       MISS                   245 [180, 330] vs ANALYTIC [148.0, 151.1]
Q4 per-row INT4 (direction)    glm_full  point MISS / interval MISS implies +36.7% vs measured <= +0.1%
Q4 INT2 (direction)            glm_full  point MISS / interval MISS implies +98.8% vs measured INT2 slower than INT4
Q4 batch-4 (PROVISIONAL)       glm_full  MISS                   260 [180, 330] vs ANALYTIC [148.0, 151.1]
Q4 per-row INT4 (direction)    glm_flash point MISS / interval HIT implies +9.4% vs measured <= +0.1%
Q4 INT2 (direction)            glm_flash point MISS / interval MISS implies +61.6% vs measured INT2 slower than INT4
Q4 batch-4 (PROVISIONAL)       glm_flash HIT                    185 [140, 235] vs ANALYTIC [148.0, 151.1]
Q7 C2a_slot_reuse_plus_SD      fable     MISS                   535.4 [489, 582] vs 470.952 (point err +64.448); increment pred +80.3 vs meas +38.9
Q7 C3_pingpong_plus_SD         fable     MISS                   526.9 [488, 566] vs 853.224 (point err -326.324); increment pred +71.8 vs meas +413.8
Q7 C2b_slot_reuse_plus_SD      sol       MISS                   560 [490, 720] vs 476.590 (point err +83.410); increment pred +104.9 vs meas +44.5 (ANALYTIC measured value)
Q7 C3_pingpong_plus_SD         sol       MISS                   550 [485, 690] vs 853.224 (point err -303.224); increment pred +94.9 vs meas +413.8
Q7 C3_pingpong_plus_SD         glm_full  MISS                   point 526.9 vs 853.224 (r +38.2%, R2); increment pred +71.8 vs meas +413.8
Q7 C3 exposed PI wait ms       glm_full  MISS                   point 66 vs 399.000 (r +83.5%, R2)
Q1 CPU+RSP overlap saving      fable     BOUND-OK               'up to 169' vs measured 38.6 (23% of bound)
Q1 CPU+RSP overlap saving      sol       BOUND-OK               ceiling 1.63x vs measured 1.099x; row-share probe P3 +217.3 ms
Q7 CPU+RSP concurrency total   glm_full  MISS                   320-380 ms from 447.5 (saving 67.5-127.5) vs measured 391.0 from 429.6 (saving 38.6)
Q1 CPU+RSP overlap saving      glm_flash MISS                   [60, 120] ms vs measured 38.6
Q2 C5 dNLL @2.8B               fable     HIT                    -0.02 [-0.045, 0.005] vs -0.011 (point err -0.009)
Q2 C5 dMC600 @2.8B             fable     MISS                   0.005 [-0.02, 0.03] vs -0.038 (point err +0.043)
Q2 other candidates @2.8B      fable     PENDING                C1_12x, C1_4x, C2a, C2b, C3, C4: no matched 2.8B run
Q2 C5 dNLL @2.8B               sol       HIT                    -0.04 [-0.085, 0.005] vs -0.011 (point err -0.029)
Q2 C5 dMC600 @2.8B             sol       MISS                   0.01 [-0.02, 0.04] vs -0.038 (point err +0.048)
Q2 other candidates @2.8B      sol       PENDING                C1_12x, C1_4x, C2a, C2b, C3, C4: no matched 2.8B run
Q2 C5 dNLL @2.8B               glm_full  HIT                    -0.015 [-0.035, 0.005] vs -0.011 (point err -0.004)
Q2 C5 dMC600 @2.8B             glm_full  MISS                   0.0 [-0.015, 0.015] vs -0.038 (point err +0.038)
Q2 other candidates @2.8B      glm_full  PENDING                C1_12x, C1_4x, C2a, C2b, C3, C4: no matched 2.8B run
Q2 C5 dNLL @2.8B               glm_flash MISS                   -0.045 [-0.075, -0.015] vs -0.011 (point err -0.034)
Q2 C5 dMC600 @2.8B             glm_flash MISS                   0.005 [-0.015, 0.025] vs -0.038 (point err +0.043)
Q2 other candidates @2.8B      glm_flash PENDING                C1_4x, C2, C3, C4: no matched 2.8B run
Q5c P(MoE beats dense @2.8B)   fable     PENDING                {"p_nll_C2a": 0.7, "p_nll_C2b": 0.65, "p_mc_beyond_noise": 0.5}
Q5c P(MoE beats dense @2.8B)   sol       PENDING                {"p_mc_paired": 0.55}
Q5c P(MoE beats dense @2.8B)   glm_full  PENDING                {"p": [0.35, 0.2, 0.5]}
Q5c P(MoE beats dense @2.8B)   glm_flash PENDING                {"p": 0.4}

scored hits / misses (PROVISIONAL and PENDING excluded):
  fable     3 / 5  (38% hit)
  sol       2 / 6  (25% hit)
  glm_full  1 / 8  (11% hit)
  glm_flash 1 / 6  (14% hit)
```

Reading the tally: 7-9 checks per reviewer, and the items differ (GLM Full gave more numbers, so it had more chances to miss);
Q4 direction lines count point and interval separately. Treat the ranking as weak. The robust pattern is shared: **nobody forecast
physical ms/token or kernel rates well**. Everyone over-predicted kernel gains and MoE cost, and under-predicted ping-pong streaming.

## 3. Usefulness per unit cost

1. **GLM Flash: best value.** Local, 67 min, no spend. It was the only reviewer to get the kernel picture right: per-row scale
   "removes only a few scalar ops", and its batch-4 range holds the measured estimate. Its Q3 experiment (L258) is the only one with a result.
   Weak spots: Q6 contradicted, with a hypothesis labelled MEASURED; C5 NLL missed.
2. **Fable: most accurate, but paid.** One run, 67k tokens. Highest hit rate (3 of 8 checks); its SD acceptance rule was concrete and met; its
   no-training cloze re-score is still the cheapest open test. Weak spots: it reused the SIM for Q7, and it is internally inconsistent on INT2.
3. **Sol 6.1 xhigh: unique call on concurrency.** It alone said "probe the row partition before building CPU+RSP GEMV". W7 P3
   (+217 ms) proved it. Its forecasts were independent but missed in the same directions as the SIM.
4. **GLM Full: lowest value per cost.** 3.85 h of the Mac at full memory. Closest C5 NLL point, but its #1 lever (CPU+RSP
   concurrency) was 1.7-3.3x too optimistic on the saving, it rejected the table on SD for a reason the measurements contradict, and it miscounted expert bytes.

Policy for the next review round (proposal, not adopted): use reviewers to **choose experiments** (every Q7 choice paid off), not to
forecast ms. Ask for forecasts only as sign and order, and always score them by script.

## 4. Actions taken from the reviews

- Open, cheapest first: Fable's stratified cloze re-score of L255 vs L257 (no training; T64 Lead lane). GLM Flash's MC600
  per-option length-norm audit on existing logits (T64 Lead; matches their open MC600 calibration question). GLM Full's
  Engram-zeroed eval ablation (T64 Lead). Batch-k as the only open RSP lever: needs multi-column work (prefill, speculative
  verify), BACKLOG in this lane.
- Already done because of them: W2(iii) MoE + ping-pong held-out runs, W7 overlap, SD tail probe, L258 grading.
- Still PENDING: Q2 for C1-C4, Q5c and the Q6 undertraining risk, all scored when the cloud ladder (650M) and any 2.8B runs land.
