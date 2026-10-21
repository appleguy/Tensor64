# X5 v5 held-out console run (SD boundary hold + steady-state decoding): physical results v1 (2026-10-20, t64-codesign)

Evidence class: **MEASURED-PHYS** (physical N64 + Expansion Pak + SC64, under `sc64_session`) unless marked ANALYTIC or HYPOTHESIS.
Predictions frozen before the first session: `2026-10-20_x5v5_predictions_v1.md` at **39153f8** (committed 22:58:24, on origin
22:58:26 PDT; batch start 22:58:53). Build receipt: `2026-10-20_heldout_x5_v5_build_receipt_v1.md` build_r3 section (ROM F1024
`792b5f0b...`, F1344 `3d6334cf...`; every run_receipt.json carries the same sha256). Runner/verifier fixes 6d59464 + 40df77d
(reviewed before console). Scorer: `codesign/tools/score_x5v5_predictions_v1.py` (19bc5c7, agy-flash; rules in task 01a06ff,
committed 23:00:02, after the batch started but before any capture existed: the first strict.json was written 23:05:33; its test
checks every constant against the md at 39153f8; Opus review: constants, inclusive bounds, PENDING handling all correct).
Raw output: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/` (`batch_20261020-225853.log`).

## Sessions

One batch, 22:58:53-23:43:00 PDT, `--wait-lock 600`, stop on first failure, no retry. Every session: AUX pre-flight responsive,
teardown parked the console on `019da4e5`; no reset needed.

| Session | F1024 capture | F1344 capture | strict verifier |
|---|---|---|---|
| 1 | `20261020-225853_s1_f1024` | `20261020-230533_s1_f1344` | PASS / PASS |
| 2 | `20261020-231335_s2_f1024` | `20261020-232016_s2_f1344` | PASS / PASS |
| 3 | `20261020-232818_s3_f1024` | `20261020-233459_s3_f1344` | PASS / PASS |

Each PASS includes oracle token ids + logits CRC for every timed token (4 per steady case), the trace invariants, zero dropped trace
events, X5SEC sector halves + host Engram oracle CRC on every SD case, and no `T64HW,TRUNCATED` (SRAM payload 18,249-18,264 B,
cap 31,936 B, after moving `X5_LAYER_BOUNDARY` to USB in 6d59464).

## Answer to the question

- **The boundary hold works in the window.** Engram-on-SD cost in the decoded-token window (hold - p5) is **+9.80 ms F1024**
  (per session 9.80 / 9.85 / 10.00) and **+9.65 ms F1344** (9.60 / 9.68 / 9.70), down from deferred +49.8 / +60.7 in this run
  (v4: +50.3 / +61.3). The hold case has `sd_pi_wait` 0.0 ms, `deadline_hits` 0 and `forced_jobs` 0 in all 6 sessions; the
  remaining ~9.7 ms is the SD job (pooled median 6.75 ms, 8 reads, read p50 0.82 ms) plus the Engram stand-in (2.9 ms/token).
- **In steady-state decoding the hold makes no difference** (hold_steady - deferred_steady: -0.06 ms F1024, +0.03 ms F1344):
  from token 1 on, both wait for the next token's load L1' that is still in flight at token start and run the SD job at the
  pass-1 deadline (`deadline_hits` 0 1 1 1 vs 1 1 1 1, exactly as predicted). Per-token steady SD cost: **+15.9 ms F1024,
  +19.4 ms F1344** (timed windows; the same on wall periods).
- **Steady-state ms/token** (median of 3 sessions):

| ROM | case | timed steady_ms (scored) | wall period (mean of periods 1-2) | tok/s at wall period | gap_max ms | period0 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| F1024 | `p5_sd8_deferred_steady` | 488.37 | 490.96 | 2.037 | 2.59 | 524.81 | 3 |
| F1024 | `p5_sd8_hold_steady` | 488.31 | 490.89 | 2.037 | 2.59 | 484.95 | 3 |
| F1024 | `p5_steady` | 472.39 | 474.98 | 2.105 | 2.59 | 474.58 | 3 |
| F1344 | `p5_sd8_deferred_steady` | 577.77 | 580.29 | 1.723 | 2.53 | 619.92 | 3 |
| F1344 | `p5_sd8_hold_steady` | 577.80 | 580.31 | 1.723 | 2.51 | 568.78 | 3 |
| F1344 | `p5_steady` | 558.37 | 560.87 | 1.783 | 2.51 | 558.97 | 3 |

  "Timed steady_ms" is the pre-registered metric (mean of timed tokens 1-2). "Wall period" is TOKEN_BEG to next TOKEN_BEG (mean of
  periods 1-2): it adds the untimed between-token gap (2.5-2.6 ms of harness work: the 32 KB logits copy, stage copy, stats reset;
  ROM `x5v5_main.c:842-874`), which a real runtime replaces with sampling (not measured here). Decision numbers use the wall
  period, which is the conservative one.

## Score against the frozen predictions

Interval items **31/31 HIT** (12 cases, 8 deadline_hits lists, 6 derived, 4 RDRAM, 1 SRAM). Binary **8/9 true**, mean Brier
**0.096**. Largest case residual -0.4% (F1344 `p5_steady`); every other case within +/-0.2%. (Scorer quirk: the RDRAM rows'
`n` counts cases, not sessions; all 3 sessions are included.)

| verdict | item | prediction | measured | residual | n |
|---|---|---|---|---:|---:|
| HIT | f1024 p5 | 471.8 [464.7, 478.8] | 472.197 | +0.1% | 3 |
| HIT | f1024 p5_sd8_deferred | 522.3 [514.5, 530.2] | 522.012 | -0.1% | 3 |
| HIT | f1024 p5_sd8_hold | 481.4 [474.2, 488.7] | 482.000 | +0.1% | 3 |
| HIT | f1024 p5_steady | 471.6 [464.5, 478.6] | 472.389 | +0.2% | 3 |
| HIT | f1024 p5_sd8_deferred_steady | 487.8 [480.5, 495.1] | 488.371 | +0.1% | 3 |
| HIT | f1024 p5_sd8_hold_steady | 487.8 [480.5, 495.1] | 488.313 | +0.1% | 3 |
| HIT | f1344 p5 | 556.2 [547.8, 564.5] | 556.419 | +0.0% | 3 |
| HIT | f1344 p5_sd8_deferred | 617.7 [608.4, 627.0] | 617.106 | -0.1% | 3 |
| HIT | f1344 p5_sd8_hold | 565.8 [557.3, 577.4] | 566.071 | +0.0% | 3 |
| HIT | f1344 p5_steady | 560.6 [552.2, 569.0] | 558.370 | -0.4% | 3 |
| HIT | f1344 p5_sd8_deferred_steady | 577.3 [568.6, 585.9] | 577.770 | +0.1% | 3 |
| HIT | f1344 p5_sd8_hold_steady | 577.3 [568.6, 585.9] | 577.799 | +0.1% | 3 |
| HIT | f1024 p5_sd8_deferred deadline_hits | 1 | 1 |  | 3 |
| HIT | f1024 p5_sd8_hold deadline_hits | 0 | 0 |  | 3 |
| HIT | f1024 p5_sd8_deferred_steady deadline_hits | 1 1 1 1 | 1 1 1 1 |  | 3 |
| HIT | f1024 p5_sd8_hold_steady deadline_hits | 0 1 1 1 | 0 1 1 1 |  | 3 |
| HIT | f1344 p5_sd8_deferred deadline_hits | 1 | 1 |  | 3 |
| HIT | f1344 p5_sd8_hold deadline_hits | 0 | 0 |  | 3 |
| HIT | f1344 p5_sd8_deferred_steady deadline_hits | 1 1 1 1 | 1 1 1 1 |  | 3 |
| HIT | f1344 p5_sd8_hold_steady deadline_hits | 0 1 1 1 | 0 1 1 1 |  | 3 |
| HIT | f1024 hold minus p5 | 9.6 [7.0, 16.0] | 9.803 | +2.1% | 3 |
| HIT | f1344 hold minus p5 | 9.6 [7.0, 16.0] | 9.652 | +0.5% | 3 |
| HIT | f1024 hold_steady minus p5_steady | 16.2 [10.0, 25.0] | 15.924 | -1.7% | 3 |
| HIT | f1344 hold_steady minus p5_steady | 16.7 [10.0, 25.0] | 19.429 | +16.3% | 3 |
| HIT | f1024 hold window sd_pi_wait | 0.0 [0.0, 1.0] | 0.000 |  | 3 |
| HIT | f1344 hold window sd_pi_wait | 0.0 [0.0, 1.0] | 0.000 |  | 3 |
| HIT | f1024 single-token max high-water | 6911984 [6907888, 6928368] | 6911984 | +0.0% | 3 |
| HIT | f1024 steady max high-water | 7010288 [7006192, 7026672] | 7010512 | +0.0% | 3 |
| HIT | f1344 single-token max high-water | 7660736 [7656640, 7677120] | 7660800 | +0.0% | 3 |
| HIT | f1344 steady max high-water | 7759040 [7754944, 7775424] | 7759328 | +0.0% | 3 |
| HIT | sram telemetry payload per session | 18500 [15000, 24000] | 18256.000 | -1.3% | 6 |

| # | binary item | P | outcome | Brier | n |
|---|---|---:|---|---:|---:|
| 1 | hold < deferred in the window, both widths | 0.95 | 1 | 0.003 | 3 |
| 2 | abs(hold_steady - deferred_steady) < 2 ms, both widths | 0.8 | 1 | 0.040 | 3 |
| 3 | F1344 p5_steady >= 558 ms | 0.8 | 1 | 0.040 | 3 |
| 4 | hold window deadline_hits = 0 on the decoded token, both widths | 0.85 | 1 | 0.023 | 6 |
| 5 | steady gap_max < 0.5 ms | 0.8 | 0 | 0.640 | 18 |
| 6 | every case of both ROMs strict PASS in all 3 sessions | 0.7 | 1 | 0.090 | 6 |
| 7 | no session reports T64HW,TRUNCATED | 0.95 | 1 | 0.003 | 6 |
| 8 | RDRAM high-water under each ROM's limit in every case | 0.95 | 1 | 0.003 | 36 |
| 9 | F1344 measured over strict limit but model-relevant under it | 0.85 | 1 | 0.023 | 18 |

## Misses and surprises

- **Binary 5 MISS (P = 0.8, Brier 0.64): the steady between-token gap is 2.51-2.60 ms, not < 0.5 ms.** The phase model assumed the
  between-window harness work (listed in the predictions file) was negligible; it is ~2.5 ms per token (attribution to those
  statements is ANALYTIC, from the ROM structure; not separately timed). Effect on the timed metric: none for CPU-bound windows,
  but on the PI-bound F1344 `p5_steady` the PI stream keeps running during the gap, so the timed window is shorter than the
  token period: timed 558.37 vs wall period 560.87, and the wall period equals the model's PI bound (6 x 93.46 = 560.8 ms).
  That is also why F1344 hold_steady - p5_steady (+19.4) sits above its point (+16.7): the p5_steady baseline is the one that
  moved. On wall periods the model's points are right once the gap is added to CPU-bound cases.
- **Session 3 ran ~1.5 ms/token faster in every case on both ROMs** (e.g. F1024 p5 472.20 / 472.23 / 470.58; F1344 p5 556.47 /
  556.42 / 554.71). Uniform across cases, so all SD deltas are unaffected (per-session hold - p5 stays 9.6-10.0). Cause unknown
  (HYPOTHESIS: console/SC64 thermal or clock drift over 45 min, or cache-alias placement shifting after a re-upload); medians are
  robust to it. Worth one look in the next batch (per-session spread is now the largest error term, 0.3%).
- **RDRAM** landed within +288 B of each ANALYTIC point (F1024 6,911,984 / 7,010,512; F1344 7,660,800 / 7,759,328 B).
  Model-relevant (minus 147,456 B trace buffers, minus 98,304 B steady logits): F1024 6,764,528 B; F1344 7,513,344 B single /
  7,513,568 B steady, i.e. **F1344 fits the strict 7,597,480 B limit with ~84 KB to spare once instrumentation is removed**.

## What it changes

- **G2 combo (COMBOnoC4, F1024; wave40 PROMOTED, wave41 2.8B queued per t64-lead 57adda5):** with Engram on SD and the boundary
  hold, MEASURED-PHYS 482.0 ms in the window and **490.9 ms/token wall in steady state (2.04 tok/s)**, stand-in Engram compute
  included (2.9 ms). The SD placement question is closed for this family: Engram-on-SD costs ~2% of the token in the window and
  ~3.4% in steady state.
- **COMBO_C4 (F1344; wave40: beats noC4 by 0.0156 > f):** **580.3 ms/token wall in steady state (1.72 tok/s)** MEASURED-PHYS with
  8 SD reads + stand-in. With the real Engram compute (SIM up to +26 ms, not measured) ~606 ms (1.65 tok/s): inside the 667 ms
  (1.5 tok/s) line with ~60 ms of headroom. RDRAM fits the strict limit (model-relevant) as above. COMBO_C4 stays a full
  physical candidate; nothing here blocks it.
- **Next SD lever (HYPOTHESIS, v6):** the steady per-token SD cost (+16 / +19 ms) is set by L1' in flight at token start, not by
  the hold. Candidate: an SD service point inside pass 0 (after L1' lands), or reorder so the SD job runs while the CPU computes
  pass 0 instead of at the pass-1 deadline. ANALYTIC upper bound on the saving: the steady SD cost minus the job + stand-in
  (~9.7 ms), i.e. <= ~6-10 ms/token.
- **Phase model / SIM:** add the between-token harness gap as an explicit term (CPU-bound: adds; PI-bound: overlaps), and score
  PI-bound steady predictions on wall period. With that, every v5 case is within 0.5% (in-sample now; v6 is the next held-out).

## Provenance

Predictions 39153f8; build receipt build_r3 (39153f8); runner/verifier 6d59464, 40df77d; scorer 19bc5c7 (task 01a06ff); scorer
output and wall-period table regenerated by `python3 codesign/tools/score_x5v5_predictions_v1.py --root <captures> --since
20261020-225800` and the steady `period1_ms`/`period2_ms`/`gap_max_ms` fields of each strict.json.
