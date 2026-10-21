# X5 v6 held-out console run (S1 scale-up shapes): physical results v1 (2026-10-21, t64-codesign)

Evidence class: **MEASURED-PHYS** (physical N64 + Expansion Pak + SC64, under `sc64_session`) unless marked ANALYTIC or HYPOTHESIS.
Predictions frozen before the first session: `2026-10-21_x5v6_predictions_v1.md` at **2ef3997** (committed 09:56:08, on origin
09:56:11 PDT; batch start 09:56:49). Sources **0f59fe0**, build receipt **8712338** (`2026-10-21_heldout_x5_v6_build_receipt_v1.md`
build_r1; ROM sha256 in every run_receipt.json matches it). Phase model v3 **a2e02e7**. Scorer rules: task 601757c (committed
09:57:34, before the first strict.json at 09:59:32); scorer code `codesign/tools/score_x5v6_predictions_v1.py` **ce7319b**
(committed 09:59:55, 23 s after the first strict.json; its test checks every constant against the md at 2ef3997; reviewed by me).
Raw output: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures/` (`batch_20261021-095649.log`, one dir per session x ROM).
Score output: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/score_v1.json`.

## Sessions

One batch, 09:56:49-10:38:52 PDT, stop on first failure, no retry. Every session: AUX pre-flight responsive, teardown parked the
console; no reset needed.

| Session | g3l2 (C4 control) | g4l2 (CDB1) | g3l3 (CDB2) | g5l2 (CDB3) |
|---|---|---|---|---|
| s1 | `20261021-095649_s1_g3l2` PASS | `20261021-095932_s1_g4l2` PASS | `20261021-100302_s1_g3l3` PASS | `20261021-100631_s1_g5l2` PASS |
| s2 | `20261021-101051_s2_g3l2` PASS | `20261021-101334_s2_g4l2` PASS | `20261021-101705_s2_g3l3` PASS | `20261021-102032_s2_g5l2` PASS |
| s3 | `20261021-102451_s3_g3l2` PASS | `20261021-102733_s3_g4l2` PASS | `20261021-103104_s3_g3l3` PASS | `20261021-103433_s3_g5l2` PASS |

Each PASS = strict verifier `passed: true, errors: []`: oracle token ids + logits CRC for every timed token, trace invariants, zero
dropped trace events, X5SEC sector halves + host Engram oracle CRC on the SD case, no `T64HW,TRUNCATED`.

## Answer: what each S1 shape costs per token

| build | shape (G x 2 x R) | backlog row | p5_steady wall ms (median, spread) | hold_steady wall ms (median, spread) | tok/s |
|---|---|---|---|---|---:|
| g3l2 | 3 x 2 x 2 | C4 control | 560.232 (0.007) | 578.981 (0.078) | 1.727 |
| g4l2 | 4 x 2 x 2 | CDB1 | 746.861 (0.051) | 765.158 (0.041) | 1.307 |
| g3l3 | 3 x 2 x 3 | CDB2 | 768.465 (0.024) | 777.928 (0.353) | 1.285 |
| g5l2 | 5 x 2 x 2 | CDB3 | 933.179 (0.126) | 952.413 (0.072) | 1.050 |

tok/s = 1000 / hold_steady wall. Spread = max - min over the 3 sessions (ms).

Wall period = TOKEN_BEG to next TOKEN_BEG (mean of periods 1-2, median of 3 sessions): the decision number (it includes the 2.5 ms
harness gap a real runtime replaces with sampling). All four ROMs carry the Engram stand-in (2.89 ms/token); the real Engram v2
compute is not built (hand count +2-4 ms, SIM up to +26 ms, ANALYTIC/SIM).

- **A group of 2 unique layers costs 186.5 ms/token** (marginal (g5l2 - g3l2)/2, p5_steady wall) = 2 PI layer loads.
  Per-layer load measured 93.33-93.36 (746.861 / 8, 933.179 / 10) ms (g4l2 / g5l2 p5_steady wall / 2G), a hair under the 93.40 hypothesis (binary 2 missed on this).
- **A third loop costs more than a fourth group.** g3l3 (CDB2) is compute-bound: +198.9 ms over C4 with the hold vs +186.2 for
  g4l2 (CDB1), while CDB1 adds 2 unique layers (+2,757,376 B of layer weights per token over PI, receipt line 70) and CDB2 adds
  none. On the console CDB1 is cheaper AND bigger; CDB2 wins the S1 pick only if its GPU quality beats CDB1 by more than the noise.
- **The SD Engram hold costs ~18-19 ms on PI-bound shapes and ~9.5 ms on the compute-bound one.** On g3l3 the PI has slack,
  so the SD job's PI time hides and only its CPU part shows (predicted +9.9).
- **g3l3 has a 3-slot ring stall of 30.2 ms/token** (fence wait, predicted 28.6): the next group's second layer can only be
  issued at the start of the current group's last pass (2 passes = 78 ms against a 93.4 ms load). The predictions file's lever "a
  4th slot" is NOT feasible as a whole-layer slot: one slot is 1,380,736 B (receipt line 70), which would put g3l3 at ~8.91 MB
  model-relevant, over the physical 8 MiB. A finer ring (e.g. 6 half-layer slots in the same 4.14 MB) could remove most of the stall
  without RAM (HYPOTHESIS, not built). Only matters if CDB2 wins.
- **RDRAM (model-relevant = high-water minus 147,456 B trace and 98,304 B steady logits, the v5 convention; sizes identical in v6,
  `x5v6_main.c:28,827-830`):** g3l2 7,513,440 B (-84,040 vs strict, -843,788 vs stretch; high-water 7,759,200); g4l2 7,599,824 B (+2,344 vs strict, -757,404 vs stretch; high-water 7,845,584); g3l3 7,532,040 B (-65,440 vs strict, -825,188 vs stretch; high-water 7,777,800); g5l2 7,686,224 B (+88,744 vs strict, -671,004 vs stretch; high-water 7,931,984). CDB1 is 2,344 B over the strict tier and CDB3 88,744 B over, both inside the owner's +10% stretch (owner 23:5x 10-19).

## Score against the frozen predictions

Interval items **42/48 HIT**: 16/16 timed + wall points (residuals -0.7% to -0.1%), 8/8 deadline_hits lists, 8/8 fence waits (+0.9% to +6.9%), 8/8 derived; RDRAM 2/8. Binary **12/13 true** (item 7 now scored: 12/12 sessions strict PASS), mean Brier **0.075**. Scorer output: `heldout_x5_v6/score_v1.json` (private store).

| verdict | item | prediction | measured | residual | n |
|---|---|---|---|---:|---:|
| HIT | g3l2 p5_steady timed steady_ms | 558.1 [549.7, 566.5] | 557.797 | -0.1% | 3 |
| HIT | g3l2 p5_steady wall period | 560.6 [552.2, 569.0] | 560.232 | -0.1% | 3 |
| HIT | g3l2 p5_sd8_hold_steady timed steady_ms | 577.3 [568.6, 585.9] | 576.538 | -0.1% | 3 |
| HIT | g3l2 p5_sd8_hold_steady wall period | 579.8 [571.1, 588.5] | 578.981 | -0.1% | 3 |
| HIT | g4l2 p5_steady timed steady_ms | 744.9 [733.7, 756.1] | 744.360 | -0.1% | 3 |
| HIT | g4l2 p5_steady wall period | 747.4 [736.2, 758.6] | 746.861 | -0.1% | 3 |
| HIT | g4l2 p5_sd8_hold_steady timed steady_ms | 764.6 [753.1, 776.1] | 762.655 | -0.3% | 3 |
| HIT | g4l2 p5_sd8_hold_steady wall period | 767.1 [755.6, 778.6] | 765.158 | -0.3% | 3 |
| HIT | g3l3 p5_steady timed steady_ms | 770.9 [759.3, 782.4] | 765.957 | -0.6% | 3 |
| HIT | g3l3 p5_steady wall period | 773.4 [761.8, 785.0] | 768.465 | -0.6% | 3 |
| HIT | g3l3 p5_sd8_hold_steady timed steady_ms | 780.7 [769.0, 792.5] | 775.418 | -0.7% | 3 |
| HIT | g3l3 p5_sd8_hold_steady wall period | 783.3 [771.5, 795.0] | 777.928 | -0.7% | 3 |
| HIT | g5l2 p5_steady timed steady_ms | 931.8 [917.8, 945.7] | 930.699 | -0.1% | 3 |
| HIT | g5l2 p5_steady wall period | 934.3 [920.3, 948.3] | 933.179 | -0.1% | 3 |
| HIT | g5l2 p5_sd8_hold_steady timed steady_ms | 951.4 [937.2, 965.7] | 949.941 | -0.2% | 3 |
| HIT | g5l2 p5_sd8_hold_steady wall period | 954.0 [939.6, 968.3] | 952.413 | -0.2% | 3 |
| HIT | g3l2 p5_steady deadline_hits | 0 0 0 0 | 0 0 0 0 |  | 3 |
| HIT | g4l2 p5_steady deadline_hits | 0 0 0 0 | 0 0 0 0 |  | 3 |
| HIT | g3l3 p5_steady deadline_hits | 0 0 0 0 | 0 0 0 0 |  | 3 |
| HIT | g5l2 p5_steady deadline_hits | 0 0 0 0 | 0 0 0 0 |  | 3 |
| HIT | g3l2 p5_sd8_hold_steady deadline_hits | 0 1 1 1 | 0 1 1 1 |  | 3 |
| HIT | g4l2 p5_sd8_hold_steady deadline_hits | 0 1 1 1 | 0 1 1 1 |  | 3 |
| HIT | g3l3 p5_sd8_hold_steady deadline_hits | 0 1 1 1 | 0 1 1 1 |  | 3 |
| HIT | g5l2 p5_sd8_hold_steady deadline_hits | 0 1 1 1 | 0 1 1 1 |  | 3 |
| HIT | g3l2 p5_steady fence wait | 45.2 [40.8, 49.9] | 46.724 | +3.4% | 3 |
| HIT | g3l2 p5_sd8_hold_steady fence wait | 54.6 [50.6, 58.6] | 55.559 | +1.8% | 3 |
| HIT | g4l2 p5_steady fence wait | 73.7 [68.0, 80.0] | 78.817 | +6.9% | 3 |
| HIT | g4l2 p5_sd8_hold_steady fence wait | 83.5 [78.9, 88.2] | 87.251 | +4.5% | 3 |
| HIT | g3l3 p5_steady fence wait | 28.6 [24.6, 32.6] | 30.193 | +5.6% | 3 |
| HIT | g3l3 p5_sd8_hold_steady fence wait | 28.6 [24.6, 32.6] | 30.203 | +5.6% | 3 |
| HIT | g5l2 p5_steady fence wait | 102.5 [95.3, 110.4] | 104.128 | +1.6% | 3 |
| HIT | g5l2 p5_sd8_hold_steady fence wait | 112.4 [106.1, 118.6] | 113.413 | +0.9% | 3 |
| HIT | g3l2 hold_steady minus p5_steady | 19.2 [14.0, 25.0] | 18.749 | -2.3% | 3 |
| HIT | g4l2 hold_steady minus p5_steady | 19.7 [14.0, 25.0] | 18.298 | -7.1% | 3 |
| HIT | g5l2 hold_steady minus p5_steady | 19.7 [14.0, 25.0] | 19.234 | -2.4% | 3 |
| HIT | g3l3 hold_steady minus p5_steady | 9.9 [6.0, 15.0] | 9.462 | -4.4% | 3 |
| HIT | g4l2 minus g3l2 hold_steady | 187.3 [167.0, 208.0] | 186.177 | -0.6% | 3 |
| HIT | g3l3 minus g3l2 hold_steady | 203.5 [183.0, 224.0] | 198.947 | -2.2% | 3 |
| HIT | g5l2 minus g3l2 hold_steady | 374.2 [351.0, 397.0] | 373.432 | -0.2% | 3 |
| HIT | (g5l2 minus g3l2)/2 p5_steady | 186.8 [180.0, 194.0] | 186.474 | -0.2% | 3 |
| MISS | g3l2 p5_steady rdram high-water | 7660800 [7656704, 7677184] | 7759200 | +1.3% | 3 |
| HIT | g3l2 p5_sd8_hold_steady rdram high-water | 7759328 [7755232, 7775712] | 7759200 | -0.0% | 3 |
| MISS | g4l2 p5_steady rdram high-water | 7751248 [7747152, 7767632] | 7845584 | +1.2% | 3 |
| MISS | g4l2 p5_sd8_hold_steady rdram high-water | 7849776 [7845680, 7866160] | 7845584 | -0.1% | 3 |
| MISS | g3l3 p5_steady rdram high-water | 7673088 [7668992, 7689472] | 7777800 | +1.4% | 3 |
| HIT | g3l3 p5_sd8_hold_steady rdram high-water | 7771616 [7767520, 7788000] | 7777800 | +0.1% | 3 |
| MISS | g5l2 p5_steady rdram high-water | 7841696 [7837600, 7858080] | 7931984 | +1.2% | 3 |
| MISS | g5l2 p5_sd8_hold_steady rdram high-water | 7940224 [7936128, 7956608] | 7931984 | -0.1% | 3 |

| # | binary item | P | outcome | Brier | n |
|---|---|---:|---|---:|---:|
| 1 | g3l2 wall periods (p5_steady, hold_steady) each within +/-1% of v5 560.87 / 580.31 | 0.9 | 1 | 0.010 | 3 |
| 2 | g4l2 and g5l2 p5_steady wall >= 2G x 93.40 (747.2 / 934.0) | 0.8 | 0 | 0.640 | 3 |
| 3 | g3l3 p5_steady wall > 560.4 + 150 AND fence wait per token < 40 ms | 0.85 | 1 | 0.023 | 3 |
| 4 | hold_steady wall order g3l2 < g4l2 < g3l3 < g5l2 | 0.75 | 1 | 0.062 | 3 |
| 5a | CDB1 (g4l2) and CDB2 (g3l3) hold_steady wall inside 667-1000 ms | 0.95 | 1 | 0.003 | 3 |
| 5b | CDB3 (g5l2) hold_steady wall under 1000 ms | 0.9 | 1 | 0.010 | 3 |
| 6 | hold_steady deadline_hits = 0 1 1 1 in every build and session | 0.8 | 1 | 0.040 | 12 |
| 7 | every case of all 4 ROMs strict PASS in all 3 sessions | 0.65 | 1 | 0.122 | 12 |
| 8 | no session reports T64HW,TRUNCATED | 0.95 | 1 | 0.003 | 12 |
| 9 | RDRAM high-water <= 8,357,228 B in every case and session | 0.95 | 1 | 0.003 | 24 |
| 10 | steady gap_max_ms in [2.0, 3.2] in every build and session | 0.85 | 1 | 0.023 | 24 |
| 11 | every case of every build over the strict 7,597,480 B tier as measured | 0.9 | 1 | 0.010 | 24 |
| 12 | telemetry.txt <= 18,264 B in every session | 0.85 | 1 | 0.023 | 12 |

Misses, explained:

- **RDRAM `p5_steady` rows (4 MISS) are my transcription error, not a model miss.** The frozen points used v5's single-token
  maximum 7,660,800 B (v5 note :89) where v5's steady maximum 7,759,328 B (:90) applied: the high-water mark is cumulative over the
  session and both v6 cases are steady. Measured g3l2 `p5_steady` 7,759,200 B = v5 steady -128 B.
- **RDRAM g4l2 / g5l2 hold_steady (2 MISS, -4,192 / -8,240 B vs a -4,096 B lower bound):** the receipt's `extra_state_bytes`
  over-counts growth by ~4-8 KB. No consequence for any decision.
- **Binary 2 (g4l2 / g5l2 `p5_steady` wall >= 2G x 93.40):** walls 0.04-0.09% under the floor = per-layer load 93.33-93.36 (746.861 / 8, 933.179 / 10) ms,
  not 93.40. The interval items around it all hit.

## What it changes

- **The S1 pick now rests on MEASURED-PHYS cost** (owner 09:4x: long-training gate lifts after S1 picks the size). With the hold,
  before the real Engram compute: CDB1 765.2 ms (1.307 tok/s), CDB2 777.9 ms (1.285 tok/s), CDB3 952.4 ms (1.050 tok/s). CDB1 and CDB2 sit inside 1.0-1.5 tok/s with
  ~200 ms headroom even at the SIM's +26 ms Engram worst case; CDB3 stays under 1,000 ms only if the real Engram compute is < ~47.6 ms
  (hand count says +2-4).
- **Phase model v3 is validated held-out in G (4, 5) and R (3)** with |residual| <= 0.7% on every timed and wall point, so
  other G x R shapes (e.g. 4 x 2 x 3, 6 x 2 x 2) can be priced from it without a console run; the RDRAM rule needs the corrected
  steady anchor.
- Backlog `experiments/t64_quality/codesign_row_backlog_v1.json`: CDB1/CDB2/CDB3 `physical` fields gain
  `ms_per_token_measured_phys` and `rdram_bytes_measured_phys` from this note; CDB1's stale_if "> 1,100 ms" is false (measured
  765.2 ms). Ranking unchanged (CDB1 running, CDB2 ready, CDB3 conditional on CDB1's gain).
- GPU side (t64-lead, ledger 'CDB1 VERDICT', d5a3a33; MEASURED-GPU, not this lane's measurement): CDB1 SCALE-UP at 650M tokens,
  one seed, general NLL 3.1254 vs 3.1511 (-0.0257). With this note CDB1 is both cheaper and better-trained than its control per
  token of PI; CDB2 (verdict ~11:50) and CDB3 (now `ready`) decide the pick. Before the long run: confirm the winner on seed 1997
  (R5 audit item 5).
