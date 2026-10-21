# X5 v6 held-out console run (S1 scale-up shapes): FROZEN predictions v1 (2026-10-21 PDT, t64-codesign)

Frozen before any X5 v6 console session (no X5 v6 ROM has run on hardware or an emulator; build receipt
`2026-10-21_heldout_x5_v6_build_receipt_v1.md` build_r1 (sources 0f59fe0, receipt 8712338; diff reviewed by me 09:5x: every G/R site, ring last-pass rule `loop + 1 == R`, EV_SLOT k masked to 10 bits with the verifier comparing `& 1023` on both sides, runner = v5 copy; 25 host tests pass, run by me), ROMs (sha256, all F1344): g3l2 `5832f1fb68b47ac65fa68f71c254bf18c61399a68214717794ca7d30b288a590`, g4l2 `399317632506f20a6abfee980eadc015406e666a5291a6f9a02b66ca8a6859c1`,
g3l3 `3430ae99af683c0a80bd493c74d11b72bb784a3a44a00698dea9ab8f291bfc04`, g5l2 `a0e17943253cd57e5dff47c51ec20d73106de51ba38a662eee7588bac2f88aa7`). Scoring: a point is a HIT if the measured median of 3 sessions lies inside its 80%
interval (inclusive). Binary items are scored as stated. Nothing below is measured.

Why: the S1 scale-up rows (ledger e2b3ce1; backlog `experiments/t64_quality/codesign_row_backlog_v1.json`) CDB1 = 4 groups x
2 layers x 2 loops (`g4l2`), CDB2 = 3 x 2 x 3 (`g3l3`), CDB3 = 5 x 2 x 2 (`g5l2`) had ANALYTIC ms/token only; `g3l2` is the
COMBO_C4 shape (control, = X5 v5 F1344). The owner's selector (2026-10-21 09:4x) lifts the long-training gate after S1 picks the
size; these runs supply its console cost.

## Basis and labels

- **ANALYTIC phase model v3** `codesign/tools/x5v6_phase_model_v3.py` (a2e02e7; output `codesign/results/x5v6_phase_model_v3/predict_v1.json`,
  private store, zhash `f9bc66c5778323070e928be13fdafa7737fe13b95fce13143eee6a353c30b398`): phase model v2 (fb853b1; X5 v5 31/31 interval hits, largest residual -0.4%) generalized to
  G groups x R loops: load k = pos*2G + 2g + l, slot k % 3, a slot freed at its layer's last pass (r = R-1), load 2Gt+2 issued by
  `stream_token_end`; constants are the frozen v2 CALIB (in-sample on the X5 v4 captures) plus one X5 v5 term, the 2.52 ms untimed
  between-token harness gap (v5 F1344 median, MEASURED-PHYS in `2026-10-20_x5v5_physical_results_v1.md`). Reviewed by me
  (t64-codesign, Opus) 09:4x: slot/retire rules generic in G, R; (3, 2) reproduces v2 to 1e-9 (test); 54 host tests pass.
- **Not held-out:** `g3l2` is the X5 v5 F1344 shape and the gap term comes from v5, so the g3l2 rows test the v6 firmware against
  v5 (a reproduction check), not the model. The model is held-out on g4l2, g3l3, g5l2 only.
- **HYPOTHESIS terms** (no physical data; each build's `hypotheses` in the JSON): H-G34 groups 3-4 use the median of the three
  calibrated groups' CPU constants; H-R2 loop r = 2 passes use the r = 1 CPU constant (swept with r = 0's); H-PREP pass bookkeeping
  unchanged for r = 2 / groups 3-4; H-DMA 93.40 ms per layer DMA and ISR costs independent of G, R; H-GAP the 2.52 ms gap
  independent of G, R; H-SD SD job (6.7-7.0 ms) and Engram stand-in (2.89 ms) as v4/v5.
- **Interval rule** (fixed in the model before this file): point +/- max(2 x 0.13% in-sample, 1.5%), widened to cover every sweep
  (hold job at the pass-1 deadline, quiesce 20/80, ISR x0/x2, post-poll x0/x2, step overhead 2/10 ms, prefill scaling, DMA +/-0.1 ms,
  CPU x0.99/1.01, SD job time swapped, H-R2 r = 0 constant, gap 0/x2). `steady_poll_between_tokens` dropped (v5 MEASURED: no aux
  poll between timed tokens). Fence-wait items: point from the model's per-token `cpu_wait_ms` (mean of timed tokens 1-2), interval
  = the same sweep range widened to at least point +/- 4 ms (v5 session spread 2 ms).
- **Hand check** (ANALYTIC, mine): g4l2 PI floor 8 x 93.40 = 747.2 (model wall 747.4); g5l2 10 x 93.40 = 934.0 (934.3); g3l3 CPU
  sum 698.9 + head 38.5 = 737.4 + 2 ring stalls/token (the next group's second layer can be issued only at the start of the
  current group's last pass: 2 passes = 78.3 ms against a 93.4 ms DMA, ~15 ms each) + gap 2.5 = ~770 (model 773.4).
- **Metric:** `steady_ms` = mean of timed tokens 1-2 (TOKEN_BEG -> TOKEN_END, v5 protocol, scored); **wall period** = TOKEN_BEG ->
  next TOKEN_BEG, mean of periods 1-2 (scored; the decision number: it includes the 2.5 ms harness gap a real runtime replaces with
  sampling).

## Per-case predictions (F1344, median of 3 sessions)

| ROM | case | timed steady_ms point | 80% interval | wall period point | 80% interval | tokens j0-j3 (timed) | deadline_hits | PI busy t1/t2 | bound | tok/s at wall |
|---|---|---:|---|---:|---|---|---|---|---|---:|
| g3l2 | `p5_steady` | 558.1 | [549.7, 566.5] | 560.6 | [552.2, 569.0] | 555.6 / 558.1 / 558.1 / 558.0 | 0 0 0 0 | 1.000/1.000 | PI-bound | 1.784 |
| g3l2 | `p5_sd8_hold_steady` | 577.3 | [568.6, 585.9] | 579.8 | [571.1, 588.5] | 565.3 / 577.2 / 577.3 / 577.4 | 0 1 1 1 | 0.967/0.966 | PI-bound | 1.725 |
| g4l2 | `p5_steady` | 744.9 | [733.7, 756.1] | 747.4 | [736.2, 758.6] | 742.8 / 744.9 / 744.9 / 744.9 | 0 0 0 0 | 1.000/1.000 | PI-bound | 1.338 |
| g4l2 | `p5_sd8_hold_steady` | 764.6 | [753.1, 776.1] | 767.1 | [755.6, 778.6] | 752.4 / 764.5 / 764.7 / 764.8 | 0 1 1 1 | 0.974/0.974 | PI-bound | 1.304 |
| g3l3 | `p5_steady` | 770.9 | [759.3, 782.4] | 773.4 | [761.8, 785.0] | 770.2 / 770.7 / 771.1 / 771.5 | 0 0 0 0 | 0.724/0.724 | compute-bound | 1.293 |
| g3l3 | `p5_sd8_hold_steady` | 780.7 | [769.0, 792.5] | 783.3 | [771.5, 795.0] | 779.8 / 780.5 / 781.0 / 781.4 | 0 1 1 1 | 0.715/0.714 | compute-bound | 1.277 |
| g5l2 | `p5_steady` | 931.8 | [917.8, 945.7] | 934.3 | [920.3, 948.3] | 929.6 / 931.8 / 931.8 / 931.7 | 0 0 0 0 | 1.000/1.000 | PI-bound | 1.070 |
| g5l2 | `p5_sd8_hold_steady` | 951.4 | [937.2, 965.7] | 954.0 | [939.6, 968.3] | 939.2 / 951.4 / 951.5 / 951.6 | 0 1 1 1 | 0.979/0.979 | PI-bound | 1.048 |

Label of every row: ANALYTIC, source `codesign/tools/x5v6_phase_model_v3.py` (a2e02e7) -> `codesign/results/x5v6_phase_model_v3/predict_v1.json`.
sd_pi_wait 0.0 ms on every timed token of every case (info only).

## Fence wait per timed token (CPU waiting on a layer fence, sum over FENCE_BEG -> FENCE_END, mean of tokens 1-2; scored)

| ROM | case | point ms | 80% interval | sweep min / max (argmin / argmax) |
|---|---|---:|---|---|
| g3l2 | `p5_steady` | 45.2 | [40.8, 49.9] | 40.8 / 49.9 (cpu_scale=1.01 / cpu_scale=0.99) |
| g3l2 | `p5_sd8_hold_steady` | 54.6 | [50.6, 58.6] | 51.4 / 57.7 (cpu_scale=1.01 / cpu_scale=0.99) |
| g4l2 | `p5_steady` | 73.7 | [68.0, 80.0] | 68.0 / 80.0 (cpu_scale=1.01 / cpu_scale=0.99) |
| g4l2 | `p5_sd8_hold_steady` | 83.5 | [78.9, 88.2] | 78.9 / 88.2 (cpu_scale=1.01 / cpu_scale=0.99) |
| g3l3 | `p5_steady` | 28.6 | [24.6, 32.6] | 25.2 / 30.1 (hyp_loop2_uses_r0_cpu / cpu_scale=0.99) |
| g3l3 | `p5_sd8_hold_steady` | 28.6 | [24.6, 32.6] | 25.2 / 30.1 (hyp_loop2_uses_r0_cpu / cpu_scale=0.99) |
| g5l2 | `p5_steady` | 102.5 | [95.3, 110.4] | 95.3 / 110.4 (cpu_scale=1.01 / cpu_scale=0.99) |
| g5l2 | `p5_sd8_hold_steady` | 112.4 | [106.1, 118.6] | 106.1 / 118.6 (cpu_scale=1.01 / cpu_scale=0.99) |

Check of the metric on X5 v5 (MEASURED-PHYS, `heldout_x5_v5/captures/*f1344/trace/p5_steady.csv`, tokens 1-2): 45.0 / 44.7 ms
(sessions 1-2), 47.1 / 46.8 (session 3); hold_steady 54.7 / 54.5. Model for g3l2: 45.2 / 54.6.

## Derived quantities

| quantity | point | 80% interval | label |
|---|---:|---|---|
| steady SD cost (hold_steady - p5_steady, wall), g3l2 (v5 measured +19.4) | +19.2 | [+14, +25] | ANALYTIC (job at the pass-1 deadline stops the PI-bound stream + Engram stand-in) |
| same, g4l2 | +19.7 | [+14, +25] | ANALYTIC |
| same, g5l2 | +19.7 | [+14, +25] | ANALYTIC |
| same, g3l3 (compute-bound: the PI has slack, the job costs CPU only) | +9.9 | [+6, +15] | ANALYTIC |
| CDB1 cost over the C4 shape (g4l2 - g3l2, hold_steady wall) | +187.3 | [+167, +208] | ANALYTIC (half-widths of both rows added) |
| CDB2 over C4 (g3l3 - g3l2, hold_steady wall) | +203.5 | [+183, +224] | ANALYTIC |
| CDB3 over C4 (g5l2 - g3l2, hold_steady wall) | +374.2 | [+351, +397] | ANALYTIC |
| marginal cost of one group at R = 2, (g5l2 - g3l2)/2, p5_steady wall (= 2 x DMA per layer, H-DMA) | +186.8 | [+180, +194] | ANALYTIC |
| RDRAM high-water `p5_steady` / `p5_sd8_hold_steady`, g3l2 | 7,660,800 / 7,759,328 B | [-4,096, +16,384] B around each | ANALYTIC: X5 v5 MEASURED-PHYS F1344 (same shape) |
| same, g4l2 | 7,751,248 / 7,849,776 B | same rule | ANALYTIC: v5 measured + receipt `extra_state_bytes` +90,448 (KV, norms, tables, step rows) |
| same, g3l3 | 7,673,088 / 7,771,616 B | same rule | ANALYTIC: v5 measured + 12,288 |
| same, g5l2 | 7,841,696 / 7,940,224 B | same rule | ANALYTIC: v5 measured + 180,896 |

## Binary predictions (probability)

1. g3l2 behaves as X5 v5 F1344: median `p5_steady` and `p5_sd8_hold_steady` wall periods each within +/-1% of v5's measured 560.87 /
   580.31: P = 0.9.
2. g4l2 and g5l2 `p5_steady` wall period >= 2G x 93.40 ms (747.2 / 934.0; PI-bound): P = 0.8.
3. g3l3 is not PI-bound: its `p5_steady` wall period exceeds its PI-bound floor 6 x 93.40 = 560.4 by > 150 ms AND its fence wait per
   token is < 40 ms (ring-depth stalls, not PI throughput): P = 0.85.
4. order of `p5_sd8_hold_steady` wall periods g3l2 < g4l2 < g3l3 < g5l2: P = 0.75 (g4l2 vs g3l3 differ by 16 ms, ~2%).
5a. CDB1 and CDB2 (`p5_sd8_hold_steady` wall) both inside the owner band 667-1000 ms (1.0-1.5 tok/s): P = 0.95.
5b. CDB3 (`g5l2` `p5_sd8_hold_steady` wall) under 1000 ms: P = 0.9.
6. `p5_sd8_hold_steady` `deadline_hits` = 0 1 1 1 in every build and session: P = 0.8.
7. every case of all 4 ROMs strict PASS in all 3 sessions: P = 0.65.
8. no session reports `T64HW,TRUNCATED`: P = 0.95.
9. RDRAM high-water <= 8,357,228 B (owner stretch tier) in every case and session: P = 0.95 (g5l2 has the least headroom, 417,004 B).
10. steady `gap_max_ms` (strict.json, largest untimed gap between consecutive timed tokens; v5 MEASURED 2.51-2.59) in [2.0, 3.2] ms
    in every build and session (H-GAP): P = 0.85.
11. every case of every build is over the strict 7,597,480 B tier as measured (instrumentation included; smallest margin g3l2
    `p5_steady` +63,320 B, as v5): P = 0.9.
12. SRAM telemetry payload (`telemetry.txt` bytes) <= 18,264 B (v5 max with 6 cases; v6 runs 2) in every session: P = 0.85.

## What it would change

- CDB1 near 767 / CDB2 near 783 ms (1.30 / 1.28 tok/s) with the hold, before the real Engram v2 compute (SIM up to +26 ms): both
  scale-ups fit the 1.0-1.5 tok/s band with ~200 ms headroom; the S1 pick is then decided by quality (t64-lead's CDB1/CDB2
  verdicts), and an equal-cost comparison is fair (16 ms apart).
- g3l3 fence wait near 28.6 ms: ~4% of CDB2's token is a 3-slot ring stall; a 4th slot (RDRAM, HYPOTHESIS ~-29 ms) is a lever
  for the loop-heavy shape only, not for the PI-bound group shapes.
- A g4l2/g5l2 miss above the interval: DMA or ISR cost grows with G (H-DMA wrong) -> re-base every PI-bound row on measured.
- A g3l3 miss: loop-2 pass cost differs from loop 1 (H-R2) or the ring stall model is wrong (fence wait item says which).
- CDB3 near 954 ms (1.05 tok/s): inside the band with no headroom for the real Engram compute; it is a stretch row only.
