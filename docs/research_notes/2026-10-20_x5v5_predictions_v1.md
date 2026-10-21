# X5 v5 held-out console run: FROZEN predictions v1 (2026-10-20 PDT, t64-codesign)

Frozen before any X5 v5 console session (no X5 v5 ROM has run on hardware or an emulator; build receipt
`2026-10-20_heldout_x5_v5_build_receipt_v1.md` build_r3 section, ROMs F1024 `792b5f0b5ff62f7f7b2865ba906ee5f2ed08b618004d0f650bedc10c52cb363a`, F1344
`3d6334cf040beb09e2d45333229e8cb9fcd7ec5b145cf61beecce0b5f60838e9`). Scoring: a point is a HIT
if the measured median of 3 sessions lies inside its 80% interval. Binary items are scored as stated. Nothing below is measured.

## Basis and labels

- **ANALYTIC phase model v2** `codesign/tools/x5v5_phase_model_v2.py` (fb853b1; output
  `2026-10-20_x5v5_phase_model_output_v1.json`): the measured X5 v4 structure (3872ed4) with no fitted gap: load L2 issued at the
  token boundary, L3 slot-gated on layer-pass 2, last-token tail empty, a sc64aux_poll PI stall at each step boundary (libdragon
  `io_read` spins on PI_STATUS&3, checked in the build's own libdragon.a), and a steady-state mode (4 timed tokens at positions
  124-127 with head, next-token loads queued; `steady_ms` = mean of tokens 1 and 2). Calibrated **in-sample** on the X5 v4 captures
  (largest |residual| over the 7 v4 cases 0.13%); prefill per-step wall time (not a calibration input) within 0.8 ms.
- **Interval rule** (fixed in the model before this file): point +/- max(2 x 0.13%, 1.5%), widened to cover a structural sweep
  (hold job at the pass-1 deadline, steady entry phase, ISR/poll cost x0/x2, step overhead 2/10 ms, DMA +/-0.1 ms, CPU x0.99/1.01, SD
  job-time variant, prefill scaling). **Dropped from the sweep:** `steady_poll_between_tokens`, because between steady windows build_r3's `x5v5_main.c:842-874`
  runs only `w7_window_close_p5` (prints only on a latched error), the 32 KB logits `memcpy` (j<3), the stage `memcpy`, array stores,
  `memset`, `sd_stats_reset` and `w7_window_begin`: no `sc64aux_poll` and no `sample_heap` (ROM structure, not a measurement). With it the deferred_steady intervals were [480.5, 522.1] / [568.6, 617.5].
- **Hand check** (ANALYTIC, cursor #50, from v4 traces): F1024 hold ~481.8, steady ~489; F1344 hold ~566.2, p5_steady ~560.8,
  steady ~577.7; all within 1.2 ms of the model.
- **SD job** MEASURED-PHYS basis: v4 captures (job 6.7-7.0 ms, 8 reads); **Engram stand-in** MEASURED-PHYS basis v4 2.9-3.0 ms.

## Per-case predictions (ms per decoded token, median of 3 sessions; steady cases: `steady_ms`)

| ROM | case | point | 80% interval | tokens j0-j3 (steady) | deadline_hits per timed token | sd_pi_wait ms | binding |
|---|---|---:|---|---|---|---|---|
| F1024 | `p5` | 471.8 | [464.7, 478.8] | - | 0 | 0.0 | CPU |
| F1024 | `p5_sd8_deferred` | 522.3 | [514.5, 530.2] | - | 1 | 40.6 | CPU |
| F1024 | `p5_sd8_hold` | 481.4 | [474.2, 488.7] | - | 0 | 0.0 | CPU |
| F1024 | `p5_steady` | 471.6 | [464.5, 478.6] | 471.2 / 471.5 / 471.6 / 471.8 | 0 0 0 0 | 0.0 0.0 0.0 0.0 | PI PI PI CPU |
| F1024 | `p5_sd8_deferred_steady` | 487.8 | [480.5, 495.1] | 521.9 / 487.7 / 487.9 / 487.9 | 1 1 1 1 | 40.7 0.0 0.0 0.0 | CPU PI PI CPU |
| F1024 | `p5_sd8_hold_steady` | 487.8 | [480.5, 495.1] | 480.9 / 487.7 / 487.9 / 487.9 | 0 1 1 1 | 0.0 0.0 0.0 0.0 | CPU PI PI CPU |
| F1344 | `p5` | 556.2 | [547.8, 564.5] | - | 0 | 0.0 | CPU |
| F1344 | `p5_sd8_deferred` | 617.7 | [608.4, 627.0] | - | 1 | 51.6 | CPU |
| F1344 | `p5_sd8_hold` | 565.8 | [557.3, 577.4] | - | 0 | 0.0 | CPU |
| F1344 | `p5_steady` | 560.6 | [552.2, 569.0] | 555.6 / 560.6 / 560.6 / 560.6 | 0 0 0 0 | 0.0 0.0 0.0 0.0 | PI PI PI CPU |
| F1344 | `p5_sd8_deferred_steady` | 577.3 | [568.6, 585.9] | 617.3 / 577.2 / 577.3 / 577.4 | 1 1 1 1 | 51.7 0.0 0.0 0.0 | PI PI PI CPU |
| F1344 | `p5_sd8_hold_steady` | 577.3 | [568.6, 585.9] | 565.3 / 577.2 / 577.3 / 577.4 | 0 1 1 1 | 0.0 0.0 0.0 0.0 | PI PI PI CPU |

Label of every row: ANALYTIC, source `codesign/tools/x5v5_phase_model_v2.py` (fb853b1) -> `docs/research_notes/2026-10-20_x5v5_phase_model_output_v1.json`.
`p5` and the single-token SD cases time position 127 only; steady cases time 124-127 back to back. Interval rule as above.

## Derived quantities

| quantity | point | 80% interval | label |
|---|---:|---|---|
| Engram-on-SD cost in the window, hold - p5, F1024 (goal question; v4 deferred measured +50.3) | +9.6 | [+7, +16] | ANALYTIC (job ~6.8 + stand-in ~3.0; L2 done before pass 2 ends) |
| same, F1344 (v4 deferred +61.3) | +9.6 | [+7, +16] | ANALYTIC |
| steady SD cost, hold_steady - p5_steady, F1024 | +16.2 | [+10, +25] | ANALYTIC (L2' not issued at token start; job at the pass-1 deadline) |
| same, F1344 | +16.7 | [+10, +25] | ANALYTIC |
| hold window `sd_pi_wait` both widths | 0.0 ms | [0, 1] | ANALYTIC (PI idle at token start in the last-token window) |
| RDRAM high-water F1024 (all non-stub cases) | 6,911,984 single / 7,010,288 steady | [-4,096, +16,384] B around each | ANALYTIC: v4 MEASURED-PHYS 6,838,256 B + 73,728 B trace caps (+ 98,304 B steady logits); receipt build_r3 section |
| RDRAM high-water F1344 | 7,660,736 single / 7,759,040 steady | [-4,096, +16,384] B around each | ANALYTIC: v4 MEASURED-PHYS 7,587,008 B + same additions |
| SRAM telemetry payload per session | ~18.5 KB | [15, 24] KB (cap 31,936 B) | ANALYTIC: `x5v5_telemetry_budget.py` minus the 72 `X5_LAYER_BOUNDARY` lines now on USB |

## Binary predictions (probability)

- hold < deferred in the window, both widths: P = 0.95.
- |hold_steady - deferred_steady| < 2 ms, both widths: P = 0.8 (in steady state both wait for L1' and run the job at the pass-1
  deadline; the hold only changes where L2' starts).
- F1344 `p5_steady` >= 558 ms (PI-bound, 6 x 93.46 = 560.8 ms of PI per token): P = 0.8.
- hold window `deadline_hits` = 0 on the decoded token, both widths: P = 0.85.
- steady `gap_max` (largest untimed gap between consecutive timed tokens) < 0.5 ms: P = 0.8.
- every case of both ROMs strict PASS in all 3 sessions: P = 0.7.
- no session reports `T64HW,TRUNCATED`: P = 0.95.
- RDRAM high-water under each ROM's limit in every case (F1024 strict 7,597,480 B; F1344 owner stretch tier 8,357,228 B): P = 0.95.
- F1344 is over the strict 7,597,480 B limit in every case as measured (instrumentation included), but its model-relevant RDRAM
  (measured - 147,456 B trace - 98,304 B steady logits) is under it: P = 0.85.

## What it would change

- hold near +10 ms: the SD placement fix is the boundary hold; Engram-on-SD costs ~2% of the token in the window, and the G2 combo
  (COMBOnoC4, F1024) runs ~481 ms/token (2.08 tok/s) before the real Engram compute.
- steady near +16-17 ms: the per-token SD cost in real decoding is set by L1' still in flight at token start; the next lever is an
  SD service point inside pass 0 (v6, HYPOTHESIS), not the hold.
- F1344 steady near 577 ms: COMBO_C4 at ~577 + real Engram compute (SIM up to +26) = ~603 ms/token (1.66 tok/s), inside 667.
- A miss on `p5` or `p5_steady` re-bases every SD delta on the measured v5 baseline.
