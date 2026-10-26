# Tick FFN-1216 next-probe prediction preregistration

Registered at 2:09 AM PDT on 2026-10-26, before any F1216 ROM build or physical run. This is a CPU-generated `SIM-TICK` prediction from the committed refit checkout; no physical-console or host-model result was used.

## Configuration and provenance

- Shape: g5l2, width 512, FFN width 1216, four-byte intermediate footprint 4,864 B, real Engram, fast PI, `p5_steady`, zero state gap.
- Predictor checkout: `d0d029dd` (`fit Tick exclusive CPU stage residuals`).
- Command: `PYTHONDONTWRITEBYTECODE=1 nice -n 10 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python -m codesign.event_sim.predict --shapes /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/prediction-f1216/shapes.csv --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/prediction-f1216/out`.
- Input CSV SHA-256: `da7d31d020a275dfb02ab639072559e440417227a7010d7fe6a4ab0c0a3460b8`.
- Output `predictions.json` SHA-256: `0b99badd2804da8c87e4189ac0edadc79c7e8a5885387c9fabb5dc82c0313486`.
- Tick's frozen calibration inputs were SHA-checked by `predict.py`. PI fast uses the frozen `heldout_pifast_v2_g5l2_prediction.json` ratio; the shape calibration is the allowed g5l2 B `p5_steady` set.

## Primary registered prediction

| Measure | Prediction |
|---|---:|
| `p5_steady` wall | **781.351232 ms/token** |
| Source-derived sensitivity envelope | **749.883924–812.818540 ms/token** |
| Evidence status | `EXTRAPOLATED`; envelope is not a confidence interval |
| Throughput | 1.279834 tok/s |
| Tick binding resource | RSP |
| SIM CPU / RSP / PI busy | 344.267189 / 437.471275 / 661.604651 ms/token |

The envelope comes from the existing `predict.py` extrapolation rule `wall ± (0.213259 ms + 4% of wall)`: 3% for width extrapolation plus 1% for fast PI. It is an engineering sensitivity envelope, not a statistical interval. The prediction label is `EXTRAPOLATED` because F1216 and the combined width/fast-PI point have no matching held-out validation.

The analytic builder estimates are 15,573,504 B in ROM and 7,157,664 B RDRAM high-water; the latter is below the current 7,597,480 B strict planning tier by 439,816 B. These are estimates, not a ROM layout or physical high-water result. A real build must still verify ROM placement and RDRAM use.

## Separate CPU-stage residual projection

The committed per-stage model predicts the following raw all-stage exclusive CPU residuals at F1216. These are separate from the primary SIM-TICK wall forecast and do not add cache or I-cache time.

| Stage | Predicted residual ms/token |
|---|---:|
| act | −0.190453 |
| afin | +0.120252 |
| akey | +0.087760 |
| aquant | −0.096973 |
| asoft | +0.378710 |
| aval | +0.133084 |
| embed | +0.272300 |
| epilogue | −1.041639 |
| gemv | −1.568673 |
| head | +0.015948 |
| kvstore | −0.087823 |
| norm | +0.546519 |
| quant | +0.872917 |
| rope | +0.023622 |
| **Sum** | **−0.534451** |

The separately fitted non-stage CPU-busy residual mean is −0.716683 ms, giving a diagnostic aggregate CPU-busy residual projection of −1.251133 ms. It inherits the four-token physical versus two-token Tick busy-window mismatch documented in the residual-refit note; do not score it as a window-matched CPU-busy prediction. The primary wall point above remains unadjusted SIM-TICK.

## D-cache and scoring rules

The 4,864 B state-width footprint is above the 4 KiB boundary. The alignment-corrected SIM-D-cache profile sweeps 128 valid raw-buffer colors using 64-byte allocation alignment and `state % 64 = 32`. It reports event counts only and contributes no timing to this prediction. Tick has no dynamic I-cache line sequence, so I-cache stays unweighted.

Score any future physical F1216 run against the primary `p5_steady` trace-wall metric: mean `TOKEN_BEG` periods 1–2 per strict-pass session, aggregated as registered by `codesign/tools/score_sol10_v3_predictions_v1.session_metrics`. Report `E2E_TOK`, `E2E_STAGES`, strict CPU-busy, and RSP/PI counters as separate measures. Do not add these overlapping counters together. No F1216 ROM has been built in this task.
