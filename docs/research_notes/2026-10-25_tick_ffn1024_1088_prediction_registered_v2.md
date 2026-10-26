# Tick FFN-1024/1088 preregistration correction: primary case is p5_steady

Registered at 11:42 PM PDT on 2026-10-25, before any FFN-1024 or FFN-1088 ROM build/result. This follow-up corrects the primary timing case from `2026-10-25_tick_ffn1024_1088_prediction_registered_v1.md` to the console runner's requested `p5_steady`. The earlier commit remains unchanged in Git history. The residual models and stage-scoring rules below are unchanged in meaning; the v1 `p5_sd8_hold_steady` wall points are secondary and are not the primary registered wall predictions.

Shape: 10 blocks = 5 groups x 2 layers x 2 loops, width 512, fast PI, real Engram build, steady-state case `p5_steady`; compare FFN widths 1024 and 1088 against width 1344. No console was used.

## Provenance

- Tick source revision: `71d6a14541631a6634485345d1d0dc517cc9d24f`.
- Command: `PYTHONDONTWRITEBYTECODE=1 nice -n 10 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.event_sim.predict --shapes /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/prediction-1024-1088/shapes.csv --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/prediction-1024-1088/out`.
- Input SHA-256: `80a18e53b37db503fe51c3802a539706b215dfffc6fa60d664d582811b49ca31`.
- Output SHA-256: `054276e5f31f1fe0d4d0e73fb6307db79258a2abfce7b0ddae0abf33c460eade`.
- Tick bands are source-derived sensitivity ranges, not confidence intervals. Tick emits no CPU-busy interval.

## Primary registered prediction (SIM-TICK, p5_steady)

| FFN width | intermediate footprint (4 B/column) | ms/token | Tick band | Tick CPU busy ms | tok/s | paired delta from 1344 |
|---:|---:|---:|---:|---:|---:|---:|
| 1344 control | 5,376 B | 822.460469 | 813.327844–833.294620 | 355.230357 | 1.216 | 0 |
| 1024 | 4,096 B | 719.682560 | 690.681999–748.683121 | 327.822475 | 1.390 | -102.777909 ms (-12.50%) |
| 1088 | 4,352 B | 740.198475 | 710.377277–770.019673 | 333.304021 | 1.351 | -82.261995 ms (-10.00%) |

1024 and 1088 are extrapolated. The 1344 control is held-out validated. The bands are not CIs. The console runner's measured stage table for these widths was not read before this registration.

## CPU-stage residual predictions and scoring

Use `r_s(w) = measured CPU-owned stage s ms/token - current Tick CPU-owned stage s ms/token` and `R(w) = sum_s r_s(w)`. Preserve and report each CPU stage residual and its sum, with the runner's identical stage boundaries and both steady repetitions. Do not assign CPU residuals to GEMV/RSP, PI, or non-CPU stages; do not infer stage residuals from total token time.

Prior Tick/console comparisons used the same p5_steady trace-stage measure: aggregate CPU-stage residuals were +1.91 ms at 1344, -0.31 ms at 1152, and -7.82 ms at 960. The 4,096 B intermediate footprint remains an untested cache hypothesis.

| Model | 1024 expected `R` | 1088 expected `R` | Rule |
|---|---:|---:|---|
| Smooth | -5.32 ms | -2.81 ms | Linear interpolation of the 960 and 1152 residuals; apply only to the CPU-stage residual. |
| Step at 4 KiB | -7.82 ms | -0.31 ms | Use the 960 residual for footprint `<= 4,096 B`, the 1152 residual above it. |

These are SIM-based diagnostic residual projections. They do not change the primary SIM-TICK wall points above. Tick has no CPU-busy bands to register.

## Fixed outcome table

Use a ±2 ms discriminator on aggregate CPU residuals and publish exact unrounded stage residuals and run spread in every case.

| Observed result | Interpretation fixed before the run |
|---|---|
| 1024 within ±2 ms of -5.32 and 1088 within ±2 ms of -2.81, with gradual CPU-stage changes | Supports the smooth model; these points do not support a 4 KiB step. |
| 1024 within ±2 ms of -7.82 and 1088 within ±2 ms of -0.31, with the change on CPU stages | Supports a step around the 4 KiB footprint. A cache cause still needs the cache simulation and layout evidence. |
| Residuals are similar, near zero, or outside both model envelopes | Neither model explains the result; keep the raw table and do not fit a curve to two points. |
| Aggregate matches but the stage vector moves the change to non-CPU work, or CPU stages do not sum to `R` | Reject that attribution and check stage boundaries before revising Tick. |
| Either wall mean is outside its registered Tick band | Refutes that point forecast for this probe; preserve the physical result and identify the responsible stage/resource. |

The test is limited to one shape, one console, fast PI, and steady state. It does not establish general VR4300 cache timing or validate other group/loop geometries. The 960/1152/1344 points are residual-model calibration observations; widths 1024 and 1088 remain held out until scored against this note.
