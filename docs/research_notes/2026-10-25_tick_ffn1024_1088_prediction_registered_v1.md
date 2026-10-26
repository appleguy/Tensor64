# Tick prediction registered before the 1024/1088 FFN probes

Registered on the predictor-fitter worktree before either target ROM/result was inspected. Portfolio lane: C (co-design and validation). This is the third width check for the same execution shape: 10 blocks = 5 groups x 2 layers x 2 loops, model width 512, fast PI, real Engram, hold policy, steady state. The 1344 control is the matching control from the prior physical batches. No physical console was used for this registration.

## Provenance and prediction command

- Tick source revision before this note: `71d6a14541631a6634485345d1d0dc517cc9d24f`.
- Command (CPU only; one thread; niced):

  ```
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.event_sim.predict \
    --shapes /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/prediction-1024-1088/shapes.csv \
    --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/prediction-1024-1088/out
  ```

- Input `shapes.csv` SHA-256: `80a18e53b37db503fe51c3802a539706b215dfffc6fa60d664d582811b49ca31`.
- Output `predictions.json` SHA-256: `054276e5f31f1fe0d4d0e73fb6307db79258a2abfce7b0ddae0abf33c460eade`.
- Evidence labels and bands below are Tick output. Bands are simulator sensitivity ranges, not confidence intervals.

## Registered baseline (SIM-TICK)

The primary prediction is the unchanged Tick `p5_sd8_hold_steady` point. It is not adjusted using the residual hypotheses below.

| FFN width | FFN intermediate footprint (4 B/column) | ms/token | Tick band | CPU / RSP / PI / SD busy ms | tok/s | paired delta from 1344 |
|---:|---:|---:|---:|---:|---:|---:|
| 1344 control | 5,376 B | 836.201 | 826.92–847.26 | 358.30 / 471.59 / 712.81 / 6.74 | 1.196 | 0 |
| 1024 | 4,096 B | 733.420 | 703.87–762.97 | 330.90 / 396.18 / 584.75 / 6.74 | 1.363 | -102.781 ms (-12.29%) |
| 1088 | 4,352 B | 753.915 | 723.55–784.29 | 336.38 / 411.26 / 610.36 / 6.74 | 1.326 | -82.286 ms (-9.84%) |

The 1024 and 1088 predictions are extrapolated. The control is held-out validated in Tick's registry. The simulator output and inputs are in the private NVM scratch path above; no target-width physical timing or stage table was read to make this registration.

## Registered CPU residual hypotheses

The previous Tick/console comparison reported aggregate CPU-stage residuals (MEASURED-PHYS minus Tick trace-stage prediction) of +1.91 ms at width 1344, -0.31 ms at 1152, and -7.82 ms at 960. The 960 note identifies the 4,096 B intermediate footprint as an untested cache hypothesis. Keep that historical observation separate from this probe's prediction.

Use the same signed residual convention at each new width:

`r_s(w) = measured CPU-owned stage s ms/token - current Tick CPU-owned stage s ms/token`

`R(w) = sum_s r_s(w)` for the complete CPU stage set reported by the runner. Report each `r_s` and `R` separately. Do not assign a CPU residual to GEMV/RSP, PI, or a non-CPU stage; do not infer a stage residual from total token time. Stage rows must use identical boundaries and the same two steady-state repetitions as the runner result. Preserve unrounded values in the analysis artifact, then report ms to 0.01.

Two aggregate residual trends are registered as competing explanations, not replacements for the baseline wall prediction:

| Model | 1024 expected `R` | 1088 expected `R` | Rule |
|---|---:|---:|---|
| Smooth | -5.32 ms | -2.81 ms | Piecewise-linear interpolation of the 960 (-7.82) and 1152 (-0.31) CPU residuals; apply to CPU-stage residual only. |
| Step at 4 KiB | -7.82 ms | -0.31 ms | Hold the 960 residual for footprint `<= 4,096 B`; use the 1152 residual above 4,096 B. Thus 1024 is on the lower-footprint side and 1088 is above it. |

These are SIM-BASED diagnostic projections from historical residuals. They do not change the registered SIM-TICK total-time predictions. The per-stage rule above prevents an aggregate match from hiding an incorrect attribution; the outcome table evaluates both the aggregate and the stage vector.

## Fixed outcome table

Compare the runner's paired target/control result and stage table against the registered baseline and residuals. A ±2 ms envelope is the preregistered coarse discriminator for aggregate residuals; publish exact residuals and run spread regardless of category.

| Observed result | Interpretation fixed before the run |
|---|---|
| `R(1024)` within ±2 ms of -5.32 and `R(1088)` within ±2 ms of -2.81, with CPU-stage residuals changing gradually | Supports the smooth residual model; the 4 KiB step is not supported by these two points. |
| `R(1024)` within ±2 ms of -7.82 and `R(1088)` within ±2 ms of -0.31, with most of the change on CPU-owned stages | Supports a step around the 4 KiB intermediate footprint; a causal cache explanation still requires the cache simulation and code/data layout evidence. |
| Both residuals are within ±2 ms of one another, near zero, or outside both model envelopes | Neither registered trend explains the result. Preserve the raw table; do not fit a new curve to these two points alone. |
| Aggregate residuals match a model but the per-stage vector places the effect in non-CPU stages, or CPU-stage sums fail to reproduce `R` | Attribution failure: reject that mechanism even if total timing happens to match. Recheck boundaries and source data before changing Tick. |
| A target total lies outside its Tick band | The point forecast is refuted for this probe; keep the physical result and Tick prediction separate, then classify which stage/resource accounts for the miss. |

## Limits

This registration covers one shape, one console, fast PI, hold policy, and steady state. It tests whether the prior CPU-stage residual below width 1152 is smooth or changes around a 4,096 B intermediate footprint; it does not establish general VR4300 cache timing, validate other group/loop geometries, or justify fitting Tick to these two widths. The three earlier widths are calibration observations for the residual hypotheses, so neither target width is held-out training data until it has been scored against this note.
