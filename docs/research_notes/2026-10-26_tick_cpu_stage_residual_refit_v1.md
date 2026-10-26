# Tick CPU-stage residual refit and preregistered-width rescore

CPU-only audit of the registered F1024/F1088 result. Physical timings below are `MEASURED-PHYS`; event-simulator values are `SIM-TICK`. No physical console, GPU, WRX80, or host-model session was used for this audit.

## Data and independent reproduction

The preregistration is `2026-10-25_tick_ffn1024_1088_prediction_registered_v2.md` (commit `795a4b74846c0cc7ac3b076c8d6b1f044c1a218e`). The console runner's formal result is `2026-10-26_tick_ffn1024_1088_console_result_v1.md` (runner worktree commit `79b574df`). I re-read the strict-pass raw captures and recomputed the scores locally.

| FFN | Strict-pass capture IDs |
|---:|---|
| 960 | `20261025T190748Z_f960_r1`, `20261025T191409Z_f960_r2` |
| 1024 | `20261026T071416Z_f1024_r1`, `20261026T073426Z_f1024_r2` |
| 1088 | `20261026T072050Z_f1088_r1`, `20261026T072738Z_f1088_r2` |
| 1152 | `20261025T183228Z_ap_r1`, `20261025T183929Z_ap_r2` |
| 1344 | `20261026T070636Z_ctrl_r1`, `20261026T074101Z_ctrl_r2` |

All captures are under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_aprime/`; the raw payloads stay private and outside Git. I used `codesign/tools/score_sol10_v3_predictions_v1.session_metrics` for the frozen-band wall metric, parsed each capture's `T64BENCH,E2E_STAGES` telemetry for the registered stage score, and re-ran the existing `calibration._read`, `_main_sequence`, `_classify`, `freeze_shape` B calibration, and `capacity.scale_dense_calibration` logic for exclusive CPU work. The Tick calibration inputs are the three allowed `p5_steady` sessions `20261022T104303Z_g5l2_real_s1`, `20261022T105934Z_g5l2_real_s3`, and `20261022T110609Z_g5l2_real_s4`.

## Rescore of the registered wall points and stage outcome

The sensitivity-band score is the mean of `TOKEN_BEG` periods 1 and 2 from each strict-pass trace, as `session_metrics` defines it. The separate runner-note values are the per-run `E2E_TOK` decoded-token metric; they are useful telemetry, but are not the frozen-band metric. Every trace-wall mean below is inside its registered SIM-TICK band.

| FFN | SIM-TICK point (ms/token) | registered band | MEASURED-PHYS trace wall mean | trace-wall point error | separate E2E_TOK mean |
|---:|---:|---:|---:|---:|---:|
| 1344 control | 822.460469 | 813.327844–833.294620 | 823.700821 | +1.240352 | 821.280363 |
| 1024 | 719.682560 | 690.681999–748.683121 | 713.771509 | −5.911051 | 710.911488 |
| 1088 | 740.198475 | 710.377277–770.019673 | 739.569888 | −0.628587 | 737.328192 |

Using the registered trace-wall metric, the paired residuals against the 1344 control are −7.151403 ms at 1024 and −1.868939 ms at 1088. The runner note's E2E_TOK point errors are −1.180107, −8.771072, and −2.870283 ms at 1344, 1024, and 1088; its paired residuals are −7.590965 ms and −1.690176 ms. Both score sets keep the widths inside their bands; the metrics must stay separate.

The raw E2E_TOK stage records independently reproduce the runner's ten-stage residual sums: +2.836485 ms at 1344, −1.043749 ms at 1024, and +4.175872 ms at 1088. The registered expectations were smooth −5.32/−2.81 ms and 4 KiB step −7.82/−0.31 ms for 1024/1088. Neither model matches the recorded ten-stage sums.

There is a metric mismatch in the preregistration's endpoint rationale: the 960 (−7.816192 ms) and 1152 (−0.313072 ms) values used to construct the smooth and step expectations are strict CPU-busy residuals, not sums of the ten `E2E_STAGES` CPU-stage counters. The +1.91 ms 1344 anchor in the earlier F960 result was strict CPU busy as well. Re-parsing the ten stage counters with the registered Tick baseline gives −0.700451 ms at 960, +4.865189 ms at 1152, and +2.836485 ms for the current 1344 control pair. The original outcome is preserved above; these corrected endpoints are a diagnostic, post-registration re-interpretation, not a replacement prediction. They would imply smooth +1.154762/+3.009976 ms or a 4 KiB step −0.700451/+4.865189 ms at 1024/1088. The original registered score therefore fails its own stage-sum interpretation, and its CPU-busy anchors should not be treated as stage-sum data.

## What the counters include

| Counter | Included work | Overlap, omission, or double-count rule |
|---|---|---|
| Strict `trace.engines.CPU.busy_ms` | Aggregate CPU-busy intervals over four timed tokens in each capture. | Includes CPU work in callbacks whose stages were omitted from the registered ten-stage sum. It is compared here with Tick CPU busy measured over two steady tokens, so its residual is a different window and is not a clean additive closure. |
| Registered ten-stage `T64BENCH,E2E_STAGES` sum | The ten named CPU-side stage counters listed in the preregistration, averaged over four tokens per physical capture. | Omits `gemv`, `head`, `akey`, and `aval` callback CPU work. Stage spans are not resource-exclusive wall time; adding them to CPU/RSP/PI counters would double-count concurrent service or waits. |
| Raw exclusive stage work | All 14 stage labels, from `main` event gaps after dependency waits are zeroed and ISR overlap is subtracted. | CPU work within the four omitted callback-stage labels is retained. Cache work and un-attributed CPU gaps are separate categories, not folded into the named-stage sum. |
| Tick exclusive categories | Same stage/cache/un-attributed partition applied to the four-token generated calibration program. | Tick CPU-busy residual uses the simulator's two-token steady interval; category residuals use four-token totals. No cause is assigned to the remaining closure. |

`E2E_STAGES` timers around RSP-backed callbacks can span CPU submit/poll/unpack code and RSP wait intervals. Those wall spans can overlap RSP/PI service; summing them with engine busy counters would double-count time. The strict CPU aggregate includes all callbacks but does not identify stage ownership. The all-stage exclusive parser narrows the gap, but does not make the registered wall-stage sum identical to CPU busy.

| Width | All 14 exclusive stage residuals summed | Cache CPU residual | Un-attributed CPU residual | Strict CPU-busy residual | CPU-busy minus (stage + cache + un-attributed) |
|---:|---:|---:|---:|---:|---:|
| 960 | −6.897307 | −0.410431 | +0.295693 | −7.816192 | −0.804147 |
| 1024 | −6.879149 | −0.368963 | +0.362747 | −7.517661 | −0.632296 |
| 1088 | −0.847869 | −0.709437 | +0.084744 | −2.101347 | −0.628784 |
| 1152 | +0.312448 | −0.556976 | +0.571517 | −0.313072 | −0.640061 |
| 1344 | +0.842189 | +0.008267 | +0.359648 | +0.584131 | −0.625973 |

For 1024 and 1088, raw strict busy is 320.304813 and 331.202675 ms/token across all four tokens. Tick busy is 327.822475 and 333.304021 ms/token across its two-token steady window. The window mismatch, omitted registered callback stages, and overlapping wall spans mean the −6.47 ms / −6.28 ms differences between ten-stage sums and CPU-busy residuals are not evidence of a cache cost. The near −0.63 ms remaining closure in the exclusive accounting is still unidentified.

## Quant and epilogue residuals

The registered stage telemetry gives quant residuals of +1.682565 ms at 1024 and +2.614539 ms at 1088; epilogue residuals are −2.474088 ms and −1.514765 ms.

Source inspection provides a plausible composition explanation, not a measured sub-operation attribution. `e2e_core.c:196–201` implements `linear()` by timing `quantize(x, m->cols, q)` as `S_QUANT`; FFN down-projection input width varies with `E_F`, while output projection and Engram projections use fixed-width inputs. Tick scales the aggregate `quant` stage with width in `capacity.py:96–99`, so a single proportional factor also scales fixed-width quantization work. This can underpredict quant work at narrower widths. The observed +1.68/+2.61 pattern is not monotonic in width, so this mechanism does not account for the exact residual sizes.

`e2e_core.c:166–193` times row-wise q6-to-float conversion as `S_EPI` over `m->rows`. FFN gate/up GEMV rows vary with width, while most attention/projection rows stay fixed. Tick keeps the whole epilogue stage at the F1344 calibration, so it can overpredict narrower widths, consistent with the negative 1024/1088 residuals. The stage has no recorded operation-level split, so the exact fixed/variable contributions remain unmeasured.

No D-cache or I-cache time cost is fitted. The aligned D-cache profile is diagnostic only; the 64-byte raw-buffer alignment limits the sweep to 128 valid phases, as documented in `2026-10-26_tick_ffn_dcache_profile_v1.md`. Tick has no dynamic I-cache sequence and the I-cache remains unweighted.

## Per-stage fit and held-out scores

Targets are raw all-stage exclusive CPU residuals `MEASURED-PHYS − SIM-TICK`, in ms/token. Fit widths are 1344, 1024, and 1088; widths 960 and 1152 are excluded from fitting. Each stage independently selects the lowest training SSE among fixed, linear, and a step at 1024 (the 4,096-byte footprint boundary). Ties prefer fixed, then linear, then step. The complete candidate SSEs are shown; no confidence intervals are implied by three fit points.

| Stage | R1344 | R1024 | R1088 | SSE fixed | SSE linear | SSE 4 KiB step | Selected model and parameters |
|---|---:|---:|---:|---:|---:|---:|---|
| act | −0.226811 | −2.051805 | −0.154096 | 2.312398 | 1.398334 | 0.002644 | step: ≤1024 −2.051805; >1024 −0.190454 |
| afin | +0.046067 | +0.201928 | +0.215965 | 0.017785 | 0.001217 | 0.014433 | linear: at 1152 +0.154653; slope −0.000537524/column |
| akey | −0.011205 | +0.218464 | +0.199629 | 0.032518 | 0.000437 | 0.022226 | linear: at 1152 +0.135629; slope −0.000747960/column |
| aquant | −0.045843 | −0.074901 | −0.219933 | 0.017395 | 0.013544 | 0.015154 | linear: at 1152 −0.113559; slope +0.000259161/column |
| asoft | +0.572864 | +0.013043 | +0.238691 | 0.158663 | 0.007693 | 0.055836 | linear: at 1152 +0.274866; slope +0.001622561/column |
| aval | +0.106005 | +0.088331 | +0.160163 | 0.002802 | 0.002776 | 0.001467 | step: ≤1024 +0.088331; >1024 +0.133084 |
| embed | +0.082989 | +0.266368 | +0.672445 | 0.181995 | 0.116685 | 0.173729 | linear: at 1152 +0.340601; slope −0.001067203/column |
| epilogue | −0.059771 | −2.787203 | −1.825136 | 3.826991 | 0.103297 | 1.558257 | linear: at 1152 −1.557370; slope +0.008058291/column |
| gemv | +0.043840 | −3.954440 | −3.205189 | 9.034604 | 0.001512 | 5.278096 | linear: at 1152 −2.371930; slope +0.012550881/column |
| head | +0.019315 | +0.029216 | +0.012581 | 0.000140 | 0.000128 | 0.000023 | step: ≤1024 +0.029216; >1024 +0.015948 |
| kvstore | −0.157400 | −0.045133 | +0.026608 | 0.017203 | 0.005281 | 0.016929 | linear: at 1152 −0.058642; slope −0.000455961/column |
| norm | +0.524043 | −0.254635 | +0.568995 | 0.428908 | 0.265525 | 0.001010 | step: ≤1024 −0.254635; >1024 +0.546519 |
| quant | −0.135235 | +1.533957 | +2.500115 | 3.554909 | 1.005946 | 3.472533 | linear: at 1152 +1.299612; slope −0.006667114/column |
| rope | +0.083331 | −0.062339 | −0.038707 | 0.012224 | 0.000018 | 0.007447 | linear: at 1152 −0.005905; slope +0.000461357/column |

Each holdout cell is predicted / actual / error (ms/token):

| Stage | 960 predicted / actual / error | 1152 predicted / actual / error |
|---|---:|---:|
| act | −2.051805 / −1.393299 / −0.658507 | −0.190454 / −1.201200 / +1.010747 |
| afin | +0.257858 / +0.225224 / +0.032634 | +0.154653 / +0.232232 / −0.077579 |
| akey | +0.279238 / +0.307421 / −0.028183 | +0.135629 / +0.014789 / +0.120840 |
| aquant | −0.163317 / −0.249189 / +0.085872 | −0.113559 / −0.241701 / +0.128142 |
| asoft | −0.036666 / +0.552544 / −0.589210 | +0.274866 / +0.453792 / −0.178926 |
| aval | +0.088331 / +0.067000 / +0.021331 | +0.133084 / +0.218555 / −0.085471 |
| embed | +0.545504 / +0.021085 / +0.524418 | +0.340601 / +0.487765 / −0.147164 |
| epilogue | −3.104562 / −3.709243 / +0.604681 | −1.557370 / −0.209267 / −1.348103 |
| gemv | −4.781699 / −4.545875 / −0.235824 | −2.371930 / −2.554099 / +0.182169 |
| head | +0.029216 / +0.057480 / −0.028264 | +0.015948 / +0.058168 / −0.042220 |
| kvstore | +0.028903 / −0.031349 / +0.060252 | −0.058642 / −0.050843 / −0.007799 |
| norm | −0.254635 / −0.373128 / +0.118493 | +0.546519 / +0.769448 / −0.222929 |
| quant | +2.579698 / +2.210776 / +0.368922 | +1.299612 / +2.087685 / −0.788073 |
| rope | −0.094485 / −0.036755 / −0.057730 | −0.005905 / +0.247123 / −0.253028 |
| **Sum** | **−6.678423 / −6.897307 / +0.218883** | **−1.396946 / +0.312448 / −1.709394** |

Stage MAE is 0.243880 ms at 960 and 0.328085 ms at 1152; maximum absolute stage errors are 0.658507 and 1.348103 ms. The largest misses are `act`, `asoft`, and `embed` at 960 and `act` and `epilogue` at 1152. The aggregate fit is close at 960 but misses at 1152; individual errors partially cancel. No per-stage pass threshold was preregistered, so the errors are reported directly rather than converted to a new pass/fail rule.

For a separate CPU-busy diagnostic, the training-only mean residual outside all 14 stages is −0.716683 ms/token. Adding it to the predicted stage sums gives −7.395106 ms at 960 and −2.113629 ms at 1152, versus observed strict CPU-busy residuals −7.816192 and −0.313072 ms. Errors are +0.421086 and −1.800557 ms. This is not a window-matched validation because physical strict CPU busy spans four tokens while Tick busy is scored over two.

## Scope and next action

This fit covers only the existing g5l2 `p5_steady` dense source path, widths 960–1344 in 64-column increments, with the current PI/Engram build assumptions. It has three fit observations per stage and two true width holdouts; the 1152 aggregate miss and the per-stage errors limit its predictive strength. It is diagnostic and must not be used as a universal CPU timing curve. The F960 4 KiB/8 KiB physical layout contrast remains pending the console runner's result note; this report does not score that probe.
