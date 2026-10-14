# Simulator recalibration and first honest held-out validation (2026-10-14)

Labels: **MEASURED-PHYS** (physical N64 + SC64, CP0 Count), **SIM** (this stage model), **ANALYTIC** (arithmetic). Follows `2026-10-14_simulator_accuracy_audit_v1.md`.

## What was built (SIM)
`codesign/tools/e2e_stage_model_v1.py` (`calibrate` / `predict` / `score`). It is a per-stage primitive model for the e2e decoder family, not a change to the Chakra scheduler: the Timeloop/Chakra scheduler's 8 primitives were not re-fitted and remain unvalidated at production shapes (U12/U13 still unrun). Primitives, each coefficient x analytic work count: scaled INT4 GEMV (ms/MAC + ms/output-row, exact solve from body and 8192x512 head), activation quant (ms/element), epilogue (body vs head per row, separated by prefill-vs-decode), RMSNorm+residual (per block), RoPE (per head), K/V dots (per attention call), softmax (alpha + beta*context, 10 points, max residual 0.0006 ms/call), SwiGLU+residual (per element, split by Sol3 per-element ratio), argmax/embed/kvstore constants. Table: `2026-10-14_simulator_recalibration_primitives_v1.json`.
Validated ranges: FFN 1024, loops 4, ctx 5..42; GEMV shapes 512x512, 128x512, 1024x512, 512x1024, 8192x512.

## Calibration provenance
- TRAINING only: e2e L30 `hw_run2/e2e_strict.json` (sha256 in table; ROM `facb092f...`), 5 prompts x 32 tokens, MEASURED-PHYS at nominal 46.875 MHz.
- Independent cross-check only: Sol3 v2 per-matrix telemetry (ROM `0d42cd30...`). Agreement: quant 52.8 vs 53.5 ticks/element (1.2%), SwiGLU/residual ratio used for the act split. Stage accounting differs between builds (e.g. K dots 33k vs 84k ticks/call) so Sol3 is not pooled into the fit; the Sol3 resident v1 epilogue (262 cycles/partial) is superseded by the RSP epilogue.
- Ingestion format is the strict-JSON stage_ms_per_decode/prefill_token record; `2026-10-14_kernel_telemetry_schema_v1.md` did not exist at build time, so adapt `calibrate()` if Sol defines it.
- Count calibration (idle AUX, same locked session, after capture): **46,875,434.3 Hz** (+9.27 ppm vs nominal; bounds 46,872,937 - 46,877,760; accepted). Real ms = nominal ms x 0.99999073. Evidence `hw_run1/count_calibration.json`, id `t64:count_calibration:v1:986ccd0d35e3e70927daaf13`. The factor is below any residual here; all numbers below stay on the nominal basis, identical for training and held-out. Not bound to hardware identity (the e2e ROM has no schema-19 payload); an earlier control-ROM calibration gave +4.6 ppm.

## Held-out experiment
Same decoder code, config-only change: **6 loops (18 passes/token), FFN 1536**, synthetic seeded-Gaussian weights (6.76 MB blob, seed 6150614; timing and numerical self-check only, no quality claim), same 5 prompts x 32 tokens. Source commit `fc0cb0f` (adds `-DE_F_CFG/-DE_LOOPS_CFG`; defaults still bit-exact vs sim on L30).
- **Frozen prediction: `2026-10-14_simulator_heldout_prediction_FROZEN_v1.json`, committed at git SHA `624f5a8fbc91dac9c660b49077adf44ee6637799` before the ROM was built or run** (frozen 2026-10-14 ~22:05Z; ROM built after, `t64rom1:e2ebec415735e4322f6b0ff`, SHA256 `6698106f...5b42`).
- Self-check: numpy sim vs portable C core bit-exact (5/5 prompts) pre-build; physical strict SRAM verify `accepted_bit_exact`, all 160 token ids and logit CRCs equal the sim, guards passed. Run 2026-10-14 22:09-22:13Z under the SC64 lock, passive completion, no AUX/SRAM polling during execution; SRAM sha256 `656fc98c...d5d6`; evidence (private) `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_heldout_L6F1536_v1/hw_run1/`.

## Residuals (decode, mean per token; pred - meas)/meas; 80% intervals were set before the run)
| Stage | Pred ms | 80% PI | MEASURED-PHYS ms | Resid | In PI |
|---|---|---|---|---|---|
| act (SwiGLU+resid) | 93.74 | 84.13 - 103.35 | 78.45 | +19.5% | **NO** |
| afin | 3.08 | 2.88 - 3.28 | 3.67 | -16.2% | **NO** |
| akey | 32.21 | 30.56 - 33.86 | 32.19 | +0.1% | yes |
| aquant | 12.08 | 11.30 - 12.85 | 12.06 | +0.2% | yes |
| argmax | 1.86 | 1.79 - 1.93 | 1.86 | +0.0% | yes |
| asoft | 17.47 | 16.35 - 18.59 | 17.25 | +1.3% | yes |
| aval | 22.55 | 21.40 - 23.71 | 22.56 | -0.0% | yes |
| embed | 0.51 | 0.49 - 0.53 | 0.52 | -0.2% | yes |
| epilogue | 58.23 | 54.50 - 61.96 | 51.49 | +13.1% | **NO** |
| gemv | 607.59 | 576.44 - 638.73 | 598.86 | +1.5% | yes |
| head | 48.85 | 46.97 - 50.73 | 48.81 | +0.1% | yes |
| kvstore | 1.04 | 1.00 - 1.08 | 1.02 | +1.5% | yes |
| norm | 16.39 | 15.34 - 17.44 | 16.05 | +2.1% | yes |
| quant | 77.67 | 72.70 - 82.65 | 79.24 | -2.0% | yes |
| rope | 6.72 | 6.29 - 7.15 | 6.70 | +0.3% | yes |
| **ms/token** | **999.99** | **957.9 - 1042.0** | **971.48** (1.029 tok/s) | **+2.9%** | **yes** |
| RDRAM accounted high-water | 7,581,056 B | 7,572,864 - 7,589,248 | 7,581,024 B | +32 B | yes |

Score file: `2026-10-14_simulator_heldout_score_v1.json`. 12 of 15 stages and both headline quantities fell inside their intervals. Per-prompt ms/token predicted 998.2-1001.6 vs measured 969.7-973.0 (all +2.7 to +3.0%).

## Interpretation and caveats
- Honest result: whole-token prediction +2.9% (inside the PI) at 2.05x the MACs of the training shape, versus -25% to -27% for the earlier agent worksheets in the audit. GEMV (+1.5%), quant, attention RSP dots, softmax (context scaling), head, norm, RoPE and memory are all within ~2%.
- Three stage misses, all CPU element loops: SwiGLU/residual 19.5% over (per-element cost fell from 3.30 us to ~2.7 us), epilogue 13.1% over, `afin` 16% under (0.6 ms absolute). Their errors partly cancel in the total, so the token-level pass overstates per-stage skill. Cause is NOT established. Hypothesis only: data-dependent FP cost (trained vs synthetic activations, e.g. denormal/flush paths) or cache behaviour at 1536-wide arrays; test by running the trained-like activation distribution or a counter-instrumented rerun.
- Limits: held-out differs from training only in loop count and FFN width of the same code, same console, same prompts, synthetic weights. It validates count-scaling of calibrated primitives, not generalization to new kernels or architectures (MoE, streamed weights, engram, other attention). The interval widths are judgment priors (floors 3-8%, decomposition spread, 2% common term), not fitted; one run cannot validate their 80% coverage. The scheduler itself is still unvalidated.
- Recommended next: refit act/epilogue with both datasets and re-test on a third shape (e.g. loops 5, FFN 1280) with a frozen prediction; keep the optimism guard (earlier worksheet bias was optimistic, this run's token-level bias was +2.9% pessimistic).
