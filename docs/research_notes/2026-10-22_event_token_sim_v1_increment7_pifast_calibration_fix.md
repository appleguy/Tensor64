# Tensor64 event-SIM increment 7: fast PI timing causal fix + frozen v2 held-out

**Completed:** source-driven PI/SD boundary fix, valid v1 physical diagnosis and an untouched v2 prediction freeze. **Do not inspect** any `fv2_*`/`cv2_*` capture before separate owner release; no v2 capture was opened in this increment. Invalid fast-v1 `p5_steady` likewise never opened. No console/WRX80/push/canonical edits.

## Causal diagnosis, MEASURED-PHYS vs old SIM

Authorized v1 sources only: `heldout_x5_v6_pifast/captures/{20261022T201925Z_ctrl_r1,20261022T203021Z_fast_r1,20261022T203801Z_fast_r2,20261022T204540Z_ctrl_r2,20261022T205321Z_ctrl_r3}/trace/p5_sd8_{hold,sched}_steady.csv`. Every exact input SHA is recorded in `codesign/event_sim/results/pifast_v1_causal_diagnosis.json`.

**Failed assumption:** frozen `4b85a25b` scaled PI ticks by 0.761115 while holding SD, CPU, ISR and RSP durations constant, *but incorrectly assumed the SD job still occurred at the slow-ROM RSP callback/41-ms deadline*. Specifically, the simulator omitted `stream_token_end` asserting `chain.sd_hold` **before** final norm/head, so when the faster last PI completed before token end, it erroneously began the next token's load (k+1). That false in-flight DMA forced `sd_service(true)` to spin for **27.606 ms/token (old SIM)** at the next SD deadline. The source instead suppresses that PI preload, and at `sd_token_start`, `if (!chain.pending)` runs the job immediately with reason **3**. This changes the branch, not the SD duration or CPU/RSP computation.

**Observed independent steady-token component medians** (median of all token 1/2 intervals across valid captures, ms/token; physical intervals are overlapping and not an additive wall decomposition):

| Resource/component | MEASURED-PHYS control hold | MEASURED-PHYS fast hold | old SIM fast | fixed SIM fast at PI sweep ratio |
|---|---:|---:|---:|---:|
| Wall period | **950.612** | **835.426** | **863.807** | **836.243** |
| PI busy | 932.924 | 713.101 | 710.082 | 710.062 |
| PI idle (wall−busy) | 17.716 | 122.330 | 153.726 | 126.181 |
| CPU stage work, excludes waits/ISRs | 333.792 | 334.043 | 334.514 | 334.514 |
| CPU cache work | 7.132 | 7.166 | 7.125 | 7.125 |
| CPU unattributed work | 16.672 | 16.699 | 16.577 | 16.577 |
| RSP WAIT_BEG→WAIT_END | 470.624 | 470.573 | 470.954 | 470.954 |
| PI fence blocked (physical fence total incl polling) | 115.655 | 0.088 | 0.000 plus 0.082 poll | 0.000 plus 0.082 poll |
| SD_JOB_BEG→END | 6.701 | 6.719 | 6.740 | 6.740 |
| PI ISR spans | 0.331 | 0.280 | 0.418 | 0.418 |
| **False SD_PI_WAIT** | **0.000** | **0.000** | **27.606** | **0.000** |

For sched, the matching **MEASURED-PHYS** medians are control/fast wall **950.238/835.496**, PI busy **932.970/713.099**, CPU stages **333.898/334.108**, RSP waits **470.582/470.577**, total fence **115.195/0.088**, SD **6.698/6.712**, ISR **0.348/0.278** ms/token. The fast schedule uses reason 3 at `TOKEN_BEG` + **0.040–0.041 ms**, not reason 2 at 40.9 ms; both fast runs have **zero** SD_PI_WAIT events. Valid hold/sched DMA medians over v1 fast runs are **71.30 ms/load**, control **93.32 ms/load**. This is a speed ratio **0.764055** instead of the standalone PI sweep's **0.761115**; throughput differs slightly in this runtime.

**Owner's paired v1 deltas:** hold **−115.203 ms/token MEASURED-PHYS** vs old **−87.295 SIM**, error **+27.908 ms**; sched **−114.727** vs old **−86.838**, error **+27.889 ms**. Corrected SIM at measured v1 DMA ratio: hold delta **−114.901**, remaining delta error **+0.302 ms**; sched delta **−114.444**, error **+0.283 ms**. Corrected SIM absolute fast wall **836.201** vs owner's MEASURED-PHYS fast hold **835.437** and sched **835.495** (residuals +0.764/+0.706 ms). **No fitted wall-time offset**. CPU stages, RSP and PI runs can overlap on hardware; not currently explicitly co-scheduled, deferred to increment 9.

## General source fix and historical reproducibility

`codesign/event_sim/resim.py` now asserts `held` at the final `PASS_END` for SD cases, exactly when source `stream_token_end` prevents another preload; and `TOKEN_BEG` performs `sd_service(token_start_idle)` whenever no PI is pending, prior to the token's compute. This reacts to PI service rate automatically, not any per-build or per-case constant. On slow PI, the preceding preload remains pending and previous hold/sched timing stays unchanged. Historical frozen `freeze_pifast.py` opts into `legacy_sd_boundary=True` **only to reproduce the erroneous old hypothesis** without changing its SHA. No new branch or model parameter is fitted to a specific ROM or physical wall-time observation.

Fix committed **`87042eba19883b329d495dfd9e80402b07b90b14`** at **2026-10-22 14:09:01 PDT**. **41 tests PASS** and **19 earlier A/B/C/shape/pifast frozen point re-derivations are exactly unchanged (worst relative error 0%, threshold 0.1%)**. Physical held-out accuracy gates previously accepted also remain: A sched−hold delta error **0.019883 ms/token** (limit 0.8), B delta error **0.028352** (limit 0.15), C P2G error **0.281 ms = 2.125% of delta**, C P3p **0.108 ms ≤0.25**, g4l3 shape provisional physical paired delta errors **2.0% p5 / 2.6% hold** (both below 10%) and hold wall −0.15%. No physical re-run performed.

## New locked v2 prediction, no v2 evidence read

Frozen `codesign/event_sim/frozen/heldout_pifast_v2_g5l2_prediction.json` in commit **`4071e21e2005313dd0b1069d83920d9e9fa89c16`**, **2026-10-22 14:11:22 PDT**. Its SHA-256 **`5d450d4baa3557e809849e0c6d879bfc3399e579e81a7c7bd9f0237629da5fda`** matches committed `SHA256SUMS`; the previous five freeze SHA entries unchanged. ROM manifests and own `x5v6_main.c` snapshots were read, including the v2 fast code's IRQ mask → spin on `PI_STATUS_BUSY` → write DOM1 → readback path. Fast ROM SHA prefix `50d8c135`, ctrl `df9be62b`. The PI-fast set/spin is pre-token0 and not charged to the steady token periods.

| Case | SIM ctrl v2 ms/token | SIM fast v2 ms/token | SIM fast−ctrl delta | SIM fast descriptive sensitivity band |
|---|---:|---:|---:|---|
| p5 steady **new true held-out** | **933.398** | **822.460** | **−110.938** | [813.328, 833.295] |
| SD hold | **951.103** | **836.201** | **−114.901** | [826.919, 847.261] |
| SD sched | **950.645** | **836.201** | **−114.444** | [826.919, 847.261] |

Bands are min/max over six B+stage-ROM p5/hold calibration sessions and physical PI sweep/runtime ratios; expanded by largest valid-v1 SD miss, slow-case calibration error and a further +/−1% fast wall for unmodeled higher-bandwidth RDRAM contention. **Not statistical confidence intervals.** No measurement of any v2 capture entered the point forecast, and v1 invalid p5 fast was excluded entirely.

**Still unmodeled:** physically concurrent CPU+RSP windows and their RDRAM-contention feedback (increment 9), large shape/kernel changes at high PI bandwidth, and external PI-fast timing changes beyond the observed v1 DMA ratios. All v2 numbers remain unscored until owner releases the v2 trace set.

STATUS: CONTINUE
