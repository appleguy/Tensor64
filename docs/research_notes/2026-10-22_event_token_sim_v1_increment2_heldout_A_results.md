# Event token simulator v1, held-out A acceptance (2026-10-22)

**STATUS:** Acceptance 3 PASS, genuine counterfactual re-simulation, 3 strict-PASS physical sessions. Reviewer: t64-codesign. Implementation branch `agent/codesign-eventsim`, never pushed. No N64 console, WRX80, or canonical checkout writes.

## Frozen-before-read evidence

- The first artifact was committed **before any scheduled CSV/JSON was opened**: commit `289915525841cf80602b56d6d026a5f6cc58ed80`, **2026-10-22 11:16:19 PDT**.
- `codesign/event_sim/frozen/heldout_a_stage_sched_prediction.json`, SHA-256 **`a7a81fe07c5545dcb93b4d0368d1625e4033f8492792b85827690c5a89146f99`**; matching committed `codesign/event_sim/frozen/SHA256SUMS`.
- Calibration inputs were only each of the three SOL10 `captures_stage_boundary/<session>/trace/p5_steady.csv` and `p5_sd8_hold_steady.csv` captures, whose exact paths and hashes are embedded in the frozen artifact. No sched or A2 capture used for calibration or scheduling.
- Repro: `python -m codesign.event_sim.freeze_a` checks in-sample error and writes frozen artifacts; `python -m codesign.event_sim.score_a` first verifies frozen commit bytes and SHA before opening held-out captures. **Never rerun freeze after opening held-out data when assessing original experiment**; committed blob is authority.
- Host test gate: **27 passed in 5.07 seconds** (SIM synthetic, trace-anchored, and predictive tests), `<venv>/bin/python -m pytest codesign/event_sim -q`.

## Mechanism: actual re-simulation, not issue-time replay

- SimPy 4.1.2, integer CP0, priority-complete/ISR/CPU/issue. CPU program order derived from calibration traces; medians of 3 sessions' per-static-instruction durations, including explicit **`cpu_unattributed_gaps`** for loop overhead and polls. CPU stage/cache work is classified exclusively, so RSP waits aren't counted as stage computation.
- Main-thread calibrated **four-token CPU work**: baseline **66,784,107 ticks** (unattributed **2,543,859**, stage **62,836,961**, cache **1,403,287**); hold/scheduled **67,365,935 ticks** (unattributed **3,111,221**, stage **62,842,713**, cache **1,412,001**). Values are **SIM duration inputs** from permitted MEASURED-PHYS traces; they aren't guest cycle-level CPU utilization.
- RSP starts at max(submission time, FIFO availability), CPU blocks until completion. Threshold for genuine RSP wait: **10,000 CP0 ticks** (0.2133 ms), all observed RSP commands passed; none required flagged unwaited upper bound. RSP kind medians for hold **kind 0=242,472; 1=33,122; 2=33,118; 3=185,780 ticks** (full median/spread in JSON). Individual command-identity/geometry-conditioned medians avoid conflating short and long GEMVs of kind 0.
- Weight PI duration medians grouped by `load % 10` for 5 groups × 2 layer sizes; 3-slot ring release by pass retirement. Completion ISR costs calibrated median **1,922 ticks**; synchronous SD job median **315,456 ticks** (range 310,897 to 322,837). All measured spreads are in the frozen JSON.
- Initial no-SD baseline weight load 1242 was already in flight before TOKEN_BEG; only its allowed baseline **remaining completion time** was calibrated, not its unknown issue timestamp.
- Weight PI issue times are **generated** by resource dependencies and slot/free/hold state. A synchronous SD job prevents CPU progression and blocks the cart, so the subsequent PI issue slips. The scheduled stage-check callback moves SD into an earlier idle PI gap; its CPU displacement affects next PI availability and subsequent fence waits.
- **ROM semantic discrepancy explicitly preserved:** `FENCE_BEG/END` waits for `finalized`/LOADED; `CACHE_END(4)` transitions slot to READY. Requiring READY *before* the fence would circularly wait on the cache operation that follows the fence. The model gates pass consumption on READY, and fences on LOADED. See `x5v6_main.c` `chain_cache_finalize`/`stream_prepare` and `x5v6_trace.h` EV_SLOT.

## In-sample gates, frozen SIM

| Case | SIM ms/token | MEASURED-PHYS range across 3 sessions | Largest relative in-sample error |
|---|---:|---:|---:|
| p5_steady | 933.347477 | 933.1536–933.18599 | 0.0208% |
| p5_sd8_hold_steady | 951.327659 | 951.165717–951.223083 | 0.0170% |

Both are far inside the mandatory **0.5%** gate; independently re-simulated without observed PI issue times, measured fence durations, or held-out scheduling times.

**Frozen SIM prediction:** sched **943.331339 ms/token**, hold **951.327659**, **sched−hold = −7.996320 ms/token**. Empirical calibration sensitivity band **[−8.230763, −7.775019] ms/token**, constructed from the 3 individually calibrated SIM deltas expanded by the largest absolute baseline/hold in-sample residual; **not** a statistical confidence interval.

## Held-out A, MEASURED-PHYS, opened after freeze commit

All 3 capture `strict.json` statuses `passed=true`. Physical metric = mean of `TOKEN_BEG` periods 1→2 and 2→3 per capture; median paired delta across sessions. This is **not** window/4.

| Physical SOL10 stage session | HOLD ms/token | SCHED ms/token | SCHED−HOLD ms/token |
|---|---:|---:|---:|
| `20261022T155408Z_g5l2_stage_s1` | 951.181120 | 943.240416 | −7.940704 |
| `20261022T160240Z_g5l2_stage_s2_attempt1` | 951.223083 | 943.237792 | −7.985291 |
| `20261022T161111Z_g5l2_stage_s3_attempt1` | 951.165717 | 943.189280 | −7.976437 |

**MEASURED-PHYS median delta: −7.976437 ms/token**; **SIM frozen delta −7.996320**, signed SIM−PHYS **−0.019883 ms/token**; absolute error **0.019883 ms/token**, about **0.25% of the measured effect**, passing **≤0.8 ms** tolerance. ANALYTIC −11.646 missed by ~3.670 ms; the event SIM reduces this discrepancy without held-out fitting.

## Displaced operations, independent physical measurements vs SIM attribution

Medians below aggregate the **6 steady token periods** (2 each × 3 sessions). Independent category medians need not sum exactly to wall.

| Source | Span or event | HOLD | SCHED | SCHED−HOLD |
|---|---|---:|---:|---:|
| MEASURED-PHYS | SD job start, ms after token begin | 41.059 | 30.138 | **−10.920 ms earlier** |
| MEASURED-PHYS | Next weight PI load index 2 issue, ms after token begin | 47.769 | 36.874 | **−10.895 ms earlier** |
| MEASURED-PHYS | Fence for weight load index 3, ms wait | 22.887 | 14.987 | **−7.900 ms** |
| MEASURED-PHYS | All ring fences, ms/token | 113.671 | 105.582 | **−8.089 ms** |
| MEASURED-PHYS | RSP wait, ms/token | 470.627 | 470.643 | +0.016 ms |
| SIM | All ring fence blocking, ms/token | 113.785 | 105.830 | **−7.955 ms** |

Measured other fence index changes are small: index 5 **−0.107 ms**, index 7 **−0.044 ms**, index 9 **−0.021 ms**, with remaining differences near zero. These are **per-index independent medians**, not additive exact critical-path decomposition. The SD service itself is not made cheaper: it moves into the stage callback, so summing raw `STAGE_BEG/END` wall spans would double-count it as stage compute. The physical RSP blocked time barely moves.

**Interpretation:** Earlier SD service advances the subsequent PI by ~10.9 ms, removing ~8 ms of exposed CPU fence stall at later load index 3. The analytic SIM omitted the synchronous CPU+cart displacement and subsequent slot/fence timing. Its −11.646 ms estimate was too optimistic; the frozen event model captures the net effect.

## Caveats and next gate

RSP timing remains a CPU-observed submit/wait-end proxy, not an independent hardware end timestamp; the PI event is observed completion rather than exact cart idle time; untimed warm-up and equal-tick writer ordering remain explicitly modeled boundary/ordering assumptions. CPU work classes are calibrated positional medians, not a new CPU pipeline model. Empirical uncertainty from 3 sessions is descriptive only. **This validates SOL10 held-out A, not A2 or architecture extrapolation.**

Next increment: held-out B, with new frozen artifact and separate prespecified calibration/commit-before-read discipline; do not open A2 captures until instructed. Preserve the existing frozen A prediction and evidence unchanged.
