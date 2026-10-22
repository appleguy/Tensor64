# Event token simulator v1, increment 3: held-out B (2026-10-22)

**Verdict: PASS**, including the optional stricter 10%-of-delta check. 3 strict-PASS CDB3 g5l2 real-Engram sessions; failed s2 **never opened**. No console, push, canonical writes, A2 captures, or paid inference.

## ROM policy and generic model change before the freeze

The authority is `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/builds_real_g5l2_v1/g5l2/source/benchmarks/n64/e2e_decoder_v1/x5v6_main.c` plus `manifest.json`, not worktree's current main source. Manifest ROM SHA-256 `e8319b67a31d13c5384c2ba6a68fcadfaa5d251c16d6ba1afbe072f3cd78dc5c`; G=5, R=2, ENGRAM_REAL=1, MOE_E=0, SD_BRAM=0, no stage-check flag. Snapshot has plain `stage_hook` and RSP callback condition `w7_chain_sd_gap_ready(&chain) && !sd_service(false)`; also fence-loop `sd_service(false)` and forced pass-1 deadline. `x5v6_chain.h` and `x5v6_ring_sched.h` byte-identical to the model's reference. Current worktree main adds stage-check, A2 router and VI-off blocks, **all compile disabled for this build**: no additional active timing-policy difference.

Generic fix committed **BEFORE B freeze** at `6275b4ea1bdbc5ac4711d0278933de2fc490d816`, 2026-10-22 11:30:47 PDT: explicit capture-root/session selection instead of A-only hardcoding; calibrated pre-window PI residual per capture; explicit `stage_check` boolean; generic race timestamp instrumentation and fence/poll SD service. **No per-case timing parameters.** Full suite **28 passed**. Recalculated A from its original hold/steady inputs: exactly preserved SIM sched−hold **−7.996320 ms/token**, MEASURED-PHYS A median **−7.976437**, absolute error **0.019883 ms**, PASS ≤0.8 ms. Frozen A SHA `a7a81fe07c5545dcb93b4d0368d1625e4033f8492792b85827690c5a89146f99` unchanged.

## Strict calibration and frozen B record

Only `captures_g5l2_real/20261022T104303Z_g5l2_real_s1`, `20261022T105934Z_g5l2_real_s3`, `20261022T110609Z_g5l2_real_s4` **`p5_steady.csv` and `p5_sd8_hold_steady.csv`** calibrated the model. Pooled three-session per-static-instruction median durations and event-driven dependencies; **no measured PI issue times or fence durations replayed**. RSP genuine wait threshold 10,000 CP0 ticks, per-kind medians and spreads, SD job, ISR, PI-by-load-size, cache and stage spreads are in frozen JSON.

SIM baseline **933.398240 ms/token**, hold **951.102507**; maximum relative error vs the three MEASURED-PHYS input sessions respectively **0.021412%** and **0.012935%**, passing the required 0.5% gate.

The B prediction was committed **before the first scheduled CSV/JSON read** at `105399844b7bae3bcccaaf2f8cb33eb0ed2f4a50`, **2026-10-22 11:32:56 PDT**. `codesign/event_sim/frozen/heldout_b_g5l2_sched_prediction.json`; SHA-256 **`f5ebce13eca085fe9e5ec7a6a3868a8080ca7d564702cc288c215897d212287d`**, present in `frozen/SHA256SUMS` alongside the unchanged A entry.

**Frozen SIM:** sched **950.645365 ms/token**, hold **951.102507**, delta **−0.457141 ms/token**, descriptive per-session/input-residual sensitivity band **[−0.657877, −0.257792] ms/token** (not formal CI). Absolute sched wall sensitivity band **[950.478976, 950.944544]**. SD start from token begin, codes **[3,1,1,1]**, zero deadlines, zero SD/weight-PI overlaps in the frozen file.

| Token | Frozen SIM branch | Racing callback minus held L1 PI complete (ticks, pooled) | SD service |
|---|---|---:|---|
| 0 | initial idle | n/a | reason 3 |
| 1 | **late** | **−38,449** | reason 1, next main-thread RSP callback |
| 2 | **late** | **−40,233** | reason 1, next main-thread RSP callback |
| 3 | **late** | **−30,129** | reason 1, next main-thread RSP callback |

The freeze also records **all three per-session calibrations**, each predicting late/late/late. Signed margin is `RSP_WAIT_END − PI_COMPLETE`: negative means the racing RSP callback occurred *before* the held L1 DMA completion. No stage check intervenes, so the synchronous SD job runs at a later main-thread check near 40.55 ms. This is a simulated causal test of the knife edge, not a predetermined branch label.

## After-freeze physical scoring

Scorer `codesign/event_sim/score_b.py` verifies the exact committed freeze blob and SHA **before** reading scheduled captures. Output `codesign/event_sim/results/heldout_b_g5l2_sched_score.json`; every physical session strict PASS and nine steady-token branches late (token 0 initial idle). No deadline hits, zero SD reads overlapping weight PI, codes [3,1,1,1] in all sessions.

| MEASURED-PHYS session | Hold ms/token | Sched ms/token | Sched−hold ms/token |
|---|---:|---:|---:|
| s1 | 950.983104 | 950.544907 | −0.438197 |
| s3 | 950.979509 | 950.494016 | −0.485493 |
| s4 | 951.010656 | 950.425888 | −0.584768 |

MEASURED-PHYS median paired delta **−0.485493 ms/token**; median sched wall **950.494016**. Frozen SIM delta −0.457141 gives **+0.028352 ms/token** signed SIM minus physical (absolute 0.028352), **PASS** joint branch/≤0.15 ms criterion; also **PASS** stricter ≤0.049 ms check (~5.84% of observed effect). Frozen sched wall is +0.151349 ms above the physical median; wall was not an independent pre-registered PASS gate. `score_v1.json` prior authority agrees on the measured median, branch, reason codes, deadlines and overlaps.

## Explaining old ANALYTIC +0.973507 ms error

The original frozen ANALYTIC/SIM phase model `cdb3_g5l2_sched_v4_sim_predictions.json` predicted late delta **−1.459** instead of MEASURED-PHYS **−0.485493**. Its **+0.973507 ms overstatement of savings** arises in the old projected overlap/fence-exposure effect, which lacked event-driven CPU+cart scheduling. Physical CDB3 *late branch* intervals (medians over six steady periods) locate the actual operation displacement:

| MEASURED-PHYS operation (independent medians) | Hold | Sched | Sched−hold |
|---|---:|---:|---:|
| SD_JOB_BEG from TOKEN_BEG | 41.008757 | 40.514037 | **−0.494720 ms** |
| SD_JOB_END from TOKEN_BEG | 47.708629 | 47.226752 | **−0.481877 ms** |
| Post-job resume `SD_JOB_END → next PI_ISSUE` | 0.017675 | 0.018688 | **+0.001013 ms** |
| Next weight PI_ISSUE from token begin | 47.726304 | 47.245003 | **−0.481301 ms** |
| Fence load-index 3 | 23.192064 | 22.731691 | **−0.460373 ms** |
| All ring fences | 114.899392 | 114.333525 | **−0.565867 ms/token** |
| RSP wait | 470.937376 | 470.918133 | −0.019243 ms/token |
| SD job duration | 6.705973 | 6.704523 | −0.001451 ms/token |

**Causal finding:** roughly 0.49 ms earlier SD completion advances PI reissue by roughly 0.48 ms; the main exposed benefit is ~0.46 ms less wait at fence index 3, ~0.566 ms in all fences. Post-job resume costs ~0.001 ms *more*, hence cannot explain the ANALYTIC 0.974 ms optimistic residual as a hidden 1-ms resume improvement. The old analytic SIM implicitly exposed too much PI/fence stall as eliminable; its ~0.974 ms extra hypothetical savings are not realized in the physical late-branch timeline. **Do not claim a uniquely additive decomposition of that analytic residual**: its frozen output does not contain per-operation counterfactual durations, and independent median interval changes overlap. The event-based model explains and nearly reproduces the physical mechanism without assigning invented hardware durations.

**Acceptance 4: PASS; further work:** held-out C/A2 only after separate owner-supplied rules. Keep A/B freezes immutable; no B-specific timing corrections.
