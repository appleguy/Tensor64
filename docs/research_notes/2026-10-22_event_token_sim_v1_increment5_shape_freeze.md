# Event token simulator v1, increment 5: held-out SHAPE freeze

**Status: pre-console prediction FROZEN, scoring PENDING physical captures.** The owner has not yet run the new g4l3/g5l2 ROMs. No new shape capture was read, and there has been no console, WRX80, canonical repository or non-worktree write. Branch `agent/codesign-eventsim`; no push.

## Exact freeze and provenance

Generator extension committed **`25f07e30382dcfa6833cd316f3a87c03595e446c`** at **2026-10-22 12:16:45 PDT**. Full suite **34 passed**. Shape freeze commit **`f64d99aa7193f7c316e76f539bec07f98136a6a0`** at **2026-10-22 12:21:46 PDT**, with committed `codesign/event_sim/frozen/heldout_shape_g4l3_vs_g5l2_prediction.json` SHA-256 **`ec9d0d89e8cb626cf8da954ae22a4ceefa425e4391832340d9063f8f3420cc5f`**, matching `frozen/SHA256SUMS`. A, B, C frozen SHA checks unchanged. The source and capture SHA audit list is inside the frozen JSON.

Both new ROM source snapshots and manifests were inspected: `heldout_x5_v6_shape/builds_pad8192_v1/g4l3`, ROM **`596ad1e6...`**, and `g5l2`, ROM **`38e73a81...`**. Both compile real Engram, MoE disabled, `X5V6_TEXT_PAD=8192`, stage check OFF, and share byte-identical scheduling sources. Both snapshot alias-check JSON files report `any_overlap=false` for all four guarded function pairs. **Neither ROM has a physical measurement yet.**

## Program generation, checked against older shapes

The generator emits source-program-order CPU instructions from group/loop/layer patterns, not the new shape's measured trace. The source `x5v6_main.c`, `x5v6_ring_sched.h` and `x5v6_chain.h` define:
- Load ID `step * 2G + 2g + l`, slot `load % 3`; first loop maps the streamed layer, subsequent loops use its resident slot. The last loop retires each layer's ring ownership. ISR chaining issues the next PI only when cart and slot are free; `chain_token_end` retires the final pass for next-token preload.
- RSP commands are assigned monotone per-kind IDs from generated program order, their latency drawn from matching calibrated command geometry; no issue/completion time is copied. The pre-window baseline has first two loads READY and the third in flight. For hold/sched, the third load issues after token-0 synchronous SD service.
- **HYPOTHESIS:** `r=2` uses the `r=1` CPU-gap, RSP and cache duration class for the same group/layer, because `r==0` alone gates first-loop-specific K/V code and streamed layer load. No third-loop physical duration was available, and this class transfer is an extrapolation.

**Acceptance structural tests, all exact:** g5l2 generated program equals CDB3 trace-derived program **10,396/10,396** baseline and **10,451/10,451** hold operations, zero mismatches; regenerated CDB3 SIM steady **933.398240**, hold **951.102507**, sched **950.645365** ms/token, **0% difference** from the previous B pipeline (requirement 0.1%). Structure-only older stand-in g3l3: **8,884/8,884** operations and **21/21** post-warm-up PI issues, zero mismatches; g4l2: **8,332/8,332** operations and **29/29** PI issues, zero mismatches. **No timing** from these older captures is used.

Calibration inputs for each timed duration: only **SOL10 e8319b67 real g5l2** strict-PASS s1/s3/s4 `p5_steady` and `p5_sd8_hold_steady` for the point estimate, plus stage-boundary g5l2's same two cases s1/s2/s3 for sensitivity. No `sched` physical trace used. Both groups share tensor F=1344; PI medians for the same physical layer/group are transferred, and the baseline k2 residual and synchronous SD medians carry across build layouts. These are **SIM assumptions**, not new measurements.

## Frozen SIM per-token predictions

**Metric definition:** mean of consecutive `TOKEN_BEG` periods 1→2 and 2→3, not window divided by 4; resource means over the same two steady periods. PI busy is PI DMA span intersection with each token period, PI idle is period minus busy (therefore includes CPU, RSP, SD and stalls). Ring fence time is blocked wait plus separately accounted fence CPU-poll overhead. All units below **SIM ms/token**.

| Shape and case | Wall | Ring fence total | PI busy | PI idle |
|---|---:|---:|---:|---:|
| g4l3 `p5_steady` | **1013.527285** | 45.583915 | 746.497536 | 267.029749 |
| g4l3 `p5_sd8_hold_steady` | **1027.150261** | 45.455851 | 746.465803 | 280.684459 |
| g4l3 `p5_sd8_sched_steady` | **1027.108469** | 45.455851 | 746.465803 | 280.642667 |
| g5l2 `p5_steady` | **933.398240** | 111.154219 | 932.962613 | 0.435627 |
| g5l2 `p5_sd8_hold_steady` | **951.102507** | 115.109195 | 932.929440 | 18.173067 |
| g5l2 `p5_sd8_sched_steady` | **950.645365** | 114.652053 | 932.929440 | 17.715925 |

**Frozen SIM g4l3 − g5l2 paired deltas:**
- `p5_steady` **+80.129045 ms/token**, sensitivity band **[+80.015168, +81.711051]**.
- `p5_sd8_hold_steady` **+76.047755**, band **[+75.889045, +77.594475]**.
- `p5_sd8_sched_steady` **+76.463104**, band **[+76.304757, +78.004555]**.

Frozen **SIM g4l3 hold wall interval [1027.025451, 1028.942347] ms/token**; control g5l2 hold wall interval **[950.923147, 951.649600]**. Intervals are the min/max over six permitted independent g5l2 calibrations (B three and stage three), expanded by the maximum absolute in-sample wall residual **0.213259 ms**. **Descriptive only**, not a coverage-calibrated confidence interval, and specifically does not include an independent measured `r=2` class/layout error.

**Frozen SIM SD placement:** g4l3 hold starts at **40.974507/40.956949 ms after TOKEN_BEG**, reason **2** (hold deadline); g4l3 sched at **16.504448/16.495488 ms**, reason **1** (early RSP gap). g5l2 hold starts **41.016299/40.998741 ms**, reason **2**; g5l2 sched **40.555883/40.544875 ms**, reason **1** (late gap). `p5_steady` has no SD job; initial SD token 0 is reason **3** in both shapes, and all per-token offsets and codes are present in the frozen JSON. The shape switch is explicitly **PI-bound g5l2 → compute-bound g4l3**, by frozen resource accounting; physical confirmation is pending.

## Scoring when paired console rounds arrive

Owner pre-registered thresholds, not to be revised: **g4l3−g5l2 paired delta** for p5 and hold PASS if absolute error ≤10% of measured paired delta, sched **reported only**. Each hold wall PASS if ≤1% absolute relative error, and the new same-generation g5l2 control hold must be within **0.5%** of frozen SIM. Required physical evidence is **three strict-PASS rotated paired rounds**; compare paired round differences, not difference of medians.

No post-freeze tuning is authorized. User must supply the newly measured medians before a verdict is possible.

STATUS: CONTINUE
