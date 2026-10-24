# Fast-PI ~3 ms/token bias: RDRAM contention vs code layout (2026-10-24, 1:0x AM PDT)

Owner: t64-codesign. Labels: MEAS-PHYS = physical captures a2f r1-r3 vs a2c r1-r3 (p5_steady, tokens 1-3, scorer index `score_inputs_v1/a2_index_primary_v1.jsonl`); STATIC = ELF/I-cache audit files of the two builds (`build_p3p_ctrl_v2`, `build_p3p_fast_v3`). No freeze edited, no refit, no contention term added to Tick.

## Verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| RDRAM contention with weight PI DMA slows the fast ROM's CPU stages | **REFUTED** as the main cause | Matched pairs (same round, stage, ordinal; ISR time removed). Softmax stage 9: +64.3 us/instance (n=120, = +1.29 ms/token). With NO weight PI load in flight during the fast instance (f<0.02, n=12) the gap is +55.5 us; with PI in flight (f>0.98, n=108) +65.3 us; least-squares slope only +9.7 us per unit f. So about 85% of the gap exists with the PI idle. Control is at f=1.000 in every pair, so contention would make control the slower one. Same shape for QUANT (stage 2: -0.7 us idle vs +6.8 us in flight, n=90/270), AQUANT, NORM, EMBED: gaps of 3-7 us are tiny and sub-us to few-us noise level |
| The fast build's code layout slows the compute stages | **SUPPORTED for the softmax stage, small at wall** (Part 2 10:1x AM; Part 3 11:2x AM: the +2.4 ms wall figure was cross-session drift, same-session wall effect +0.67 ms/token; softmax excess follows code layout 86%, data 14%) | Compute-path functions are bit-identical in address and size in both builds (`attention` 0x8001e000, `e_step`, `t64_norm_quant`, `t64_quantize_act`, `gemv_with_quant`, `t64_swiglu`, `t64_kv_store`, `linear`). Only glue moved: `rsp_gemv` +0x100, `rsp_key` and `rsp_val` swapped (set 246 to 295, 286 to 254), `sd_run_job`, `chain_hw_*`, `w7_chain_poll`, `sd_service`, `x5v6_moe_routes`, `cpu_key`, `cpu_val`. Whole-image hot set is 99% (ctrl) vs 98.4% (fast) of the 16 KB I-cache; lines with conflict 326 (ctrl) vs 320 (fast), total pair-shared lines 613 vs 626. Pairs touching `attention` (the softmax): x rsp_val 41 to 39, x rsp_key 30 to 35, x e_step 35 to 35: net +3 lines of its 74. Static counts do not show the fast build clearly worse, and cannot say whether those lines alternate inside the softmax loop |
| A per-DMA fixed PI cost (DOM1 reconfigure) in the fast ROM | **REFUTED** (earlier today, 2026-10-24_tick_hook_order_audit_v1.md) | per-load PI span ratio 0.76418 vs Tick 0.76406; ISR 0.47 vs 0.50 ms/token |

## Size accounting (per token, fast minus control, MEAS-PHYS)

Softmax (stage 9) 20 x 64.3 us = 1.29 ms; QUANT 60 x 5.0 = 0.30; NORM 41 x 2.7 = 0.11; EMBED 21 x 3.3 = 0.07; AQUANT 20 x 3.2 = 0.06; ACT about 0. About 1.8 ms of the ~3.4 ms in CPU-only stages. The rest sits in GEMV (stage 3 +0.43 ms) and RSP wait (+0.39 ms), not yet split by PI overlap.

## Hold case (p5_sd8_hold_steady), same method

Matched pairs, fast minus control, ISR time removed (`stage_vs_pi_overlap.py p5_sd8_hold_steady ...`):

| stage | pairs | mean diff | f_fast<0.02 (PI idle) | f_fast>0.98 (PI in flight) | slope per unit f |
|---|---|---|---|---|---|
| 9 ASOFT | 120 | +68.1 us | +55.3 us (n=12) | +69.5 us (n=108) | +14.1 us |
| 2 QUANT | 360 | +5.4 us | -0.1 us (n=90) | +7.2 us (n=270) | +7.3 us |
| 7 AQUANT | 120 | +2.7 us | -2.2 us (n=12) | +3.2 us (n=108) | +5.4 us |
| 1 NORM | 246 | +3.8 us | +0.6 us (n=27) | +4.2 us (n=219) | +3.6 us |
| 0 EMBED | 126 | +2.5 us | -0.9 us (n=12) | +2.8 us (n=114) | +3.7 us |
| 12 ACT | 600 | +0.6 us | -1.2 us (n=165) | +1.1 us (n=432) | +2.4 us |

Per-stage totals in the PI-idle period 2 to 3 (fence 0.093 ms, wall 872.462 fast vs 956.612 ctrl; `stage_cost_fast_vs_ctrl.py p5_sd8_hold_steady ... 2`): ASOFT +1.292 ms, GEMV (3) +0.466, RSP wait +0.388, QUANT +0.301, cache 2 -0.183, HEAD (13) -0.181. Period 1 to 2 (SD/PI bound, wall 955.266 vs 956.291): ASOFT +1.431, GEMV +0.640, RSP wait +0.548, QUANT +0.315, NORM +0.208.

Reading: hold agrees with no-SD. At the softmax 55.3 of 68.1 us (81%) is there with the PI idle. Caveat: the PI-idle subset is only 12 instances per stage-9 comparison and the fitted slope (+14.1 us, 21% of the gap) cannot exclude a PI-related share of up to about a fifth; the verdict is "REFUTED as the main cause", not "contention is zero". The small positive slopes on every CPU-only stage (3 to 14 us per unit f) are the size a modest contention term would have.

## What would decide layout

The causal test is a new ROM build plus a console run (gated): rebuild the fast ROM with the glue functions at the control's addresses (or the control at the fast layout), run both under `sc64_session`, and see whether the 64 us softmax gap follows the layout. Trigger: the cursor line "BIAS LAYOUT TEST". Cheaper unfinished checks: (a) the same matched-pair table for the hold case and for GEMV/RSP wait with PI overlap, (b) which lines of `attention` are shared with `rsp_key`/`rsp_val` and whether those functions run inside the softmax loop (objdump of `attention`; Apple `nm`/`objdump` cannot read MIPS ELF, a libdragon `mips64-elf-objdump` or llvm-objdump with the MIPS target is needed).

Script: `codesign/tools/a2_fastpi_posthoc/stage_vs_pi_overlap.py CASE INDEX.jsonl [STAGE...]`.


## Part 2: layout test result (2026-10-24, 9:44 to 10:14 AM PDT, MEAS-PHYS)

**Verdict: SUPPORTED.** The fast build's ~1.3 ms/token softmax excess follows the ROM build (code and data addresses), not the DOM1 timing. Labels: MEAS-PHYS = the captures below; STATIC = nm/objdump of the ELFs. No freeze edited, no refit, no contention term added to Tick, Sum untouched.

**Arms (same driver `pifast_batch_v3.py`, strict verifier PASS on all, session pinned, console parked on teardown).**
- `a2f` fast ROM `build_p3p_fast_v3` (DOM1 5,4,15,0 on timed tokens): a2f_r1, r2, r3 (reanalysis), r4 (new, drift check: reproduces the earlier three, softmax 82.09 vs 82.07 ms/token).
- `a2c` control ROM `build_p3p_ctrl_v2` (5,5,15,1): a2c_r1 to r3, captured earlier.
- `a2p` **new**: the fast ROM and ELF binary-patched in place (`working/heldout_x5_v6_a2moe/build_p3p_fast_ctrlpi_patch_v1/patch.py`) so `x5_pi_fast_set` writes (5,5,15,1): `subu v0,v0,a0` to `or v0,v0,zero`, `xori a0,a0,1` to `ori a0,zero,1`, the held-check constants 4 to 5 and `rls==0` to `rls<2`, and the log literal (same length). Every function address and size equals the fast build by construction; the console log of a2p says `X5_PI_FAST,lat=5,pwd=5,pgs=15,rls=1` and the strict readback inside `x5_pi_fast_set` still requires exactly (5,15,1). a2p_r1 to r3 (captures `20261024T164437Z_a2p_r1`, `T165951Z_a2p_r2`, `T170728Z_a2p_r3`; index `captures/a2fast_batch_v1.jsonl`). The first source-level attempt (g5l2_ctrlpi) was rejected because it moved `run_case` and shifted `main`, `cpu_key`, `cpu_val` by 0x20, so it would not have isolated PI timing.

**Reading the three cells.** fast = (fast layout, fast PI), ctrl = (control layout, control PI), a2p = (fast layout, control PI). So layout effect at control PI = a2p minus ctrl; PI effect at fast layout = fast minus a2p. The fourth cell (control layout with fast PI) was not run.

Per-stage CPU time per token, p5_steady, tokens 1 to 3, ISR time removed (`codesign/tools/a2_fastpi_posthoc/layout_arm_compare.py p5_steady score_inputs_v1/a2_index_primary_v1.jsonl captures/a2fast_batch_v1.jsonl`; a2f n=4, a2c n=3, a2p n=3 rounds; ms per token):

| stage | inst/tok | fast | ctrl | a2p | fast minus ctrl | fast minus a2p (PI effect) | a2p minus ctrl (layout effect) | per-round fast minus mean a2p |
|---|---|---|---|---|---|---|---|---|
| 9 ASOFT | 20 | 82.091 | 80.789 | 82.148 | **+1.302** | **-0.057** | **+1.359** | -0.096..-0.007 |
| 2 QUANT | 60 | 38.909 | 38.606 | 38.946 | +0.304 | -0.037 | +0.341 | -0.062..-0.020 |
| 1 NORM | 41 | 36.442 | 36.296 | 36.532 | +0.145 | -0.090 | +0.236 | -0.151..+0.008 |
| 7 AQUANT | 20 | 13.734 | 13.659 | 13.701 | +0.075 | +0.033 | +0.042 | +0.021..+0.065 |
| 0 EMBED | 21 | 3.481 | 3.410 | 3.483 | +0.071 | -0.002 | +0.074 | -0.011..+0.005 |
| 12 ACT | 100 | 74.730 | 74.743 | 74.903 | -0.013 | -0.173 | +0.160 | -0.212..-0.128 |
| 8 AKEY | 20 | 22.033 | 21.933 | 22.216 | +0.100 | -0.183 | +0.282 | -0.246..-0.021 |
| 4 EPI | 181 | 37.089 | 37.097 | 37.383 | -0.007 | -0.294 | +0.287 | -0.392..-0.036 |
| 10 AVAL | 20 | 18.073 | 18.018 | 18.122 | +0.055 | -0.049 | +0.104 | -0.070..+0.012 |
| 13 HEAD | 1 | 34.267 | 34.306 | 34.410 | -0.039 | -0.143 | +0.104 | -0.184..-0.033 |
| 3 GEMV | 180 | 446.687 | 445.655 | 447.873 | +1.032 | -1.185 | +2.218 | -1.602..-0.024 |
| 5 ROPE, 6 KVSTORE, 11 AFIN | 20, 10, 20 | | | | +0.062, -0.081, +0.055 | +0.004, +0.001, -0.003 | +0.057, -0.082, +0.058 | all within 0.05 |
| sum of all 14 stages | | | | | +3.062 | -2.179 | +5.241 | |

The hold case (p5_sd8_hold_steady) agrees: ASOFT fast minus ctrl +1.382, fast minus a2p **-0.007**, a2p minus ctrl +1.390 (per-round fast minus a2p -0.030..+0.056); QUANT +0.345 / -0.022 / +0.366; sum +3.262 / -1.907 / +5.169.

**What it shows.**
1. Softmax (the largest CPU-only gap, 64 us per instance) is the same in a2p as in fast to within 0.06 ms/token in all three rounds, and 1.36 ms/token above control, although a2p runs the control's PI timing with the PI busy at its slow rate. So the gap does not depend on DOM1 timing, and the earlier PI-overlap regression (about 85% of the gap exists with the PI idle) was reading the same thing. The contention hypothesis predicts a2p returns to control; it did not (REFUTED a second way).
2. Every CPU-only stage has a2p minus ctrl positive (0.04 to 0.29 ms/token), the same sign as fast minus ctrl: a small, uniform layout cost, not a softmax-only effect.
3. PI timing does act, but in the GEMV window (fast minus a2p -1.19 ms/token) and in stages that sit next to RSP/PI waits (EPI, AKEY, HEAD, ACT: -0.14 to -0.29). The GEMV stage window contains waits, so this is not a pure CPU cost. These PI effects are the size of a modest contention or wait term; they do not touch the softmax finding.
4. Wall clock, p5_steady ms per decoded token (strict.json, MEAS-PHYS): fast 906.16 (n=4), ctrl 934.00 (n=3), a2p 936.41 (n=3). At control PI timing the fast layout is **+2.41 ms/token** slower than the control layout (hold +1.97, sched +2.3). That is roughly the ~3 ms/token Tick under-prediction on the fast ROM; the remaining ~0.6 ms is inside the noise of the PI-side effects above, not separated here.

**Not decided by this test (kept UNDECIDED).** Which glue function or data object causes it: a STATIC diff shows 329 of 820 symbols moved between the builds (24 text symbols, mostly +0x100; 166 data/bss symbols by +0x118, 55 by +0x140, 42 by +0x108, and rodata by +0x108), while `attention` (0x8001e000), `e_step`, the quantizers and the other compute functions did not move. So the effect could be I-cache conflicts from the shifted glue (`rsp_key` and `rsp_val` swapped places; `rsp_gemv` +0x100) or D-cache or RDRAM-bank alias effects from the shifted data; this test cannot separate code from data. A test that can: move only the data (pad `.bss` by 0x108..0x140 in the control) or only the glue functions, one at a time. Also not run: control layout with fast PI (the missing 2x2 cell), and any cold-start effect.

**What this means for Tick (no change made).** The ~3 ms miss on the fast ROM is a per-build layout offset, not a PI mechanism, so a contention term would be wrong. Tick keeps measured per-stage medians per ROM build; a prediction for a new ROM that moves glue or data carries an unmodelled layout uncertainty of about 0.3 percent per token (a2p minus ctrl, +2.4 ms of 934). Any freeze for a new build should state that band instead of refitting. The Pipe tool is the place to model I-cache effects if we ever want to predict it.

## Part 3: code layout vs data layout, and a correction to Part 2 (2026-10-24, 10:2x AM to 11:2x AM PDT, MEAS-PHYS)

**Verdicts (written after all rounds; no freeze edited, no refit, no contention term in Tick, Sum untouched, console only through `sc64_session`).**
1. **Softmax stage excess follows CODE layout: SUPPORTED. Data-layout-only explanation: REFUTED.** The ASOFT excess of the fast layout over control is +1.31 ms/token (p5_steady); moving only the data (arm d1) gives +0.18 (14%), adding the fast code layout on top (a2p) gives a further +1.13 (86%). Same split in the hold case (+0.16 / +1.10) and the sched case (+0.19 / +1.10); all three d1 rounds are within +0.16..+0.21 of control.
2. **QUANT follows DATA layout: SUPPORTED** (d1 +0.46, a2p only +0.30, so the fast code layout takes some back: -0.17). Small, but 3 of 3 rounds agree (+0.458..+0.470).
3. **Part 2's wall-clock figure "+2.41 ms/token layout effect" is REFUTED as a same-session number.** Both the control and the fast ROM read slower on the morning of 10-24 than in their earlier rounds (control 934.00 -> 935.74, fast 905.49 -> 908.19; the earlier rounds are 10-22 and 10-24 00:0x PDT, the later ones 9:5x AM to 11:2x AM PDT; cause UNKNOWN, ROMs unchanged). Part 2 compared a2p (morning) with the earlier control. Against the same-session control (a2c_r4..r6, n=3, spread 0.08 ms) the whole layout effect at wall is **+0.67 ms/token** (hold +0.32, sched +0.59), about 0.07%, split **data +0.32 / code +0.35** in p5_steady, +0.04 / +0.27 in hold, +0.16 / +0.43 in sched. Wall-level split between code and data: **UNDECIDED** (both small, case dependent). The CPU-stage sum (+2.5 ms/token) exceeds the wall effect (+0.67) because stage time is partly absorbed by waits on the RSP and PI.
4. **Consequence for the "~3 ms Tick miss on the fast ROM":** layout explains at most about 0.7 ms of wall time. The rest is not explained here: the same ROM read 1.7 to 2.7 ms/token apart between sessions, the size of the miss. A freeze for a new build should carry a session-to-session band of about 0.2 to 0.3% (2 to 3 ms/token at ~930 ms) plus the layout band (0.03 to 0.07% wall; up to +1.3 ms in the softmax stage) instead of a refit. Part 2's closing paragraph ("a2p minus ctrl, +2.4 ms of 934", "about 0.3 percent") is superseded by this item.

**New arm `d1`** (`working/heldout_x5_v6_a2moe/build_p3p_ctrl_d1`, README inside): control source and flags plus one 0x118 B read-only pad linked first (`x5v6_data_pad.c`). STATIC check (nm): zero `.text` symbols moved against control; rodata and data +0x118 (fast: +0x108/+0x110), bss +0x118 / +0x140, exactly equal to fast on 221 of ~238 bss symbols. Same make line as the control manifest; the directory name has the same length as the control's so embedded paths keep their size; ROM header patched as the builder does; manifest sha and asset layout recomputed (cart-window check: no violations). Rounds d1_r1..r3 (captures `20261024T172423Z_d1_r1`, `T173923Z_d1_r2`, `T174652Z_d1_r3`), same-session controls a2c_r4 (`T173153Z`), a2c_r5, a2c_r6 and an extra a2p_r4: all 7 strict PASS (index `captures/layout_d1_batch_v1.jsonl`; driver `captures/layout_d1_batch_v1.py`, a copy of the Part 2 driver whose clean-tree gate ignores other lanes' edits under docs/ and tools/cache_sentinel/). Scorer: `codesign/tools/a2_fastpi_posthoc/layout_split_compare.py --today CASE INDEX...`; raw output `captures/layout_split_score_today_20261024.txt`.

**Per-stage table, p5_steady, same session (ms per token, tokens 1-3, ISR time removed; ctrl n=3, d1 n=3, a2p n=4, fast n=1):**

| stage | ctrl | d1 (ctrl code, fast data) | a2p (fast code and data, ctrl PI) | fast build | data d1-ctrl | code a2p-d1 | total a2p-ctrl |
|---|---:|---:|---:|---:|---:|---:|---:|
| EMBED | 3.435 | 3.447 | 3.479 | 3.488 | +0.012 | +0.032 | +0.044 |
| NORM | 36.387 | 36.424 | 36.523 | 36.540 | +0.037 | +0.100 | +0.137 |
| QUANT | 38.651 | 39.114 | 38.946 | 38.927 | **+0.463** | -0.168 | +0.295 |
| GEMV | 447.084 | 447.410 | 447.867 | 447.849 | +0.325 | +0.458 | +0.783 |
| EPI | 37.301 | 37.367 | 37.385 | 37.347 | +0.067 | +0.017 | +0.084 |
| ROPE | 8.589 | 8.582 | 8.571 | 8.618 | -0.008 | -0.011 | -0.019 |
| KVSTORE | 3.130 | 3.132 | 3.035 | 3.055 | +0.003 | -0.098 | -0.095 |
| AQUANT | 13.664 | 13.689 | 13.700 | 13.766 | +0.024 | +0.011 | +0.036 |
| AKEY | 22.191 | 22.152 | 22.217 | 22.195 | -0.039 | +0.065 | +0.026 |
| **ASOFT** | 80.830 | 81.014 | 82.143 | 82.141 | +0.184 | **+1.129** | **+1.313** |
| AVAL | 18.150 | 18.163 | 18.125 | 18.134 | +0.013 | -0.038 | -0.025 |
| AFIN | 3.234 | 3.263 | 3.277 | 3.278 | +0.029 | +0.014 | +0.043 |
| ACT | 74.963 | 74.932 | 74.907 | 74.775 | -0.031 | -0.024 | -0.056 |
| HEAD | 34.438 | 34.404 | 34.409 | 34.378 | -0.034 | +0.005 | -0.029 |
| sum | | | | | +1.046 | +1.491 | +2.536 |
| wall (strict.json) | 935.74 | 936.06 | 936.41 | 908.19 | +0.32 | +0.35 | +0.67 |

The fast column is the morning round only (a2f_r4); it matches a2p in every CPU-only stage to within 0.1 ms, which again says DOM1 timing does not act on those stages. The GEMV row sits inside slack because its window contains waits.

**Not decided / caveats.** (a) d1 is not the exact fast data layout: 77 rodata/data symbols are +0x118 where fast is +0x108/+0x110, and ROM asset offsets differ (control +0, d1 +0x110, fast and a2p +0x240), so a cart-offset effect is not separated from the data pad (it cannot touch the CPU-only softmax loop). (b) Which glue function causes the softmax shift is open: the arm moves all glue at once; a per-function bisect (for example only `rsp_key`/`rsp_val`) needs new builds. (c) The missing cell, control layout with fast PI, is not run. (d) The cause of the session-to-session shift (+1.7 ms control, +2.7 ms fast) is UNKNOWN; temperature and console state were not logged in these rounds. (e) Same-session controls n=3 and the fast column n=1.
