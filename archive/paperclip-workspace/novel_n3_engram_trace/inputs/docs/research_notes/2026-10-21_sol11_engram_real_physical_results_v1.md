# SOL11 real Engram v2 on the physical N64: results v1 (t64-codesign, 2026-10-21 13:1x PDT)

**Question (goal B):** what does the real Engram v2 per-token compute cost on the console (8 INT4 rows -> one quantize ->
ONE fused 1024x512 INT4 K/V GEMV on the RSP -> CPU gate/residual epilogue), scored against SOL11's frozen predictions
(`manual_sol_20261020/sol11/sol11_frozen_predictions_v1.json`, sha256 99ac4aca..., unchanged) by the rule committed before
any session (`sol11/sol11_scoring_rule_v1.md`, 0a0ffdb)?

**Answer:** the real Engram compute is **6.674 ms/token** (MEASURED-PHYS; stand-in 2.885 ms, so **+3.79 ms** of compute),
bit-exact against the host replay on every timed token of all 3 real sessions. On the PI-bound C4 schedule it is **fully
hidden**: wall time went **down 2.02 ms** vs the matched stand-in (577.72 vs 579.74 ms), of which 0.65 ms is a build-layout
offset also seen in the no-Engram `p5_steady` case. **CDB3 (g5l2, the S1 pick) with the real Engram: 950.99 ms/token
(1.052 tok/s), inside 1.0 tok/s with 49 ms to spare** (MEASURED-PHYS, 6/6 frozen predictions HIT; section below).

**Consequences:** (1) the SIM's serial `engram_ms = 8.070` (`codesign/tools/recalibrated_simulator_v2.py:265`) and the
backlog anchors' "+~23 ms SIM real-Engram delta" overstate the wall cost on PI-bound shapes; measured wall cost is <= 0
there (recalibrate: compute 6.68 ms into the compute lane, not added to the PI floor). (2) RDRAM, not time, is the Engram
constraint: +185 KB high-water (fused K/V asset).

## Chain of custody

| Step | Commit / path |
|---|---|
| Frozen predictions (never edited) | `sol11_frozen_predictions_v1.json` (8104cef), sha256 99ac4aca... |
| Scoring rule (before any session) | `sol11_scoring_rule_v1.md` 0a0ffdb |
| Implementation (Sonnet worker) | 5958f8a `X5V6_ENGRAM_REAL` + host replay + verifier + builder `--engram` |
| My review + fixes | 7ff1af4: R1 `prepare_layer` is patched into every layer pass of `e_step` (`build_heldout_x5_pingpong_v3.py` patch reused by v6); ROM `stream_prepare_layer` (`x5v6_main.c:660`) and host `replay_prepare_layer` (`host_engram_replay.c:37`) both apply at per-token pass index 1; replay compiles against the same staged core. R5 steady block only logs; `sd_buf` holds timed token 3. R6 `engram_ticks` excludes the evidence copies (`ev_snap`), so (a)/(a')/(b) are clean; (c) wall includes them (median 0.206 ms). **F1** log LBAs/entries as read in-window (was recomputed after the window). **F2** verifier now fails a real capture without prompt ids (was a silent skip). 13 + 38 host tests pass. |
| Scorer (before results) | `experiments/t64_quality/score_sol11_v1.py` 4fdb544 (+ fresh3 a2c7335) |
| ROMs, one commit (7ff1af4), `Tensor64-Private/working/heldout_x5_v6/build_sol11_r2/` | standin g3l2 `d6f622c615b72a471fa566ff81fdd60a8ece95b9174c9261baeff79b904474be`; standin g4l2 `547d7f38daf6de4719a11eec9d50317a30ca29fa48feec3cf35e19e5382406aa`; real g3l2 `3b9503832bdcceaa8705ed9191312fc56d57c2ae6f5f858055b4b634cae65b5c`; real g4l2 `65ce869f3833ebddffc1cf01f8f09ad5898c575cab5e92a73cd6b3cc0f5dab1e` (r1 from 5958f8a superseded, never run) |
| Batch | 12:44-13:06 PDT, Moshi wA:t2H, `captures_sol11/batch_20261021-124412.log`, sc64_session, strict verifier |
| Score | `captures_sol11/score_v1.json` |

## Sessions (MEASURED-PHYS, physical N64 + Pak + SC64; g3l2 = C4; all strict PASS, 0 errors)

Captures under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures_sol11/`:

| Session | Standin (control) | Real |
|---|---|---|
| s1 | `20261021-124412_s1_standin_g3l2` PASS, wall 579.878 | `20261021-124755_s1_real_g3l2` PASS (replay 4/4), wall 577.684 |
| s2 | `20261021-125144_s2_standin_g3l2` PASS, wall 579.626 | `20261021-125529_s2_real_g3l2` PASS (replay 4/4), wall 577.760 |
| s3 | `20261021-125920_s3_standin_g3l2` PASS, wall 579.740 | `20261021-130309_s3_real_g3l2` PASS (replay 4/4), wall 577.717 |

Real strict PASS includes: logged LBAs/entries = the real Engram v2 hash recomputed from the prompt ids; logged row bytes =
the dumped sector bytes; host replay equal on x_before / K Q6 / V Q6 / x_after CRCs and on token id + logits CRC for all
4 timed tokens; `cpu_ref_match` on all 1024 Q6 of token 3. Decoded ids [3734, 7185, 3734, 3734] in all 3 real sessions.
Rows are raw card bytes at the hashed LBAs (sanitizer rewrote 5-8 scales per token), not a trained table: this measures
cost and exactness, not quality.

## Scores vs SOL11 frozen predictions (rule 0a0ffdb; medians of n sessions; per session = mean of tokens j=1,2)

| Item | Measured median (MEASURED-PHYS) | Frozen point [80%] | Verdict | Residual | n |
|---|---:|---|---|---:|---:|
| (a) real - standin Engram compute | **+3.790 ms** | 2.46 [1.21, 5.31] | HIT | +54.1% | 3+3 |
| (a') real Engram compute | **6.674 ms** | 5.35 [4.1, 8.2] | HIT | +24.8% | 3 |
| (b) fused 1024x512 GEMV whole-call | **119.90 MMAC/s** (4.373 ms) | 119.0 [96, 136] | HIT | +0.8% | 3 |
| (c) wall delta real - standin | **-2.024 ms** | 1.8 [0.0, 5.2] | **MISS** | -212% | 3+3 |
| (c') real wall | **577.717 ms** | 580.9 [579.1, 584.3] | **MISS** | -0.55% | 3 |
| (d) DMEM owned by `rsp_scaled_i4` | **3,424 B** (3,344 state + 80 const; ELF `_RSPQ_SAVED_STATE_*`, `GV_CONST_DATA`, `_data_end` in `build_sol11_r2/real/g3l2/build/obj/rsp_scaled_i4.elf`; static build fact, ANALYTIC) | 3424 [3424, 3424] | HIT | 0% | 1 |
| (e) bit-exact probability | outcome 1 (3/3 real strict PASS) | 0.90 | Brier 0.010 | | 3 |

Real wall vs the frozen 579.1 baseline: -1.38 ms. Spreads (MEASURED-PHYS): real Engram 6.672-6.698 ms, real wall
577.684-577.760; standin Engram 2.883-2.885, standin wall 579.626-579.878.

**Stage medians (MEASURED-PHYS, ms/token):** real decode 0.171, quantize 0.531, fused GEMV 4.373, CPU epilogue 1.600,
total 6.674, evidence copies 0.206 (outside the total). Stand-in: decode 0.164, quantize 0.484, 512x512 GEMV 2.237, total 2.885.
SOL11's miss on (a)/(a') was the CPU epilogue (1.60 ms: two RMS norms, a 512-dot, sigmoid and the gated residual in FP32
with `-fno-fast-math`) plus the GEMV taking 2x the stand-in's 512x512 as expected; the GEMV rate itself was predicted almost
exactly.

**Why (c) went negative (diagnosis; the MISS stands):** the no-Engram `p5_steady` case is also faster on the real ROM
(560.10/560.30 vs 560.75/561.00 ms; same compute and data) = **-0.65 ms build-layout offset** (code/asset placement;
HYPOTHESIS: I-/D-cache alias or RDRAM placement; `icache_alias_check.txt` per build). The remaining ~-1.4 ms is a schedule
shift inside the PI-bound sd8 token (`compute_ms` 574.9 vs 576.7; PI wait 7.62 vs 7.50 s per case). What matters: +3.8 ms of
Engram compute sits in C4's compute slack (PI floor 560 ms > compute) and costs **no** wall time.

**RDRAM (MEASURED-PHYS high-water):** real g3l2 7,945,088 B (+185,568 vs standin 7,759,520), 347,608 B over the strict
tier, 412,140 B under the 8,357,228 B stretch limit (fused K/V asset 1024x512 INT4 + norms replace the 512x512 projection).

## CDB3 (g5l2, the S1 pick): real Engram on the console

**CDB3 stays inside 1.0 tok/s with the real Engram: 950.99 ms/token (1.052 tok/s), MEASURED-PHYS, 49.0 ms headroom.**
Predictions frozen 2522f2c (`2026-10-21_sol11_cdb3_g5l2_predictions_v1.json`) before any session; ROMs from the same
sources (7ff1af4), `build_sol11_r2_g5l2/`: standin `80bed1e2f2acdf0ed0d2799aa3099263b4717b5fb36d9d2f5ee3c113464e721f`,
real `e320dedd5a15820bc6b78eb54dc89499faab380fdb1313f49013cf469f817b81`. Batch 13:08-13:30 PDT (Moshi wA:t2J), all 4 strict
PASS (real: host replay 4/4 tokens). Captures `Tensor64-Private/working/heldout_x5_v6/captures_sol11_g5l2/`:
`20261021-130849_s1_standin_g5l2` (953.660), `20261021-131408_s1_real_g5l2` (951.012), `20261021-131932_s2_standin_g5l2`
(953.836), `20261021-132451_s2_real_g5l2` (950.967); score `captures_sol11_g5l2/score_g5l2_v1.txt`.

| Prediction (frozen 2522f2c) | Measured median (MEASURED-PHYS) | Point [interval] | Verdict | Residual | n |
|---|---:|---|---|---:|---:|
| g1 standin wall | 953.748 ms | 952.4 [951.0, 954.0] | HIT | +0.14% | 2 |
| g2 real - standin wall | **-2.759 ms** | -1.0 [-3.0, 1.0] | HIT | (sign right, size 2.8x) | 2+2 |
| g3 real wall | **950.990 ms** | 951.4 [949.0, 955.0] | HIT | -0.04% | 2 |
| g4 real Engram compute | 6.685 ms | 6.67 [6.55, 6.80] | HIT | +0.22% | 2 |
| g5 P(real wall < 1000 ms) | yes | 0.99 | Brier 0.0001 | | 2 |
| g6 P(all strict PASS) | 4/4 | 0.95 | Brier 0.0025 | | 4 |

Same pattern as C4: the no-Engram `p5_steady` case is ~1.0 ms faster on the real ROM (933.07-933.26 vs 934.19-934.34),
so ~1.0 of the -2.76 ms is build layout. Real stages: GEMV 4.382, epilogue 1.601, quantize 0.531, decode 0.172 ms.
RDRAM high-water (MEASURED-PHYS): real 8,117,872 B (standin 7,932,304), 239,356 B under the 8,357,228 B stretch limit,
520,392 B over the strict tier. CDB3 is PI-bound (p5_steady 933 ms = 10 PI layer loads), so Engram compute sits in
compute slack. ANALYTIC, not measured together: integrating the measured SD->BRAM overlap (149ce64, -5.4 ms per 8-read
token) would bring CDB3 to ~945.6 ms.

## fresh3 `t64_17` (GLM-5.3 Flash, DeepSeek V4.1 Flash; answers generated 11:03-12:38 PDT, before SOL11 data)

Scored by the same rule: (a) vs (a') 6.674 ms, (b) vs 119.90, (c) vs the -2.024 ms delta, (d) vs 3,424 B. Answers:
`.../full-batch-bench-20261019/answers_fresh3_20261021/{glm-flash,dsv41-flash}/` (final JSON lines from `run_meta.json`).

| Model | (a) point [80%] -> verdict, abs err | (b) | (c) | (d) | Hits |
|---|---|---|---|---|---:|
| GLM-5.3 Flash | 5.0 [4.2, 8.0] HIT, 1.67 | 125 [100, 132] HIT, 5.10 | 1.5 [-0.5, 6.0] MISS, 3.52 | 3584 [3072, 4096] HIT, 160 | 3/4 |
| DeepSeek V4.1 Flash | 4.2 [3.6, 5.2] MISS, 2.47 | 125 [110, 140] HIT, 5.10 | 580.3 [579.5, 582.5] MISS (answered the absolute wall, not the asked delta; read as absolute, 577.72 is also outside) | 3072 [2560, 3584] HIT, 352 | 2/4 |
| SOL11 (Sol, frozen) | 5.35 [4.1, 8.2] HIT, 1.32 | 119 [96, 136] HIT, 0.90 | 1.8 [0, 5.2] MISS, 3.82 | 3424 HIT, 0 | 3/4 |

All three missed (c) the same way: they assumed added compute adds wall time; on a PI-bound schedule it does not.
