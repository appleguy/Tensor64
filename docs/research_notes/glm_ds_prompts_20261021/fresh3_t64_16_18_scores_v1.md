# fresh3 t64_16 + t64_18 scores: GLM-5.3 Flash vs DeepSeek V4.1 Flash (owner ~10:5x 2026-10-21: "NEW, useful work")

Prompts `t64-prompts/prompts_fresh3_20261021.json` (sha256 e5ae5554...d5e6, sent 10:55 PDT; grade_by fields frozen there before any
answer). Answers 11:03-12:47 PDT on the WRX80 3090, closed book, cap 6000 tokens (`answers_fresh3_20261021/<model>/run_meta.json`).
Scored from each `final_json_line` only, by `experiments/t64_quality/glm_ds_grading/score_fresh3_t64_16_18_v1.py`. HIT = measured
value inside the model's 80% interval (same rule as t64_17 in score_sol11_v1.py). t64_17 was scored earlier (SOL11 note:
GLM 3/4, DS 2/4).

## t64_16 S1 scale-up NLL (measured = MEASURED-HOST-GPU, WRX80 training, fixed G2-val general NLL; ledger 2026-10-21)
| Item | Measured | GLM-5.3 Flash [pt, lo, hi] | GLM | DS V4.1 Flash [pt, lo, hi] | DS |
|---|---|---|---|---|---|
| (a) Delta 3x2x3 (CDB2 3.1532 - 3.1511) | +0.0021 | -0.018 [-0.028, -0.008] | MISS, err 0.0201 | -0.008 [-0.017, +0.001] | MISS, err 0.0101 |
| (b) Delta 5x2x2 (CDB3 3.0990 - 3.1511) | -0.0521 | -0.030 [-0.042, -0.015] | MISS, err 0.0221 | -0.042 [-0.055, -0.030] | **HIT**, err 0.0101 |
| (c) Delta_1997 4x2x2 | not measured | -0.024 [-0.031, -0.017] | not gradable | -0.0235 [-0.028, -0.019] | not gradable |
| (d) pick | 5x2x2 (s1_pick_rule 02410f7, ledger 12:2x) | 4x2x2 | MISS | 4x2x2 | MISS |
(c): row CDB1_G4_4x2x2_f1344_s1997 never trained; its stale_if fired when the pick went to CDB3, and the seed-1997 confirm ran on
CDB3 (ledger 13:4x). (d) caveat: the prompt's example JSON line itself said `"pick":"4x2x2"`, so both picks may be anchored; also
neither model knew CDB3's NLL, and both predicted (b) better than the 4x2x2 measured -0.0257 yet still picked 4x2x2.
Both models expected a 3rd loop to help (a < 0); measured it does not. DS's intervals are tighter and closer (mean abs err
0.0101 vs 0.0211).

## t64_18 SD/PI schedule
- GLM-5.3 Flash: **NOT GRADABLE**: it hit the 6000-token cap in reasoning, so there is no final JSON line.
- DS V4.1 Flash: answer `{"c4_ms":[562,558,572],"g4l2_ms":[749,745,760],"format":"INT2.5 mixed (2-bit base + 4-bit residual 25%)",
  "pi_cut_pct":37.5}`. **NOT GRADABLE YET**: no console measurement of an SD-schedule case on g3l2/g4l2 exists. SOL10 v2
  (zd 20261021-111515-4c6c) delivered a schedule patch and frozen predictions at 11:34 PDT that were never applied, built or run.
  The CDB3 SD->BRAM run (ledger 17:1x) is g5l2 and a different schedule. ANALYTIC observation: both of DS's points sit below
  the bus floor the prompt stated (~567 / ~753.6 ms, from PI loads plus SD bus time), so they need a schedule that also shortens PI.
  Next: the owner-approved ChatGPT job (23:0x selector) builds and runs SOL10 v2 on g3l2/g4l2 -> grade this row then.

## Tally (gradable items only)
| Model | t64_16 (a, b, pick) | t64_17 (SOL11) | t64_18 | Total |
|---|---|---|---|---|
| GLM-5.3 Flash | 0/3 | 3/4 | not gradable (cap) | 3/7 |
| DS V4.1 Flash | 1/3 | 2/4 | pending console | 3/7 |

Provenance: scored in **65b6b6e** (2026-10-21 23:0x PDT) by `score_fresh3_t64_16_18_v1.py` (same commit); prompt file + grade_by
fields frozen 10:55 PDT (sha256 e5ae5554...d5e6) before any answer. Labels: t64_16 truth values are MEASURED-HOST-GPU (WRX80 training
NLL, the ledger's label for GPU results, neither MEASURED-PHYS nor SIM); t64_17 truth MEASURED-PHYS (SOL11 console); the bus-floor
remark on t64_18 is ANALYTIC; all model numbers are the models' own forecasts (pre-13:5x rule prompts), not SIM.
