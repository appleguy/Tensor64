> BANNER (t64-codesign, 2026-10-25 09:0x AM PDT): ChatGPT thread 20261025-043327-7b9f (student quality predictor), note copied unmodified below this banner. A proposal until re-read: my checks are rows T13-1..T13-9 of `2026-10-25_chatgpt_queue_c_disposition_v1.md`. The freeze JSON, script, measured-run and held-out tables are committed unchanged in `experiments/student_quality_predictor_v1/` (README there: never run the script inside that folder). Read the note with these corrections: the interval half-width 0.06 is a hard-coded floor (the 90th-percentile leave-one-out error is 0.0205), three of the seven numeric predictions repeat configurations already measured at 2.8B, and the Engram coefficient is about 2.4 times the directly measured Engram gap.

# Tensor64 SOL13 student quality predictor: lane M

**Freeze** SHA-256 628fb7059a9d9b809abc1ec6842f4346b038916adb367a7556af4c91adf61dca for 2026-10-25_student_quality_predictor_frozen_v1.json; deterministic CPU script student_quality_predictor_v1.py. No repo or frozen-file edit, GPU, cloud, WRX, console or private asset access.

## Heldout first
11 fitted MEASURED-HOST-GPU G2 fixed-set rows; 5 named holdout scores; trained ridge alpha 0.02 fixed before holdout. Target general NLL nats per token, same fixed G2 val seed1996 n1024/family. Predictors are log dense matrix+embedding P (ANALYTIC per experiments/t64_quality/t64cs_hybrid.py §footprint_report), log student exposures, Engram v2 12x indicator, and LR2e-3 indicator. Heldout **MAE 0.012696; RMSE 0.018915; max 0.039094; train-LOO band 0.060000; coverage 5/5**. Full actual/predicted/error table heldout_validation.md; all runs/tokens/vocab/results/sources measured_runs.md.

**Code-level accounting correction:** experiments/t64_quality/t64cs_hybrid.py lines 407-411 construct EngramV2 when engram_v2 is specified even though use_engram=false; forward at 593-594 or 656-657 executes it. The model fits its table-size indicator separately; 805M table entries are not ordinary dense compute parameters. Width512 and vocabulary8192 are constant in every fitted run, so their effects, and MoE effect, are UNIDENTIFIABLE. The 3-loop row appears only in holdout. The two-group geometry is interpolated and receives an explicit HYPOTHESIS extra uncertainty margin. LR protocol changed between cohorts. This regression is associative, not causal.

## Frozen predictions (model supported where numerical; unsupported deliberately null)

| ID | GxPxL / width / FFN / V / family | Tokens | Prediction and interval | Extrapolation |
|---|---|---|---|---|
| X0_G1_P3_L4_F1024_V8 | 1x3x4 / 512 / 1024 / 8192 / dense | 2799697920 | 3.159020 [3.079020,3.239020] | existing_X0_geometry_2p8B_but_lr_not_matched |
| D2_F1344_V8 | 2x2x2 / 512 / 1344 / 8192 / dense | 2799697920 | 3.042338 [2.882338,3.202338] | new_two_group_geometry_interpolated |
| D3_SMALLENGRAM_F1024_V8 | 3x2x2 / 512 / 1024 / 8192 / dense | 2799697920 | 3.104922 [2.984922,3.224922] | crossed_token_and_engram_axes |
| D3_F1024_V8 | 3x2x2 / 512 / 1024 / 8192 / dense | 2799697920 | 3.024115 [2.964115,3.084115] | within observed model feature ranges |
| D3_F1344_V8 | 3x2x2 / 512 / 1344 / 8192 / dense | 2799697920 | 3.005617 [2.945617,3.065617] | within observed model feature ranges |
| D4_F1344_V8 | 4x2x2 / 512 / 1344 / 8192 / dense | 2799697920 | 2.977585 [2.877585,3.077585] | within observed model feature ranges |
| D5_F1344_V8 | 5x2x2 / 512 / 1344 / 8192 / dense | 2799697920 | 2.954907 [2.854907,3.054907] | within observed model feature ranges |
| D3_L3_F1344_V8 | 3x2x3 / 512 / 1344 / 8192 / dense | 2799697920 | UNIDENTIFIABLE (null) | recurrence_not_identifiable |
| D5_F1472_V8 | 5x2x2 / 512 / 1472 / 8192 / dense | 2799697920 | UNIDENTIFIABLE (null) | FFN_out_of_fit |
| D5_F1344_V12 | 5x2x2 / 512 / 1344 / 12288 / dense | 2799697920 | UNIDENTIFIABLE (null) | vocabulary_not_measured |
| D5_F1344_V16 | 5x2x2 / 512 / 1344 / 16384 / dense | 2799697920 | UNIDENTIFIABLE (null) | vocabulary_not_measured |
| D5_W576_F1344_V8 | 5x2x2 / 576 / 1344 / 8192 / dense | 2799697920 | UNIDENTIFIABLE (null) | width_not_measured |
| A2_MOE10_F640_V8 | 5x2x2 / 512 / 704 / 8192 / MoE_top1_10x640 | 2999975936 | UNIDENTIFIABLE (null) | FFN_out_of_fit, MoE_not_identifiable, tokens_beyond_fit |
| D5_F1344_V8_T10B | 5x2x2 / 512 / 1344 / 8192 / dense | 10000007168 | UNIDENTIFIABLE (null) | tokens_beyond_fit |

Numerical intervals = ANALYTIC train-only LOO bands + HYPOTHESIS shape-transfer margin (0.02, 0.04, 0.06, or 0.10 nats as indicated by the generator), NOT 95% coverage. No interval manufactured for unmeasured width/vocab/MoE/FFN/long-token effects. Even supported 4-group and 5-group 2.8B are cross-axis group x token generalization rather than literal matched observations. No latency inference or SIM-SUM edits. The source capacity CSV only defines candidate geometry, not quality training labels. HYPOTHESIS exposure grids (90M: 4B-10B; 200M: 8B-20B) from docs/research_notes/2026-10-25_token_budget_full_report_chatgpt_v1.md §2/§10 are not fitted saturation points; both extend far beyond 2,799,697,920 fitted maximum.

## Decision / most valuable missing data
Pre-register first (when owner lifts the pause) a matched paired-seed 8K width512 F1344 dense **4x2x2 vs 5x2x2** comparison at 2.8B student exposures, same optimizer, data mix and G2 fixed evaluation; evaluate shared-byte-span BPB and MC600, plus Tick feasibility independently. Next F1024 vs F1344 at 3x2x2 with identical token budget. Do not rank 12K/16K, width576, F1472, 3-loop or MoE from null predictions. Avoid the KD stage2 and Nemotron smoke until explicitly unpaused.

Missing high-information measurements: (1) matched-tokenizer BPB 8/12/16K; (2) width512 vs576 controlled; (3) same-depth F1024/1344/1472 and 2-vs-3 loops; (4) MoE-vs-dense matched initialization, training and paired seeds; (5) multi-budget 650M/2.8B/10B run with identical curriculum, QAT/cooling and sources; (6) Engram-v2 trained-on vs muted lookup with same checkpoints. The 3B MoE one-seed gain 2.8607 vs 2.8857 is an upcycle result, not a transferable sparse coefficient; 10B CDB3 2.8097 changed the source mix (2026-10-22_a2_3b_fixedset_verdict_v1.md §fixed-set; 2026-10-23_cdb3_10b_fixedset_review_v1.md §Registered fixed set; 2026-10-21_cdb3_long_run_spec_v1.md §Recipe).

## RESULT
Built: executable deterministic script; 16 exact G2 measured rows plus 5 excluded measured rows, 5-row heldout table, JSON freeze with 14 candidate geometries, note and SHA256SUMS. Evidence paths in measured_runs.md and frozen JSON. UNKNOWN vocabulary/width/MoE response, 10B same-mix slope, true width-specific head behavior, independent 3-loop gain. Recommendation: only narrow paired dense depth trial first; t64-codesign may commit frozen JSON unchanged.
STATUS: DONE
