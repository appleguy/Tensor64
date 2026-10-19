# Capacity candidates: SOL5-calibrated simulator screen

**Evidence label:** SIM, SOL5-calibrated, no held-out yet. All latency points are simulator predictions or explicitly labeled frozen scenarios; no candidate architecture has a physical end-to-end result.

## Part 1 — MoE line history

| Run | Total / active params | Tokens | Results vs matched dense | Decision |
|---|---:|---:|---|---|
| A2 shared-KV dense | 15.477M / 15.477M | 98.304M | FineWeb NLL 4.1539; Pan Docs 4.446042 | Matched 12k control. |
| M3 route-tied top-2 MoE | 91.040M / ~20.261M (derived) | 98.304M | FineWeb 3.7310 (-0.4229); Pan Docs 4.213611 (-0.232431); expert-drop 0.0058; MC600 absent | Best small matched-token series result, not size/compute matched; no park/promote decision found. |
| MoE32 INT4-QAT | E128 34.417M; E256 59.583M | none | Four canaries prepared; no CUDA training or quality receipt | Not a trained/parked model; admission gates remained unmet. |
| L120 / L130 | 35.695M / 35.694M; active unscored | 1.000079B each | 48x128 generation receipts, no scored validation NLL or MC result found | No park/promote decision found. |

Sources: `docs/research_notes/2026-10-12_ultra_g3_physical_rsp_and_mature_moe_checkpoint.md`, `2026-10-12_mac_mature_A2_E1_M3_verified_sha256_v1.json`, `2026-10-12_pandocs_M3_12k_external_holdout_v1.json`, `2026-10-13_moe32_qat_cuda_and_native_decoder_admission_checkpoint.md`, and WRX80 L120/L130 generation receipts noted in the recovered baseline gate. These facts are copied from the recovered task artifact; no WRX80 jobs were touched.

## Part 2 — calibration and R0 gate

The resident stage coefficients were re-fit on accepted SOL5 `video_cached_wait_run2` (`b54957660fe7708136fbd642565e332a545f52767c8dc18328f3a34bf83aa429`) using its five decode/prefill rows. The model's measured feature point is d=512, 8 query heads, 2 KV heads, 3 physical layers, 4 loops, FFN=1024, context=128, full 8192x512 head. The new table is separate from the pre-SOL5 table; the old calibration was not edited.

Measured SOL5 stage rows sum to 439.229 ms; the recalibrated coefficient model predicts 438.894 ms. Adding the measured 0.585 ms residual gives 439.479 ms versus 439.815 ms MEASURED-PHYS (-0.076%). Gate: **PASS** at 1%.
R0 plus the separate L110 Engram E2E proxy is 447.549 ms. This is an ANALYTIC proxy, not a physical L255 run. Its 528 B row fetch and 8.070 ms E2E came from `docs/research_notes/2026-10-15_engram_e2e_integration_v1.md` / `2026-10-16_engram_capacity_recommendation_v1.md`.

Cross-build check: no-head R0 is 405.062 ms; adding the documented 10.349 ms cached-ACT build difference from `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` predicts 415.411 ms versus `video_stream_run3`'s 416.488 ms resident control. Residual -1.077 ms (-0.259%). This cross-build residual is reported and does not stop W1.

The stream primitive uses physical stage rows for norm, quant, GEMV, epilogue and act, with shape counts; it separately fits CPU row/element work missing from those five stage counters, PI PWD=5 transfer time/setup, residual wait from transfer-window overrun, and resident-stage slowdown during PI. The legacy `recalibrated_simulator_v2.py` output remains frozen and is explicitly deprecated for candidate ranking: its 4.194M comment is wrong (the expression is 6.291M MAC), and its ~55.96 ms case-2 estimate misses the 115.894 ms measured added cost by ~2.07x. The new stream model does not rewrite that historical result.

### Stream leave-one-out

| Held-out case | Measured added ms | Predicted ms | Residual |
|---:|---:|---:|---:|
| 1 | 56.745 | 57.234 | +0.86% |
| 2 | 115.894 | 115.610 | -0.24% |
| 3 | 237.524 | 237.845 | +0.14% |

The five named stage counters are measured physical values; fitted slopes are based on only three sizes (2 distinct shapes, with the largest case two copies of the 4096-wide FFN). New widths, layer placements, expert routing, CPU/RSP split, INT8/INT2, and batch-k are `SIM-EXTRAP` or analytic frozen scenarios. The hold-out residuals are internal leave-one-size-out checks on the same physical capture, not independent held-out validation.

## Part 3 — candidate set and Pareto

The JSON candidate `config` uses the requested `T64CSConfig` fields directly: d_model, n_heads, n_kv_heads, n_physical_layers, loops, loops_per_group, shared_ffn_hidden, use_moe, num_experts, expert_ffn_hidden, top_k, route_mode, moe_route_source, core_resident, n_groups, engram_v2 and head_rank. The stage model keeps K/V projection counts once per physical layer, as in the SOL5 calibration; this is an explicit schedule assumption, not a claim about another loop-sharing configuration.

Anchor mapping: R0 is the SOL5 resident feature shape without an Engram E2E stage; R0_engram_1p5x matches L255's 1.5x rows from `experiments/t64_quality/queue_long_v2_append_wave27_l255_wsd.json`; R1 and R2 carry that same table to match L257 and L258. The older ledger's L257 615 ms / +0.32 MiB estimate (`docs/research_notes/ULTRA_DECISION_LEDGER.md:148`) used a factorized-head assumption, while the L257 training config (`experiments/t64_quality/queue_long_v2_append_wave32_l257_ffn2048.json`) has no `head_rank`; this report uses the full tied head. The refreshed R1 time and RDRAM screen therefore are not a direct replacement for the older configuration's number.

INT4/INT8/INT2 storage uses the W1 task convention of packed codes plus 2 B per 64 weights. The trainer's present fake-INT4 tile exporter instead records one FP16 scale per 8x64 tile; these are different byte contracts, so storage bytes below are planning estimates and require an exporter binding before ROM build.
MoE routing separates router GEMV from CPU top-k. Both use an 11 MMAC/s-equivalent CPU midpoint for the analytical screen; top-k is approximated as `n_experts × top_k` comparisons per routing call. No physical CPU router/top-k timing exists, so both are scenario terms.

Streamed core family uses `core_resident=false`, `n_groups>1`: each distinct group is read once/token and looped in RDRAM. The memory rows count one active group plus zero or one prefetch group. Double buffering is true only when the two-bank high-water fits 7,597,480 B; a one-bank schedule can still fit and is reported separately.

### Engram versus expert capacity at the fixed 56 MiB payload budget

The comparison includes the baseline resident dense model payload and Engram projections, and applies the W1 INT4 byte convention. One 512-wide expert bank here means one expert in each of the three physical layers.

| Engram table | Table bytes | Projection bytes | Dense core/head bytes | Remaining for experts | 512-wide one-expert/layer banks |
|---|---:|---:|---:|---:|---:|
| none | 0 | 0 | 5,784,352 | 52,656,832 | 42.0 |
| 1x | 35,651,584 | 279,072 | 5,784,352 | 17,005,248 | 13.6 |
| 1.5x | 53,477,376 | 279,072 | 5,784,352 | -820,544 | -0.7 |

### Pareto at ≤1,000 ms/token

| Candidate | Unique params | Active params/token | ms/token | Binding resource | Scenario flags |
|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int2 | 10.88M | 10.88M | 128.7 [101.1, 189.5] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d512_l3_f1536_x1_int2 | 13.24M | 13.24M | 152.1 [118.4, 226.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l3_f1024_x1_int2 | 14.10M | 14.09M | 159.7 [123.4, 239.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d512_l3_f2048_x1_int2 | 15.60M | 15.60M | 175.5 [135.7, 263.2] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l3_f1536_x1_int2 | 17.05M | 17.04M | 187.4 [143.4, 284.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d768_l3_f1024_x1_int2 | 17.80M | 17.79M | 194.6 [148.4, 296.2] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l3_f2048_x1_int2 | 19.99M | 19.99M | 215.1 [163.4, 328.9] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d768_l3_f1536_x1_int2 | 21.34M | 21.33M | 226.7 [171.2, 348.8] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d768_l4_f1024_x1_int2 | 21.64M | 21.63M | 242.9 [186.7, 366.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d512_l6_f1536_x1_int2 | 22.29M | 22.28M | 270.6 [213.7, 395.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l6_f1024_x1_int2 | 22.95M | 22.94M | 277.6 [218.5, 407.5] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_token_id_hash_held_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_token_id_hash_refetch_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_prev_token_held_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_prev_token_refetch_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_early_layer_held_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_early_layer_refetch_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_token_id_hash_held_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_token_id_hash_refetch_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_prev_token_held_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_prev_token_refetch_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_early_layer_held_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_early_layer_refetch_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_token_id_hash_held_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_token_id_hash_refetch_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_prev_token_held_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_prev_token_refetch_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_early_layer_held_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_early_layer_refetch_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_token_id_hash_held_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_token_id_hash_refetch_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_prev_token_held_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_prev_token_refetch_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_early_layer_held_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_early_layer_refetch_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| sd_topic_bank_512mb_catalog | 313.07M | 40.57M | 535.6 [499.6, 573.7] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; needs-trainer-work |

### Pareto at ≤667 ms/token

| Candidate | Unique params | Active params/token | ms/token | Binding resource | Scenario flags |
|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int2 | 10.88M | 10.88M | 128.7 [101.1, 189.5] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d512_l3_f1536_x1_int2 | 13.24M | 13.24M | 152.1 [118.4, 226.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l3_f1024_x1_int2 | 14.10M | 14.09M | 159.7 [123.4, 239.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d512_l3_f2048_x1_int2 | 15.60M | 15.60M | 175.5 [135.7, 263.2] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l3_f1536_x1_int2 | 17.05M | 17.04M | 187.4 [143.4, 284.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d768_l3_f1024_x1_int2 | 17.80M | 17.79M | 194.6 [148.4, 296.2] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l3_f2048_x1_int2 | 19.99M | 19.99M | 215.1 [163.4, 328.9] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d768_l3_f1536_x1_int2 | 21.34M | 21.33M | 226.7 [171.2, 348.8] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d768_l4_f1024_x1_int2 | 21.64M | 21.63M | 242.9 [186.7, 366.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d512_l6_f1536_x1_int2 | 22.29M | 22.28M | 270.6 [213.7, 395.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| dense_d640_l6_f1024_x1_int2 | 22.95M | 22.94M | 277.6 [218.5, 407.5] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_token_id_hash_held_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_token_id_hash_refetch_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_prev_token_held_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_prev_token_refetch_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_early_layer_held_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e8_f512_k1_early_layer_refetch_int2 | 27.42M | 30.95M | 398.8 [358.2, 471.3] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_token_id_hash_held_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_token_id_hash_refetch_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_prev_token_held_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_prev_token_refetch_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_early_layer_held_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e16_f512_k1_early_layer_refetch_int2 | 46.30M | 30.96M | 399.9 [359.3, 472.4] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_token_id_hash_held_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_token_id_hash_refetch_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_prev_token_held_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_prev_token_refetch_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_early_layer_held_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e32_f512_k1_early_layer_refetch_int2 | 84.08M | 30.98M | 402.1 [361.5, 474.6] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_token_id_hash_held_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_token_id_hash_refetch_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_prev_token_held_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_prev_token_refetch_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_early_layer_held_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| moe_e64_f512_k1_early_layer_refetch_int2 | 159.62M | 31.03M | 406.6 [366.0, 479.1] | RSP GEMV+head | ANALYTIC-FROZEN-PREDICTION; needs-trainer-work |
| sd_topic_bank_512mb_catalog | 313.07M | 40.57M | 535.6 [499.6, 573.7] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; needs-trainer-work |

Frontiers are Pareto filters over unique stored parameters (maximize) and median ms/token (minimize), after RDRAM/SC64 feasibility. Active params/token is shown as a separate column; it is not an optimization objective. Multiple equal-point rows can remain when geometry/scenario provenance differs. Full per-candidate Markdown rows, including resource terms and flags, are in `codesign/results/capacity-candidates-v1/candidate_rows.md`.

### Amdahl shares for R0 and frontier points

| Candidate | RSP GEMV + head | Attention RSP | CPU stages | PI wait | Binding |
|---|---:|---:|---:|---:|---|
| R0 | 56.0% | 5.5% | 38.5% | 0.0% | RSP GEMV+head |
| dense_d512_l3_f1024_x1_int2 | 58.1% | 4.7% | 37.3% | 0.0% | RSP GEMV+head |
| dense_d512_l3_f1536_x1_int2 | 60.0% | 4.0% | 36.0% | 0.0% | RSP GEMV+head |
| dense_d640_l3_f1024_x1_int2 | 61.5% | 4.7% | 33.8% | 0.0% | RSP GEMV+head |
| dense_d512_l3_f2048_x1_int2 | 61.4% | 3.4% | 35.1% | 0.0% | RSP GEMV+head |
| dense_d640_l3_f1536_x1_int2 | 63.5% | 4.0% | 32.5% | 0.0% | RSP GEMV+head |
| dense_d768_l3_f1024_x1_int2 | 64.3% | 4.7% | 31.1% | 0.0% | RSP GEMV+head |
| dense_d640_l3_f2048_x1_int2 | 65.0% | 3.5% | 31.4% | 0.0% | RSP GEMV+head |
| dense_d768_l3_f1536_x1_int2 | 66.3% | 4.0% | 29.7% | 0.0% | RSP GEMV+head |
| dense_d768_l4_f1024_x1_int2 | 62.6% | 5.0% | 32.4% | 0.0% | RSP GEMV+head |
| dense_d512_l6_f1536_x1_int2 | 56.9% | 4.5% | 38.6% | 0.0% | RSP GEMV+head |
| dense_d640_l6_f1024_x1_int2 | 57.6% | 5.4% | 37.0% | 0.0% | RSP GEMV+head |
| moe_e8_f512_k1_token_id_hash_held_int2 | 58.1% | 6.1% | 35.8% | 0.0% | RSP GEMV+head |
| moe_e8_f512_k1_token_id_hash_refetch_int2 | 58.1% | 6.1% | 35.8% | 0.0% | RSP GEMV+head |
| moe_e8_f512_k1_prev_token_held_int2 | 58.1% | 6.1% | 35.8% | 0.0% | RSP GEMV+head |
| moe_e8_f512_k1_prev_token_refetch_int2 | 58.1% | 6.1% | 35.8% | 0.0% | RSP GEMV+head |
| moe_e8_f512_k1_early_layer_held_int2 | 58.1% | 6.1% | 35.8% | 0.0% | RSP GEMV+head |
| moe_e8_f512_k1_early_layer_refetch_int2 | 58.1% | 6.1% | 35.8% | 0.0% | RSP GEMV+head |
| moe_e16_f512_k1_token_id_hash_held_int2 | 58.0% | 6.0% | 36.0% | 0.0% | RSP GEMV+head |
| moe_e16_f512_k1_token_id_hash_refetch_int2 | 58.0% | 6.0% | 36.0% | 0.0% | RSP GEMV+head |
| moe_e16_f512_k1_prev_token_held_int2 | 58.0% | 6.0% | 36.0% | 0.0% | RSP GEMV+head |
| moe_e16_f512_k1_prev_token_refetch_int2 | 58.0% | 6.0% | 36.0% | 0.0% | RSP GEMV+head |
| moe_e16_f512_k1_early_layer_held_int2 | 58.0% | 6.0% | 36.0% | 0.0% | RSP GEMV+head |
| moe_e16_f512_k1_early_layer_refetch_int2 | 58.0% | 6.0% | 36.0% | 0.0% | RSP GEMV+head |
| moe_e32_f512_k1_token_id_hash_held_int2 | 57.6% | 6.0% | 36.4% | 0.0% | RSP GEMV+head |
| moe_e32_f512_k1_token_id_hash_refetch_int2 | 57.6% | 6.0% | 36.4% | 0.0% | RSP GEMV+head |
| moe_e32_f512_k1_prev_token_held_int2 | 57.6% | 6.0% | 36.4% | 0.0% | RSP GEMV+head |
| moe_e32_f512_k1_prev_token_refetch_int2 | 57.6% | 6.0% | 36.4% | 0.0% | RSP GEMV+head |
| moe_e32_f512_k1_early_layer_held_int2 | 57.6% | 6.0% | 36.4% | 0.0% | RSP GEMV+head |
| moe_e32_f512_k1_early_layer_refetch_int2 | 57.6% | 6.0% | 36.4% | 0.0% | RSP GEMV+head |
| moe_e64_f512_k1_token_id_hash_held_int2 | 57.0% | 5.9% | 37.1% | 0.0% | RSP GEMV+head |
| moe_e64_f512_k1_token_id_hash_refetch_int2 | 57.0% | 5.9% | 37.1% | 0.0% | RSP GEMV+head |
| moe_e64_f512_k1_prev_token_held_int2 | 57.0% | 5.9% | 37.1% | 0.0% | RSP GEMV+head |
| moe_e64_f512_k1_prev_token_refetch_int2 | 57.0% | 5.9% | 37.1% | 0.0% | RSP GEMV+head |
| moe_e64_f512_k1_early_layer_held_int2 | 57.0% | 5.9% | 37.1% | 0.0% | RSP GEMV+head |
| moe_e64_f512_k1_early_layer_refetch_int2 | 57.0% | 5.9% | 37.1% | 0.0% | RSP GEMV+head |
| sd_topic_bank_512mb_catalog | 60.6% | 4.5% | 34.9% | 0.0% | RSP GEMV+head |

CPU stages do not exceed RSP GEMV+head on these single-token frontiers. In the same R0 geometry with the frozen INT2 rate, the CPU share is 42.5% versus 51.5% RSP GEMV+head.
After batch-k GEMV acceleration, CPU stages are the bottleneck for larger verification batches: CPU-only work is 674.0 ms at k=4 and 1348.1 ms at k=8, versus GEMV+head verify 580.6 / 971.5 ms. These verify costs scale with k before division by accepted tokens, so CPU-stage work must be included when evaluating k≥4.

### Frozen kernel-rate inputs

| Kernel scenario | Median MMAC/s | Frozen 80% interval | Evidence |
|---|---:|---:|---|
| current INT4 | 121 | [108, 134] | MEASURED-PHYS baseline + frozen interval |
| per-row-scale INT4 | 150 | [115, 185] | ANALYTIC-FROZEN-PREDICTION |
| INT8 | 65 | [40, 105] | ANALYTIC-FROZEN-PREDICTION |
| signed INT2 | 145 | [80, 230] | ANALYTIC-FROZEN-PREDICTION |

### Review points

| Candidate | Unique / active params | ms/token | RDRAM / SC64 payload | Why it is useful |
|---|---:|---:|---:|---|
| R0 | 10.89M / 30.93M | 439.5 | 6,498,368 / 5,784,352 B | SOL5 in-sample anchor; Engram-free physical decoder shape. |
| R0_engram_1x | 78.52M / 31.46M | 447.5 | 6,779,776 / 41,715,008 B | Base L255-scale table proxy; tests the memory/time premium. |
| R0_engram_1p5x | 112.08M / 31.46M | 447.5 | 6,779,776 / 59,540,800 B | 1.5x rows matches the current knowledge-table scale. |
| R1_ffn2048 | 116.80M / 50.33M | 661.3 | 9,323,392 / 62,047,552 B | Exact L257 width and 1.5x Engram config; current full-head RDRAM estimate exceeds the safety ceiling. |
| R1_ffn2048_dense_only | 15.61M / 49.81M | 653.3 | 9,041,984 / 8,291,104 B | Separates FFN-width cost from the 1.5x Engram table. |
| R2_loops6 | 112.08M / 44.83M | 644.7 | 6,781,408 / 59,542,432 B | L258 loop-depth anchor with L255's 1.5x Engram table. |
| stream_f512_per_pass_int4_pingpong | 27.02M / 44.30M | 825.6 | 5,989,936 / 14,352,352 B | Compares one-use versus reused FFN banks under measured PI/overlap primitives. |
| moe_e64_f512_k1_token_id_hash_held_int2 | 159.62M / 31.03M | 406.6 | 5,960,768 / 47,050,528 B | Separates expert-pool capacity, top-k active work, route lead, and expert INT2 scenario. |
| shared_core_loop_lora_r8 | 11.53M / 31.57M | 444.8 | 6,837,824 / 6,123,808 B | Adds recurrence specialization; needs trainer implementation. |
| sd_topic_bank_512mb_catalog | 313.07M / 40.57M | 535.6 | 7,438,400 / 22,666,016 B | Shows SD as a topic-switch bulk store; no random SD reads are charged per token. |

### Analytic kernel scenarios

Frozen rate rows from `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` replace the old generic 0.5x/1.0x/1.5x knobs: current INT4 121 MMAC/s; row-scale INT4 150 [115,185]; INT8 65; signed INT2 145 [80,230]; batch-k INT4 k=2/4/8 at 160/205/245 MMAC/s. Only current INT4 is MEASURED-PHYS. CPU GEMV is an ANALYTIC frozen prior of 9–13 MMAC/s; the 1/16 CPU/RSP row uses the source's 125 [100,145] MMAC/s total split estimate.

The baseline Amdahl partition is RSP GEMV+head 56.0%, attention RSP 5.5%, CPU stages 38.5%, PI wait 0.0%. After a kernel-rate scenario raises GEMV throughput, the remaining norm/quant/epilogue/activation/softmax CPU stages stay large; if CPU stages exceed the GEMV+head slice at a candidate point, CPU-stage work becomes the next target.

Batch-k is only a speculative/multi-token verification scenario. Each row pays draft cost + one k-column verify pass, scales per-token CPU/attention stages and the head by k without amortization, and divides by `1 + p + … + p^(k−1)` expected accepted tokens. No acceptance rate is asserted. Prompt lookup cost is zero only as an optimistic upper bound; n-gram lookup uses the measured coalesced PI-row latency proxy; early-loop self-draft costs one quarter of the base body GEMV at the default four-loop anchor.

| Draft | k | p=.3 | p=.5 | p=.7 | p=.9 |
|---|---:|---:|---:|---:|---:|
| prompt_lookup | 2 | 582.5 [519.7, 662.6] | 504.8 [450.4, 574.2] | 445.4 [397.4, 506.7] | 398.5* [355.6, 453.3] |
| prompt_lookup | 4 | 953.5 [854.9, 1103.8] | 720.6 [646.1, 834.2] | 533.4 [478.2, 617.5] | 392.9* [352.3, 454.8] |
| prompt_lookup | 8 | 1759.0 [1583.9, 2088.8] | 1261.3 [1135.7, 1497.8] | 799.9 [720.3, 949.9] | 441.2 [397.3, 523.9] |
| ngram_table_lookup | 2 | 582.5 [519.7, 662.6] | 504.8 [450.4, 574.3] | 445.5 [397.4, 506.7] | 398.6* [355.6, 453.4] |
| ngram_table_lookup | 4 | 953.6 [854.9, 1103.8] | 720.6 [646.1, 834.2] | 533.4 [478.3, 617.5] | 392.9* [352.3, 454.8] |
| ngram_table_lookup | 8 | 1759.1 [1583.9, 2088.8] | 1261.3 [1135.7, 1497.8] | 800.0 [720.3, 949.9] | 441.2 [397.3, 523.9] |
| early_loop_self_draft | 2 | 660.3 [597.5, 740.4] | 572.2 [517.8, 641.7] | 504.9 [456.9, 566.2] | 451.8 [408.8, 506.6] |
| early_loop_self_draft | 4 | 1024.9 [926.3, 1175.1] | 774.6 [700.0, 888.1] | 573.3 [518.2, 657.4] | 422.3* [381.7, 484.2] |
| early_loop_self_draft | 8 | 1829.8 [1654.7, 2159.6] | 1312.1 [1186.5, 1548.5] | 832.1 [752.5, 982.1] | 459.0 [415.0, 541.7] |

A trailing asterisk marks a speculative point below the single-token R0 estimate at that acceptance rate.

### Unmodeled trainer work and limits

Per-layer embeddings (8K × 128/256/512 × layers), INT2 QAT/runtime, per-loop LoRA deltas (ranks 2/4/8 on q/o/gate/up/down), external streamed-FFN runtime, token-hash routing and SD topic-bank staging are marked `needs-trainer-work` in the candidate JSON. LoRA entries report unique parameters and MACs per loop. The SD row stores a 512 MB catalog on card and stages a 16 MiB topic bank to SDRAM at 22.17 MB/s (about 756.8 ms/switch); it charges no per-token random reads. Custom inputs can specify `sd_random_reads_per_token`, priced at the MEASURED-PHYS 0.793 ms p50 per 512 B from `2026-10-17_sd_measured_v1.md`.

No candidate is selected here. The result is a resource/latency screen for W2 probe selection, not a quality estimate or training recommendation.
