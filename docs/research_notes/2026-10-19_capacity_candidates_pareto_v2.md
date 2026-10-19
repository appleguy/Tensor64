# Capacity candidates Pareto v2 (W1 capacity screen v2.1)

**Scope and evidence.** This is a SOL5-calibrated simulator screen. It is not a physical end-to-end result for any candidate architecture. Physical inputs are labeled `MEASURED-PHYS`; model-derived costs are `SIM` or `SIM-EXTRAP`; deliberately simplified scenarios are `ANALYTIC`. Raw input locators and digests are in the `predictions.json` calibration and stream-fit snapshots.

## Change log vs v1

MoE expert FFNs now use the fitted streamed-FFN stage counts, CPU row/element overhead, PI service, and resident slowdown instead of pure-MAC-only cost; INT2/INT8 scale only the expert GEMV component. `_stream_counts` now uses candidate `d_model`. Held prefetched experts count a current and next-token expert bank in RDRAM; `at_layer/current` count one held bank and refetch rows count two active-expert banks. LoRA and per-layer embedding projections remain pure-MAC lower bounds. The fitted transfer setup is negative (-0.146 ms) and is clamped to 0 ms for prediction; the raw fit is retained in the snapshot. SD Engram candidates use the card table capacity, omit Engram's 528 B SDRAM row traffic, add the H=8 read profile plus the existing 8.070 ms Engram compute proxy, and account for measured zero-overlap SD/PI serialization.

SD evidence: `docs/research_notes/2026-10-17_sd_measured_v1.md`, §§2–4. The physical 64 KiB PI+512 B SD test measured 4.467 ms DMA alone and 5.290 ms for both sequential and concurrent issue; family A-D SD reads therefore add 0.82 ms per 512 B SD operation to PI-bus occupancy, in addition to their listed token-path lookup cost. The H=8 unbatched lookup profile adds 7.58 ms/token and the clustered scenario adds 0.98 ms/token. These measured profiles are schedule inputs; SD Engram runtime integration remains unmeasured.

## MoE v1 → v2.1 latency change on the old frontier

These are every MoE candidate ID that appeared on either v1 budget frontier. v1 predictions charged expert work as pure GEMV; v2.1 applies fitted streamed-FFN costs. The v1 JSON is preserved at `codesign/results/capacity-candidates-v1/predictions.json`.

| Candidate | v1 ms/token | v2.1 ms/token [80%] | Delta ms | v2.1 RDRAM B | Evidence |
|---|---:|---:|---:|---:|---|
| moe_e16_f512_k1_early_layer_held_int2 | 399.9 | 506.5 [462.7, 583.6] | +106.6 | 6,585,152 | SIM-EXTRAP; stream-fit.json |
| moe_e16_f512_k1_early_layer_refetch_int2 | 399.9 | 506.9 [463.1, 584.0] | +107.0 | 5,700,416 | SIM-EXTRAP; stream-fit.json |
| moe_e16_f512_k1_prev_token_held_int2 | 399.9 | 506.5 [462.7, 583.6] | +106.6 | 6,585,152 | SIM-EXTRAP; stream-fit.json |
| moe_e16_f512_k1_prev_token_refetch_int2 | 399.9 | 506.9 [463.1, 584.0] | +107.0 | 5,700,416 | SIM-EXTRAP; stream-fit.json |
| moe_e16_f512_k1_token_id_hash_held_int2 | 399.9 | 506.5 [462.7, 583.6] | +106.6 | 6,585,152 | SIM-EXTRAP; stream-fit.json |
| moe_e16_f512_k1_token_id_hash_refetch_int2 | 399.9 | 506.9 [463.1, 584.0] | +107.0 | 5,700,416 | SIM-EXTRAP; stream-fit.json |
| moe_e32_f512_k1_early_layer_held_int2 | 402.1 | 508.7 [464.9, 585.8] | +106.6 | 6,598,208 | SIM-EXTRAP; stream-fit.json |
| moe_e32_f512_k1_early_layer_refetch_int2 | 402.1 | 509.1 [465.3, 586.3] | +107.0 | 5,713,472 | SIM-EXTRAP; stream-fit.json |
| moe_e32_f512_k1_prev_token_held_int2 | 402.1 | 508.7 [464.9, 585.8] | +106.6 | 6,598,208 | SIM-EXTRAP; stream-fit.json |
| moe_e32_f512_k1_prev_token_refetch_int2 | 402.1 | 509.1 [465.3, 586.3] | +107.0 | 5,713,472 | SIM-EXTRAP; stream-fit.json |
| moe_e32_f512_k1_token_id_hash_held_int2 | 402.1 | 508.7 [464.9, 585.8] | +106.6 | 6,598,208 | SIM-EXTRAP; stream-fit.json |
| moe_e32_f512_k1_token_id_hash_refetch_int2 | 402.1 | 509.1 [465.3, 586.3] | +107.0 | 5,713,472 | SIM-EXTRAP; stream-fit.json |
| moe_e64_f512_k1_early_layer_held_int2 | 406.6 | 513.2 [469.1, 590.3] | +106.6 | 6,624,320 | SIM-EXTRAP; stream-fit.json |
| moe_e64_f512_k1_early_layer_refetch_int2 | 406.6 | 513.6 [469.5, 590.7] | +107.0 | 5,739,584 | SIM-EXTRAP; stream-fit.json |
| moe_e64_f512_k1_prev_token_held_int2 | 406.6 | 513.2 [469.1, 590.3] | +106.6 | 6,624,320 | SIM-EXTRAP; stream-fit.json |
| moe_e64_f512_k1_prev_token_refetch_int2 | 406.6 | 513.6 [469.5, 590.7] | +107.0 | 5,739,584 | SIM-EXTRAP; stream-fit.json |
| moe_e64_f512_k1_token_id_hash_held_int2 | 406.6 | 513.2 [469.1, 590.3] | +106.6 | 6,624,320 | SIM-EXTRAP; stream-fit.json |
| moe_e64_f512_k1_token_id_hash_refetch_int2 | 406.6 | 513.6 [469.5, 590.7] | +107.0 | 5,739,584 | SIM-EXTRAP; stream-fit.json |
| moe_e8_f512_k1_early_layer_held_int2 | 398.8 | 505.3 [461.6, 582.5] | +106.6 | 6,578,624 | SIM-EXTRAP; stream-fit.json |
| moe_e8_f512_k1_early_layer_refetch_int2 | 398.8 | 505.8 [462.0, 582.9] | +107.0 | 5,693,888 | SIM-EXTRAP; stream-fit.json |
| moe_e8_f512_k1_prev_token_held_int2 | 398.8 | 505.3 [461.6, 582.5] | +106.6 | 6,578,624 | SIM-EXTRAP; stream-fit.json |
| moe_e8_f512_k1_prev_token_refetch_int2 | 398.8 | 505.8 [462.0, 582.9] | +107.0 | 5,693,888 | SIM-EXTRAP; stream-fit.json |
| moe_e8_f512_k1_token_id_hash_held_int2 | 398.8 | 505.3 [461.6, 582.5] | +106.6 | 6,578,624 | SIM-EXTRAP; stream-fit.json |
| moe_e8_f512_k1_token_id_hash_refetch_int2 | 398.8 | 505.8 [462.0, 582.9] | +107.0 | 5,693,888 | SIM-EXTRAP; stream-fit.json |

## INT4-only Pareto

The primary front uses unique stored parameters versus median ms/token after RDRAM/SC64 feasibility filtering. It excludes INT2, INT8, INT4_ROW_SCALE, and any row with an `ANALYTIC-FROZEN-PREDICTION` kernel. INT4 Engram layout scenarios remain included with their scenario labels.

### ≤667 ms/token

| Candidate | Unique params | Active params/token | ms/token [80%] | Binding resource | Evidence / source |
|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int4 | 10.88M | 10.88M | 143.8 [134.1, 154.4] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x2_int4 | 10.89M | 17.56M | 242.4 [225.5, 259.2] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x3_int4 | 10.89M | 24.25M | 340.9 [316.7, 365.1] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| stream_f512_per_pass_int4_resident | 15.61M | 24.25M | 431.6 [387.8, 475.3] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d256 | 17.57M | 31.33M | 442.7 [414.5, 471.7] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d512 | 24.26M | 31.72M | 446.0 [417.6, 475.0] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| R0_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 476.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| lookup_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 476.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| A_engram_sd_14x_clustered | 950.94M | 31.46M | 448.5 [416.6, 480.5] | RSP GEMV+head | ANALYTIC-SCENARIO: locality-preserving Engram hashing; predictions.json stage provenance |

### ≤1,000 ms/token

| Candidate | Unique params | Active params/token | ms/token [80%] | Binding resource | Evidence / source |
|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int4 | 10.88M | 10.88M | 143.8 [134.1, 154.4] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x2_int4 | 10.89M | 17.56M | 242.4 [225.5, 259.2] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x3_int4 | 10.89M | 24.25M | 340.9 [316.7, 365.1] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| stream_f512_per_pass_int4_resident | 15.61M | 24.25M | 431.6 [387.8, 475.3] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d256 | 17.57M | 31.33M | 442.7 [414.5, 471.7] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d512 | 24.26M | 31.72M | 446.0 [417.6, 475.0] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| R0_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 476.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| lookup_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 476.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| A_engram_sd_14x_clustered | 950.94M | 31.46M | 448.5 [416.6, 480.5] | RSP GEMV+head | ANALYTIC-SCENARIO: locality-preserving Engram hashing; predictions.json stage provenance |

### Pending ROM 1a kernel/scenario rows

Rows below are feasible and below 1,000 ms/token but are not admitted to the INT4-only frontier because their kernel rates or execution terms remain frozen analytical predictions.

| Candidate | Format / scenario | Unique params | Active params | ms/token [80%] | Binding resource | Evidence source |
|---|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.88M | 10.88M | 128.7 [101.1, 189.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.89M | 17.56M | 218.6 [174.9, 314.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.89M | 24.25M | 308.4 [248.7, 439.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.89M | 30.93M | 398.2 [322.5, 564.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.24M | 13.24M | 152.1 [118.4, 226.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.24M | 22.28M | 265.4 [209.5, 388.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.25M | 31.33M | 378.6 [300.5, 550.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.25M | 40.37M | 491.8 [391.6, 712.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.60M | 15.60M | 175.5 [135.7, 263.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.60M | 27.00M | 312.1 [244.0, 461.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.61M | 38.40M | 448.7 [352.3, 660.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.61M | 49.81M | 585.3 [460.7, 859.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.11M | 13.11M | 160.4 [127.1, 233.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.12M | 22.02M | 280.2 [225.5, 400.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.12M | 30.93M | 399.9 [323.9, 567.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.12M | 39.85M | 519.7 [422.2, 734.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.26M | 16.25M | 191.6 [150.2, 282.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.26M | 28.31M | 342.6 [271.6, 498.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.26M | 40.37M | 493.5 [393.0, 714.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.27M | 52.43M | 644.5 [514.4, 930.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.40M | 19.40M | 222.8 [173.2, 331.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.41M | 34.60M | 404.9 [317.6, 596.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.41M | 49.81M | 587.1 [462.1, 861.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.41M | 65.01M | 769.2 [606.5, 1127.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.57M | 17.56M | 223.8 [179.1, 322.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.58M | 30.93M | 403.4 [326.7, 572.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.58M | 44.30M | 583.1 [474.2, 822.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.58M | 57.67M | 762.7 [621.8, 1072.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.29M | 22.28M | 270.6 [213.7, 395.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.29M | 40.37M | 497.0 [395.8, 719.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.30M | 58.46M | 723.4 [577.9, 1043.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.30M | 76.55M | 949.8 [760.0, 1367.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 14.09M | 159.7 [123.4, 239.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 22.94M | 271.3 [213.4, 398.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 31.78M | 382.9 [303.5, 557.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 40.63M | 494.5 [393.6, 716.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 17.04M | 187.4 [143.4, 284.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 28.84M | 326.8 [253.5, 487.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 40.63M | 466.1 [363.6, 691.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 52.43M | 605.5 [473.6, 895.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.99M | 19.99M | 215.1 [163.4, 328.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.00M | 34.73M | 382.3 [293.5, 577.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.00M | 49.48M | 549.4 [423.6, 825.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.00M | 64.23M | 716.5 [553.7, 1074.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 17.04M | 199.0 [155.1, 295.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 28.84M | 347.8 [275.2, 507.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 40.63M | 496.6 [395.2, 719.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 52.43M | 645.4 [515.3, 931.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.98M | 20.97M | 235.9 [181.8, 355.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.98M | 36.70M | 421.8 [328.6, 626.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.98M | 52.43M | 607.6 [475.3, 898.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.99M | 68.16M | 793.4 [622.1, 1170.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.95M | 22.94M | 277.6 [218.5, 407.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.95M | 40.63M | 500.8 [398.6, 725.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.96M | 58.33M | 724.0 [578.7, 1043.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.96M | 76.02M | 947.2 [758.8, 1361.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.80M | 17.79M | 194.6 [148.4, 296.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.80M | 29.29M | 329.5 [255.6, 491.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.80M | 40.80M | 464.3 [362.9, 687.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.81M | 52.30M | 599.2 [470.2, 882.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.34M | 21.33M | 226.7 [171.2, 348.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.34M | 36.37M | 393.7 [301.2, 597.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.34M | 51.41M | 560.6 [431.2, 845.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.35M | 66.45M | 727.6 [561.2, 1093.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.64M | 21.63M | 242.9 [186.7, 366.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.64M | 36.96M | 422.7 [329.7, 627.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.64M | 52.30M | 602.5 [472.7, 887.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.65M | 67.63M | 782.3 [615.7, 1148.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| R0_INT4_ROW_SCALE | INT4,INT4_ROW_SCALE; ANALYTIC-FROZEN-PREDICTION | 10.89M | 30.93M | 391.4 [353.9, 451.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_layer_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 10.89M | 24.25M | 389.5 [349.8, 448.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_layer_int2_pingpong | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 15.22M | 44.30M | 739.4 [661.4, 853.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_pass_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 15.61M | 24.25M | 389.8 [350.0, 448.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_pass_int2_pingpong | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 27.02M | 44.30M | 740.1 [662.0, 854.0] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f1024_per_layer_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 13.25M | 31.33M | 503.1 [437.7, 605.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f1024_per_layer_int2_pingpong | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 17.58M | 58.46M | 966.5 [836.9, 1166.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f1024_per_pass_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 22.68M | 31.33M | 550.3 [482.4, 652.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f2048_per_layer_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 17.96M | 45.48M | 730.4 [612.1, 918.8] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 505.3 [461.6, 582.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 520.5 [474.7, 566.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 505.8 [462.0, 582.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 505.3 [461.6, 582.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 505.8 [462.0, 582.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 505.3 [461.6, 582.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 505.8 [462.0, 582.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 553.0 [506.0, 630.1] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 696.4 [627.0, 773.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 707.3 [630.5, 784.2] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 677.8 [605.3, 812.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 677.8 [605.3, 812.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 677.8 [605.3, 812.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 772.3 [693.2, 907.0] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 687.1 [613.9, 760.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 657.6 [588.7, 792.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 657.6 [588.7, 792.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 657.6 [588.7, 792.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 752.1 [676.6, 886.8] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 59.26M | 981.5 [857.0, 1231.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 59.26M | 981.5 [857.0, 1231.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 59.26M | 981.5 [857.0, 1231.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 506.5 [462.7, 583.6] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 521.6 [475.8, 567.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 506.9 [463.1, 584.0] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 506.5 [462.7, 583.6] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 506.9 [463.1, 584.0] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 506.5 [462.7, 583.6] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 506.9 [463.1, 584.0] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 554.1 [507.1, 631.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 697.5 [628.0, 774.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 708.4 [631.5, 785.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 678.9 [606.4, 813.6] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 678.9 [606.4, 813.6] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 678.9 [606.4, 813.6] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 773.4 [694.3, 908.1] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 688.2 [614.9, 761.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 658.7 [589.9, 793.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 658.7 [589.9, 793.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 658.7 [589.9, 793.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 753.2 [677.6, 887.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 59.27M | 982.7 [858.1, 1232.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 59.27M | 982.7 [858.1, 1232.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 59.27M | 982.7 [858.1, 1232.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 508.7 [464.9, 585.8] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 523.9 [478.0, 569.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 509.1 [465.3, 586.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 508.7 [464.9, 585.8] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 509.1 [465.3, 586.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 508.7 [464.9, 585.8] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 509.1 [465.3, 586.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 556.4 [509.2, 633.5] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 699.8 [630.2, 776.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 710.7 [633.7, 787.6] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 681.2 [608.6, 815.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 681.2 [608.6, 815.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 681.2 [608.6, 815.9] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 775.7 [696.4, 910.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 661.0 [592.1, 795.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 661.0 [592.1, 795.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 661.0 [592.1, 795.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 755.5 [679.8, 890.2] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 59.29M | 984.9 [860.3, 1234.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 59.29M | 984.9 [860.3, 1234.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 59.29M | 984.9 [860.3, 1234.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 513.2 [469.1, 590.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 513.6 [469.5, 590.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 513.2 [469.1, 590.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 513.6 [469.5, 590.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 513.2 [469.1, 590.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 513.6 [469.5, 590.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 560.8 [513.5, 638.0] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 704.2 [634.5, 781.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 685.7 [612.9, 820.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 685.7 [612.9, 820.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 685.7 [612.9, 820.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 780.2 [700.7, 914.8] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| R0_cpu_rsp_1_16 | INT4; ANALYTIC-FROZEN-PREDICTION 1/16 CPU + RSP split | 10.89M | 30.93M | 431.0 [398.2, 490.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |

## Named anchors and family winners

Family winners maximize unique parameters subject to both memory limits and the token-time ceiling; ties go to lower median latency. `PI B/token` counts SDRAM-to-RDRAM DMA bytes; the SD read's measured bus occupancy is listed separately in the result JSON.

| Candidate | ms/token [80%] | RDRAM B | SC64 payload B | SD B | PI B/token | Binding resource | Unique params | Active params/token | Trainer-ready | Evidence labels / source |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| R0 | 439.5 [411.4, 468.4] | 6,498,368 | 5,784,352 | 0 | 0 | RSP GEMV+head | 10.89M | 30.93M | yes | SIM; calibration.json; stage sources in predictions.json |
| R0_engram_1p5x (L255 recipe) | 447.5 [419.1, 476.5] | 6,779,776 | 59,540,800 | 0 | 528 | SC64 SDRAM infeasible | 112.08M | 31.46M | yes | SIM; calibration.json; stage sources in predictions.json |
| L257 as trained (R1_ffn2048) | 661.3 [610.9, 711.8] | 9,323,392 | 62,047,552 | 0 | 528 | RDRAM infeasible | 116.80M | 50.33M | yes | SIM; calibration.json; stage sources in predictions.json |
| R2_loops6 (L258) | 644.7 [598.1, 691.2] | 6,781,408 | 59,542,432 | 0 | 528 | SC64 SDRAM infeasible | 112.08M | 44.83M | yes | SIM; calibration.json; stage sources in predictions.json |

### Best feasible INT4 row by family and budget

| Budget | Family winner | ms/token [80%] | RDRAM B | SC64 payload B | SD B | PI B/token | Binding resource | Unique params | Active params/token | Trainer-ready | Evidence labels / source |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| ≤667 A — Engram on SD | A_engram_sd_14x_clustered | 448.5 [416.6, 480.5] | 6,498,368 | 6,063,424 | 499,122,176 | 0 | RSP GEMV+head | 950.94M | 31.46M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |
| ≤1000 A — Engram on SD | A_engram_sd_14x_clustered | 448.5 [416.6, 480.5] | 6,498,368 | 6,063,424 | 499,122,176 | 0 | RSP GEMV+head | 950.94M | 31.46M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |
| ≤667 B — resident width | B_resident_f1408_engram_6x_sd | 535.3 [496.2, 574.4] | 7,452,224 | 7,003,456 | 213,909,504 | 0 | RSP GEMV+head | 415.84M | 38.54M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |
| ≤1000 B — resident width | B_resident_f1408_engram_6x_sd | 535.3 [496.2, 574.4] | 7,452,224 | 7,003,456 | 213,909,504 | 0 | RSP GEMV+head | 415.84M | 38.54M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |
| ≤667 C — MoE + Engram | C_moe_e32_f512_s512_at_layer_engram_6x_sd | 635.7 [580.1, 691.4] | 6,524,480 | 44,944,192 | 213,909,504 | 1,253,376 | CPU stages | 487.25M | 31.51M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; stream-fit.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |
| ≤1000 C — MoE + Engram | C_moe_e32_f512_s512_at_layer_engram_6x_sd | 635.7 [580.1, 691.4] | 6,524,480 | 44,944,192 | 213,909,504 | 1,253,376 | CPU stages | 487.25M | 31.51M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; stream-fit.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |
| ≤667 D — ping-pong / streamed core | D_pingpong_g2_2_f1024_engram_6x_sd_stream_per_pass_f512 | 647.7 [585.7, 709.6] | 7,242,496 | 14,629,792 | 213,909,504 | 12,122,496 | RSP GEMV+head | 430.19M | 40.90M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |
| ≤1000 D — ping-pong / streamed core | D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | 938.2 [846.6, 1029.8] | 7,243,312 | 17,138,176 | 213,909,504 | 14,630,880 | RSP GEMV+head | 434.91M | 58.98M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; no held-out end-to-end candidate result |

### Largest RDRAM-feasible resident width

This width-only table applies the tied 8192×512 head. It reports the largest width passing RDRAM even if the combined SDRAM payload rule fails; the family-winner table above requires both limits.

| Engram placement | Engram rows | Largest RDRAM-feasible shared FFN | RDRAM B | SC64 payload B | SD B | Full candidate feasible |
|---|---:|---:|---:|---:|---:|---|
| sdram 1.5x | 53,477,376 B | 1344 | 7,574,656 | 60,324,160 | 0 | no |
| sd 6x | 213,909,504 B | 1408 | 7,452,224 | 7,003,456 | 213,909,504 | yes |

## Placement for the best A+C and A+D rows

RDRAM component totals are an analytic allocation around the measured SOL5 high-water. SC64 values are INT4 packed-code budgeting (0.53125 B/parameter); SD contains the Engram table. The per-pass D extension has no trainer implementation.

| Combined family row | Tier | Contents | Bytes | Evidence |
|---|---|---|---:|---|
| A+C C_moe_e32_f512_s512_at_layer_engram_6x_sd | RDRAM | system_and_unattributed_base | 943,680 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C C_moe_e32_f512_s512_at_layer_engram_6x_sd | RDRAM | resident_weight_image_or_head_and_core_banks | 4,327,424 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C C_moe_e32_f512_s512_at_layer_engram_6x_sd | RDRAM | expert_route_banks | 1,253,376 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C C_moe_e32_f512_s512_at_layer_engram_6x_sd | SC64 SDRAM | resident_weights | 4,557,088 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C C_moe_e32_f512_s512_at_layer_engram_6x_sd | SC64 SDRAM | expert_pool | 40,108,032 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C C_moe_e32_f512_s512_at_layer_engram_6x_sd | SC64 SDRAM | engram_projections | 279,072 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C C_moe_e32_f512_s512_at_layer_engram_6x_sd | SD | Engram table | 213,909,504 | ANALYTIC INT4 table size; MEASURED-PHYS read path; docs/research_notes/2026-10-17_sd_measured_v1.md |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | RDRAM | system_and_unattributed_base | 943,680 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | RDRAM | resident_weight_image_or_head_and_core_banks | 5,783,536 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | RDRAM | kv_delta | 98,304 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | RDRAM | streamed_ffn_buffer | 417,792 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | SC64 SDRAM | resident_weights | 9,338,848 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | SC64 SDRAM | streamed_ffn_banks | 7,520,256 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | SC64 SDRAM | engram_projections | 279,072 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D D_pingpong_g3_3_f1024_engram_6x_sd_stream_per_pass_f512 | SD | Engram table | 213,909,504 | ANALYTIC INT4 table size; MEASURED-PHYS read path; docs/research_notes/2026-10-17_sd_measured_v1.md |

## Trainer expressibility checks

Tiny CPU forward passes, no training, instantiate `T64CSConfig` and `T64CSHybrid` with an `engram_v2` table for each family. Family C uses `use_moe=True` and `prev_token`; family D uses `core_resident=False`, two groups, and `[2,2]` loops. The optional per-pass FFN-bank extension is not a config field and is separately marked unsupported.

| Family | Result | Detail | Source |
|---|---|---|---|
| A | PASS | [1, 3, 32] | experiments/t64_quality/t64cs_hybrid.py:T64CSConfig/T64CSHybrid |
| B | PASS | [1, 3, 32] | experiments/t64_quality/t64cs_hybrid.py:T64CSConfig/T64CSHybrid |
| C | PASS | [1, 3, 32] | experiments/t64_quality/t64cs_hybrid.py:T64CSConfig/T64CSHybrid |
| D | PASS | [1, 3, 32] | experiments/t64_quality/t64cs_hybrid.py:T64CSConfig/T64CSHybrid |
| D_streamed_per_pass_ffn_extension | FAIL/unsupported | per-pass streamed FFN banks are candidate extensions, not T64CSConfig fields | codesign/tools/capacity_candidates_v1.py:extensions.streamed_ffn |

## Provenance and limitations

Resident calibration: `MEASURED-PHYS` SOL5 strict capture; source SHA-256 `b54957660fe7708136fbd642565e332a545f52767c8dc18328f3a34bf83aa429`; in-sample reproduction 439.479 ms vs 439.815 ms (-0.076%). Stream fit source SHA-256 `cc46f335706018193a6c8667a4deee0c9f1cdcfa996c16ec254b9ebe6d6aa524`; three-size same-capture leave-one-out results are not independent held-out validation. No candidate row has held-out physical end-to-end validation.
The existing v1 results and calibration files are preserved byte-for-byte. `predictions.json` includes the recalculated calibration/stream-fit snapshots and input hashes for this code revision. SC64 payload uses the task's packed INT4 storage convention; the trainer exporter still requires byte-contract binding before ROM builds. SD table capacity and SD read placement are analytic architecture assumptions, with measured read latency and PI serialization inputs. SD Engram runtime and clustered hash training remain open implementation work.
LoRA and per-layer embedding projection timings are `LOWER BOUND (pure MAC)`; router/top-k CPU costs are `ANALYTIC-SCENARIO`; other uncalibrated shapes are `SIM-EXTRAP`. See each stage's `evidence_label` and `source` in `codesign/results/capacity-candidates-v2/predictions.json`.
