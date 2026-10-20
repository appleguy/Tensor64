# Capacity candidates Pareto v3 (W1 capacity screen v3 on SIM v2.3)

t64-codesign, 2026-10-20 00:3x PDT. Preface (picks, held-out evidence, stretch tier) by me; everything from "Generated report"
on is the verbatim output of `python3 codesign/tools/capacity_candidates_v1.py --out-dir codesign/results/capacity-candidates-v3
--report <this>` at the commit that adds this file (787 candidates; `predictions.json` sha256 recorded in the ledger entry).
Labels: MEASURED-PHYS = physical N64 + SC64 capture; SIM = SIM v2.3 (`494c7c1`); ANALYTIC = arithmetic; IN-SAMPLE = a correction
fitted on the same held-out captures it would be scored on. Every ms/token below is SIM unless labelled otherwise.

## Held-out evidence behind SIM v2.3 (MEASURED-PHYS, new geometries, residual = (measured - SIM) / measured)

| Family | Console plan (prediction commit -> scored commit) | Case | SIM | Measured | Residual | W2 rule <= 10% |
|---|---|---|---:|---:|---:|---|
| B resident width | ROM A (b7a7b53 -> 166f4ec) | ctrl f1024 | 439.48 | 430.32 | -2.13% | PASS |
| B resident width | ROM A | X6 f1344 | 506.29 | 495.44 | -2.19% | PASS |
| A Engram on SD | ROM A | engram_sd (H=8 reads) | 446.59 | 440.05 | -1.49% | PASS |
| D ping-pong | X5 v3 (494c7c1 -> 94f6507 -> 8f2b14a) | x5g3 depth-1 + hit-ops | 884.9 | 869.7 | -1.7% | PASS |
| D ping-pong | X5 v3 | x5g3_cr (cpu_read_ranges) | 806.4 | 797.3 | -1.1% | PASS |
| D ping-pong | X5 v3 | x5g3_ring_cr (3-slot ring) | 542.0 | 492.4 | -10.07% | FAIL by 0.07 pt, SIM pessimistic |
| C MoE (slot-resident) | MoE v3 (494c7c1 -> e7494b8 -> b2c3391) | t2 top-2 x f_e 256 | 499.1 | 534.8 | +6.7% | PASS |
| C MoE | MoE v3 | t2_cr | 494.8 | 523.5 | +5.5% | PASS |
| C MoE | MoE v3 | x3w top-1 x f_e 768 | 481.0 | 504.6 | +4.7% | PASS |

ROM A was scored against the SIM v2.1 freeze; SIM v2.3 changed only the streamed-core and MoE terms, so those rows predict the
same. Captures: Tensor64-Private/working/{heldout_rom_a_x6_sd_v1, heldout_x5_pingpong_v3, heldout_moe_v3}/captures. The one
failure is in the safe direction: SIM charges the ring 91.5 ms of exposed PI wait where the console showed 51.6 ms, so ring rows
below are upper bounds, not a contradiction of a pick. MoE is the opposite: SIM is 5-7% optimistic, so every MoE row also carries
an IN-SAMPLE x1.0715 column (worst case t2, 534.8/499.1).

## Picks for GPU proxy training (trainer-ready rows; SIM [80%], IN-SAMPLE in parentheses where it applies)

Reading guide: "unique params" is dominated by the Engram table on SD (~400-950M), so the INT4 frontier and the family-winner
tables (which maximise unique params) mostly rank table size. The compute-capacity axis is active params/token; the picks below
use both.

| Gate | Pick | Unique / active per token | ms/token | RDRAM high-water | Why |
|---|---|---|---:|---:|---|
| 667 (1.5 tok/s) | `A_engram_sd_14x` | 950.9M / 31.5M | 454.5 [426, 550] | 6,498,368 B | Largest stored model; the SD lookup path is held-out verified (-1.5%). |
| 667 | `C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr` | 487.3M / 31.5M | 482.7 [446, 591] (517.2) | 6,524,480 B | MoE on Engram with cheap cache maintenance; passes 667 even at the worst MoE residual. Quality condition: see W5 note below. |
| 667 | `B_resident_f1408_engram_6x_sd` | 415.8M / 38.5M | 534.7 [496, 641] | 7,452,224 B | Most active compute per token that fits strict RDRAM; X6 width path held-out verified (-2.2%). |
| 1000 (1.0 tok/s) | `D_pingpong_g3_3_3_f1024_engram_6x_sd_ring_cr` | 420.8M / 44.8M | 687.2 [638, 886] (676.6) | 6,825,520 B | New 3 groups x 2 layers ring (X5 v3 geometry): 18 layer passes/token, +42% active compute over the 667 picks, strict RDRAM. |
| 1000, stretch | `D_pingpong_g3_3_3_f1536_engram_6x_sd_ring_cr` | 425.5M / 59.0M | 870.0 [806, 1113] (850.5) | 8,091,184 B (+493,704 B, +6.5%) | Largest active compute under 1000 ms; needs the stretch tier (recover by FFN detune 1536->1408/1280, placement, or 9th bit). |

Also at 667: `D_pingpong_g2_2_2_f1024_engram_6x_sd_ring_cr` (420.8M / 31.5M, 568.2 (523.5), 6,824,704 B) fits now that the ring
needs 3 slots instead of 4; it adds no capacity over R0-class rows at 667, its value is as the 1000 ms path above.

Conditions on the picks:
- **W5 MoE quality is suspect.** The T64 Lead's W5 rescore (2026-10-20 00:1x) has X3/X4 MoE far behind the dense control with
  near-uniform routing, unlike L120/L130 at 1B tokens (MoE > dense). Diagnosis task e6d549d (zd 20261020-003254-a274). Until it
  lands, the MoE pick rests only on L120/L130.
- The A clustered-hash row (`A_engram_sd_14x_clustered`, 448.5) is ANALYTIC-SCENARIO and not trainer-ready; the pick is the
  unclustered H=8 row.
- Ring and depth-1 D rows need the cross-group ring runtime (X5 v3 ROM) and cpu_read_ranges cache maintenance in the production
  runtime; both are MEASURED-PHYS on the probe ROM, not yet in the e2e runtime.
- GPU proxy additions this implies for W5: the [3,3,3] 3x2 ping-pong (D 1000 pick) and an X3 re-run after the MoE fix.

## Memory-stretch tier (owner 2026-10-19 23:5x)

Rows up to +10% over a limit are now kept on their own frontier with overshoot bytes and recovery levers (generated section
"Memory-stretch tier"). Family rows that only the stretch tier admits: B `f1536` (+172,696 B RDRAM, +2.3%; 561.4 ms), C `s1024`
(+180,376 B, +2.4%; 589.6 ms, 631.8 IN-SAMPLE), D 2x3 ring `f1024` (+412,056 B, +5.4%; superseded by the 3x2 ring, which fits
strictly at the same speed), D 3x3x3 ring `f1536` (+493,704 B, +6.5%; the 1000 ms stretch pick). The recovery levers are
ANALYTIC: the FFN detune is the width cut that frees the overshoot at the row's RDRAM copy count; code/data placement savings
(ab789dd) and the 9th bit (research 8d42086, running) are not measured yet.

---

# Generated report

**Scope and evidence.** This is a SOL5-calibrated simulator screen. It is not a physical end-to-end result for any candidate architecture. Physical inputs are labeled `MEASURED-PHYS`; model-derived costs are `SIM` or `SIM-EXTRAP`; deliberately simplified scenarios are `ANALYTIC`. Raw input locators and digests are in the `predictions.json` calibration and stream-fit snapshots.

## Change log v2.1 -> v3

The simulator is SIM v2.3 (`494c7c1`) instead of v2.1. Streamed-core rows use the discrete-event core schedule (one DMA in flight, per-slot hazards, `group_depth1` or `ring` policy) plus the cache-maintenance terms (`hitops_x5path` or `cpu_read_ranges`, MEASURED-PHYS X5 v3: depth-1 + hit-ops 869.7 ms, depth-1 + `cpu_read_ranges` 797.3 ms, ring with 1 spare + `cpu_read_ranges` 492.3 ms) and the streamed-stage slowdown. MoE rows use slot-resident expert counts (SOL5 count model, no stream-fit CPU term) and the v2.3 fence event model; `prev_token` held experts refill the same per-layer slot, so only one live expert bank is counted.

New variants, emitted next to (never replacing) the originals: every family D row also exists as `<id>_ring_cr` (`core_stream_policy=ring`, `core_spare_slots=1`, `cache_maintenance=cpu_read_ranges`, `cpu_read_range_bytes=8192`); every family C `prev_token` row also exists as `<id>_cr` (`cache_maintenance=cpu_read_ranges`, `cpu_read_range_bytes=0` because the CPU never reads expert slots). The `_cr` MoE path is still being validated on the console, so those rows are SIM-EXTRAP until the report that admits them.

Family D geometry added: `[2,2,2]` and `[3,3,3]` loops over 3 groups x 2 layers/group (`n_physical_layers=2`), the MEASURED-PHYS X5 v3 layout. Same 6 physical layers as the 2 x 3 rows, but a ring needs only 3 layer slots (2 + 1 spare) instead of 4, so the ring fits the strict RDRAM limit.

Memory-stretch tier (owner 2026-10-19 23:5x): rows record `rdram_overshoot_bytes`, `sc64_overshoot_bytes` and `stretch_feasible` (+10% over each limit); a separate stretch frontier and stretch family winners list overshoot and recovery levers. In-sample held-out corrections (MoE x1.0715, ring exposed wait x0.564) are reported beside SIM v2.3, never in place of it.

Ring RDRAM accounting: a `ring` streamed core allocates `layers_per_group + core_spare_slots` per-layer slots (`layer_bytes = core_bank_bytes / layers_per_group`) plus the head, instead of one or two whole groups. `stream_buffer_bank_count` is then a slot count (`stream_buffer_unit=layer_slot`) and `stream_double_buffer_fits` means at least one spare slot. `group_depth1` and legacy rows are unchanged.

## Per-family latency delta v2.1 -> v3

Shared candidate ids only (the new `_ring_cr` / `_cr` variants have no v2.1 counterpart). v2.1 source: `codesign/results/capacity-candidates-v2/predictions.json`.

| Family | Shared ids | v2.1 median ms | v3 median ms | Delta min ms | Delta median ms | Delta max ms |
|---|---:|---:|---:|---:|---:|---:|
| anchor | 13 | 636.6 | 636.6 | +0.0 | +0.0 | +0.0 |
| family_A_engram_sd | 7 | 455.1 | 454.5 | -0.6 | -0.6 | +0.0 |
| family_B_resident_width | 12 | 511.5 | 511.1 | -0.7 | -0.3 | +0.0 |
| family_C_moe_engram | 80 | 716.6 | 649.1 | -121.5 | -67.3 | -44.1 |
| family_D_streamed_core | 18 | 1080.2 | 1492.2 | +312.8 | +448.0 | +598.8 |
| lookup | 12 | 511.3 | 511.3 | +0.0 | +0.0 | +0.0 |
| per_loop_lora | 3 | 442.1 | 442.1 | +0.0 | +0.0 | +0.0 |
| resident_dense | 216 | 519.6 | 519.6 | +0.0 | +0.0 | +0.0 |
| sd_staged_bank | 1 | 644.2 | 616.7 | -27.5 | -27.5 | -27.5 |
| streamed_ffn | 24 | 827.5 | 959.4 | +0.0 | +80.4 | +211.4 |
| streamed_moe | 320 | 703.1 | 604.1 | -245.7 | -107.1 | -27.5 |


## INT4-only Pareto

The primary front uses unique stored parameters versus median ms/token after RDRAM/SC64 feasibility filtering. It excludes INT2, INT8, INT4_ROW_SCALE, and any row with an `ANALYTIC-FROZEN-PREDICTION` kernel. INT4 Engram layout scenarios remain included with their scenario labels.

### ≤667 ms/token

| Candidate | Unique params | Active params/token | ms/token [80%] | Binding resource | Evidence / source |
|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int4 | 10.88M | 10.88M | 143.8 [134.1, 221.4] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x2_int4 | 10.89M | 17.56M | 242.4 [225.5, 326.2] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x3_int4 | 10.89M | 24.25M | 340.9 [316.7, 432.1] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| stream_f512_per_pass_int4_resident | 15.61M | 24.25M | 431.6 [387.8, 542.3] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d256 | 17.57M | 31.33M | 442.7 [414.5, 538.7] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d512 | 24.26M | 31.72M | 446.0 [417.6, 542.0] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| R0_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 543.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| lookup_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 543.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| A_engram_sd_14x_clustered | 950.94M | 31.46M | 448.5 [416.6, 547.5] | RSP GEMV+head | ANALYTIC-SCENARIO: locality-preserving Engram hashing; predictions.json stage provenance |

### ≤1,000 ms/token

| Candidate | Unique params | Active params/token | ms/token [80%] | Binding resource | Evidence / source |
|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int4 | 10.88M | 10.88M | 143.8 [134.1, 221.4] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x2_int4 | 10.89M | 17.56M | 242.4 [225.5, 326.2] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| dense_d512_l3_f1024_x3_int4 | 10.89M | 24.25M | 340.9 [316.7, 432.1] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| stream_f512_per_pass_int4_resident | 15.61M | 24.25M | 431.6 [387.8, 542.3] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d256 | 17.57M | 31.33M | 442.7 [414.5, 538.7] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| per_layer_embedding_l3_d512 | 24.26M | 31.72M | 446.0 [417.6, 542.0] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| R0_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 543.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| lookup_engram_1x | 78.52M | 31.46M | 447.5 [419.1, 543.5] | RSP GEMV+head | SIM, SOL5-calibrated, no held-out yet; predictions.json stage provenance |
| A_engram_sd_14x_clustered | 950.94M | 31.46M | 448.5 [416.6, 547.5] | RSP GEMV+head | ANALYTIC-SCENARIO: locality-preserving Engram hashing; predictions.json stage provenance |

### Pending ROM 1a kernel/scenario rows

Rows below are feasible and below 1,000 ms/token but are not admitted to the INT4-only frontier because their kernel rates or execution terms remain frozen analytical predictions.

| Candidate | Format / scenario | Unique params | Active params | ms/token [80%] | Binding resource | Evidence source |
|---|---|---:|---:|---:|---|---|
| dense_d512_l3_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.88M | 10.88M | 128.7 [101.1, 256.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.89M | 17.56M | 218.6 [174.9, 381.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.89M | 24.25M | 308.4 [248.7, 506.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 10.89M | 30.93M | 398.2 [322.5, 631.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.24M | 13.24M | 152.1 [118.4, 293.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.24M | 22.28M | 265.4 [209.5, 455.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.25M | 31.33M | 378.6 [300.5, 617.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.25M | 40.37M | 491.8 [391.6, 779.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.60M | 15.60M | 175.5 [135.7, 330.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.60M | 27.00M | 312.1 [244.0, 528.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.61M | 38.40M | 448.7 [352.3, 727.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l3_f2048_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 15.61M | 49.81M | 585.3 [460.7, 926.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.11M | 13.11M | 160.4 [127.1, 300.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.12M | 22.02M | 280.2 [225.5, 467.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.12M | 30.93M | 399.9 [323.9, 634.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 13.12M | 39.85M | 519.7 [422.2, 801.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.26M | 16.25M | 191.6 [150.2, 349.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.26M | 28.31M | 342.6 [271.6, 565.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.26M | 40.37M | 493.5 [393.0, 781.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 16.27M | 52.43M | 644.5 [514.4, 997.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.40M | 19.40M | 222.8 [173.2, 398.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.41M | 34.60M | 404.9 [317.6, 663.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.41M | 49.81M | 587.1 [462.1, 928.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l4_f2048_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.41M | 65.01M | 769.2 [606.5, 1194.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.57M | 17.56M | 223.8 [179.1, 389.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.58M | 30.93M | 403.4 [326.7, 639.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.58M | 44.30M | 583.1 [474.2, 889.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.58M | 57.67M | 762.7 [621.8, 1139.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.29M | 22.28M | 270.6 [213.7, 462.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.29M | 40.37M | 497.0 [395.8, 786.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.30M | 58.46M | 723.4 [577.9, 1110.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d512_l6_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.30M | 76.55M | 949.8 [760.0, 1434.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 14.09M | 159.7 [123.4, 306.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 22.94M | 271.3 [213.4, 465.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 31.78M | 382.9 [303.5, 624.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 14.10M | 40.63M | 494.5 [393.6, 783.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 17.04M | 187.4 [143.4, 351.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 28.84M | 326.8 [253.5, 554.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 40.63M | 466.1 [363.6, 758.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 52.43M | 605.5 [473.6, 962.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 19.99M | 19.99M | 215.1 [163.4, 395.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.00M | 34.73M | 382.3 [293.5, 644.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.00M | 49.48M | 549.4 [423.6, 892.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l3_f2048_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.00M | 64.23M | 716.5 [553.7, 1141.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 17.04M | 199.0 [155.1, 362.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 28.84M | 347.8 [275.2, 574.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 40.63M | 496.6 [395.2, 786.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.05M | 52.43M | 645.4 [515.3, 998.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.98M | 20.97M | 235.9 [181.8, 422.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.98M | 36.70M | 421.8 [328.6, 693.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.98M | 52.43M | 607.6 [475.3, 965.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l4_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 20.99M | 68.16M | 793.4 [622.1, 1237.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.95M | 22.94M | 277.6 [218.5, 474.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.95M | 40.63M | 500.8 [398.6, 792.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.96M | 58.33M | 724.0 [578.7, 1110.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d640_l6_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 22.96M | 76.02M | 947.2 [758.8, 1428.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.80M | 17.79M | 194.6 [148.4, 363.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.80M | 29.29M | 329.5 [255.6, 558.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.80M | 40.80M | 464.3 [362.9, 754.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 17.81M | 52.30M | 599.2 [470.2, 949.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.34M | 21.33M | 226.7 [171.2, 415.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.34M | 36.37M | 393.7 [301.2, 664.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.34M | 51.41M | 560.6 [431.2, 912.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l3_f1536_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.35M | 66.45M | 727.6 [561.2, 1160.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x1_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.64M | 21.63M | 242.9 [186.7, 433.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x2_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.64M | 36.96M | 422.7 [329.7, 694.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x3_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.64M | 52.30M | 602.5 [472.7, 954.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| dense_d768_l4_f1024_x4_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 21.65M | 67.63M | 782.3 [615.7, 1215.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| R0_INT4_ROW_SCALE | INT4,INT4_ROW_SCALE; ANALYTIC-FROZEN-PREDICTION | 10.89M | 30.93M | 391.4 [353.9, 518.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_layer_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 10.89M | 24.25M | 389.5 [349.8, 515.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_layer_int2_pingpong | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 15.22M | 44.30M | 950.8 [856.6, 1131.7] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_pass_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 15.61M | 24.25M | 389.8 [350.0, 515.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f512_per_pass_int2_pingpong | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 27.02M | 44.30M | 951.4 [857.1, 1132.2] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f1024_per_layer_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 13.25M | 31.33M | 503.1 [437.7, 672.3] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f1024_per_pass_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 22.68M | 31.33M | 550.3 [482.4, 719.4] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| stream_f2048_per_layer_int2_resident | INT2,INT4; SIM, SOL5-calibrated, no held-out yet | 17.96M | 45.48M | 730.4 [612.1, 985.8] | CPU stages | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 439.0 [398.6, 578.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 466.9 [430.5, 570.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 445.8 [405.5, 584.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 444.0 [403.6, 583.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 445.8 [405.5, 584.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 439.0 [398.6, 578.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 445.8 [405.5, 584.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 486.6 [446.3, 625.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 30.95M | 636.5 [573.3, 775.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 598.4 [542.1, 721.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 556.2 [492.0, 747.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 577.5 [513.3, 768.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 556.2 [492.0, 747.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 556.2 [492.0, 747.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 637.8 [573.7, 829.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f512_k2_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 27.42M | 40.38M | 937.5 [824.4, 1128.9] | PI wait | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 591.0 [535.3, 713.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 548.5 [483.7, 741.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 544.8 [480.0, 737.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 548.5 [483.7, 741.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 548.5 [483.7, 741.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 630.2 [565.3, 822.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 40.38M | 929.8 [817.2, 1122.6] | PI wait | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 59.26M | 761.6 [648.5, 1060.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 59.26M | 761.6 [648.5, 1060.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e8_f1024_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.29M | 59.26M | 761.6 [648.5, 1060.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 441.8 [401.5, 580.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 469.8 [433.2, 573.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 448.7 [408.3, 587.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 446.8 [406.5, 585.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 448.7 [408.3, 587.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 441.8 [401.5, 580.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 448.7 [408.3, 587.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 489.5 [449.1, 628.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 30.96M | 639.3 [576.0, 778.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 601.2 [544.8, 724.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 559.1 [494.9, 750.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 580.3 [516.1, 771.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 559.1 [494.9, 750.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 559.1 [494.9, 750.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 640.7 [576.5, 832.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f512_k2_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 46.30M | 40.39M | 940.4 [827.2, 1131.7] | PI wait | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 593.9 [538.1, 716.7] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 551.4 [486.5, 744.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 547.7 [482.8, 740.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 551.4 [486.5, 744.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 551.4 [486.5, 744.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 633.0 [568.2, 825.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 40.39M | 932.7 [819.9, 1125.4] | PI wait | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 59.27M | 764.4 [651.3, 1063.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 59.27M | 764.4 [651.3, 1063.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e16_f1024_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.05M | 59.27M | 764.4 [651.3, 1063.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 447.6 [407.2, 586.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 475.5 [438.6, 579.3] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 454.4 [414.0, 593.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 452.6 [412.2, 591.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 454.4 [414.0, 593.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 447.6 [407.2, 586.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 454.4 [414.0, 593.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 495.2 [454.9, 634.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 30.98M | 645.1 [581.5, 784.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_token_id_hash_refetch_int4 | INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 607.0 [550.3, 730.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 564.8 [500.6, 756.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 586.1 [521.9, 777.4] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 564.8 [500.6, 756.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 564.8 [500.6, 756.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 646.4 [582.2, 837.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f512_k2_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 84.08M | 40.42M | 946.1 [832.7, 1137.4] | PI wait | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 557.1 [492.3, 749.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 553.4 [488.6, 746.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 557.1 [492.3, 749.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 557.1 [492.3, 749.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 638.7 [573.9, 831.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 40.42M | 938.4 [825.4, 1131.2] | PI wait | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 59.29M | 770.2 [657.0, 1069.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 59.29M | 770.2 [657.0, 1069.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e32_f1024_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.57M | 59.29M | 770.2 [657.0, 1069.1] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_token_id_hash_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 459.0 [418.6, 598.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 465.8 [425.5, 604.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 464.0 [423.6, 603.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 465.8 [425.5, 604.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_early_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 459.0 [418.6, 598.0] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 465.8 [425.5, 604.8] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 506.7 [466.3, 645.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k1_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 31.03M | 656.5 [592.4, 795.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_token_id_hash_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 576.2 [512.0, 767.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_prev_token_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 597.5 [533.3, 788.9] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_prev_token_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 576.2 [512.0, 767.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_early_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 576.2 [512.0, 767.6] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_at_layer_held_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 657.9 [593.7, 849.2] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| moe_e64_f512_k2_at_layer_refetch_int2 | INT2,INT4; ANALYTIC-FROZEN-PREDICTION | 159.62M | 40.47M | 957.5 [843.7, 1148.9] | PI wait | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |
| R0_cpu_rsp_1_16 | INT4; ANALYTIC-FROZEN-PREDICTION 1/16 CPU + RSP split | 10.89M | 30.93M | 431.0 [398.2, 557.5] | RSP GEMV+head | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |

## Named anchors and family winners

Family winners maximize unique parameters subject to both memory limits and the token-time ceiling; ties go to lower median latency. `PI B/token` counts SDRAM-to-RDRAM DMA bytes; the SD read's measured bus occupancy is listed separately in the result JSON.

| Candidate | ms/token [80%] | RDRAM B | SC64 payload B | SD B | PI B/token | Binding resource | Unique params | Active params/token | Trainer-ready | Evidence labels / source |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| R0 | 439.5 [411.4, 535.4] | 6,498,368 | 5,784,352 | 0 | 0 | RSP GEMV+head | 10.89M | 30.93M | yes | SIM; calibration.json; stage sources in predictions.json |
| R0_engram_1p5x (L255 recipe) | 447.5 [419.1, 543.5] | 6,779,776 | 59,540,800 | 0 | 528 | SC64 SDRAM infeasible | 112.08M | 31.46M | yes | SIM; calibration.json; stage sources in predictions.json |
| L257 as trained (R1_ffn2048) | 661.3 [610.9, 778.8] | 9,323,392 | 62,047,552 | 0 | 528 | RDRAM infeasible | 116.80M | 50.33M | yes | SIM; calibration.json; stage sources in predictions.json |
| R2_loops6 (L258) | 644.7 [598.1, 758.2] | 6,781,408 | 59,542,432 | 0 | 528 | SC64 SDRAM infeasible | 112.08M | 44.83M | yes | SIM; calibration.json; stage sources in predictions.json |

### Best feasible INT4 row by family and budget

| Budget | Family winner | ms/token [80%] | RDRAM B | SC64 payload B | SD B | PI B/token | Binding resource | Unique params | Active params/token | Trainer-ready | Evidence labels / source |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| ≤667 A — Engram on SD | A_engram_sd_14x_clustered | 448.5 [416.6, 547.5] | 6,498,368 | 6,063,424 | 499,122,176 | 0 | RSP GEMV+head | 950.94M | 31.46M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤1000 A — Engram on SD | A_engram_sd_14x_clustered | 448.5 [416.6, 547.5] | 6,498,368 | 6,063,424 | 499,122,176 | 0 | RSP GEMV+head | 950.94M | 31.46M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤667 B — resident width | B_resident_f1408_engram_6x_sd | 534.7 [495.5, 640.8] | 7,452,224 | 7,003,456 | 213,909,504 | 0 | RSP GEMV+head | 415.84M | 38.54M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤1000 B — resident width | B_resident_f1408_engram_6x_sd | 534.7 [495.5, 640.8] | 7,452,224 | 7,003,456 | 213,909,504 | 0 | RSP GEMV+head | 415.84M | 38.54M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤667 C — MoE + Engram | C_moe_e32_f512_s512_prev_token_engram_6x_sd | 487.0 [449.8, 591.2] | 6,524,480 | 44,944,192 | 213,909,504 | 1,253,376 | RSP GEMV+head | 487.25M | 31.51M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; stream-fit.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤1000 C — MoE + Engram | C_moe_e32_f512_s512_prev_token_engram_6x_sd | 487.0 [449.8, 591.2] | 6,524,480 | 44,944,192 | 213,909,504 | 1,253,376 | RSP GEMV+head | 487.25M | 31.51M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; stream-fit.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤667 D — ping-pong / streamed core | — | no feasible INT4 row | — | — | — | — | — | — | — | — | — |
| ≤1000 D — ping-pong / streamed core | D_pingpong_g2_2_f1024_engram_6x_sd | 891.1 [789.6, 1059.5] | 6,824,704 | 9,616,288 | 213,909,504 | 7,108,992 | PI wait | 420.75M | 31.46M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤667 C — MoE + Engram cr | C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | 482.7 [445.7, 591.0] | 6,524,480 | 44,944,192 | 213,909,504 | 1,253,376 | RSP GEMV+head | 487.25M | 31.51M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; stream-fit.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤1000 C — MoE + Engram cr | C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | 482.7 [445.7, 591.0] | 6,524,480 | 44,944,192 | 213,909,504 | 1,253,376 | RSP GEMV+head | 487.25M | 31.51M | yes | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; stream-fit.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤667 D — ping-pong / streamed core ring_cr | D_pingpong_g2_2_2_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | 652.6 [590.4, 864.1] | 7,242,496 | 14,629,792 | 213,909,504 | 12,122,496 | RSP GEMV+head | 430.19M | 40.90M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |
| ≤1000 D — ping-pong / streamed core ring_cr | D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | 943.1 [851.3, 1184.3] | 7,243,312 | 17,138,176 | 213,909,504 | 14,630,880 | RSP GEMV+head | 434.91M | 58.98M | no | SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), not on this exact row |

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
| A+C C_moe_e32_f512_s512_prev_token_engram_6x_sd | RDRAM | system_and_unattributed_base | 943,680 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C C_moe_e32_f512_s512_prev_token_engram_6x_sd | RDRAM | resident_weight_image_or_head_and_core_banks | 4,327,424 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C C_moe_e32_f512_s512_prev_token_engram_6x_sd | RDRAM | expert_route_banks | 1,253,376 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C C_moe_e32_f512_s512_prev_token_engram_6x_sd | SC64 SDRAM | resident_weights | 4,557,088 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C C_moe_e32_f512_s512_prev_token_engram_6x_sd | SC64 SDRAM | expert_pool | 40,108,032 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C C_moe_e32_f512_s512_prev_token_engram_6x_sd | SC64 SDRAM | engram_projections | 279,072 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C C_moe_e32_f512_s512_prev_token_engram_6x_sd | SD | Engram table | 213,909,504 | ANALYTIC INT4 table size; MEASURED-PHYS read path; docs/research_notes/2026-10-17_sd_measured_v1.md |
| A+D D_pingpong_g2_2_f1024_engram_6x_sd | RDRAM | system_and_unattributed_base | 943,680 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D D_pingpong_g2_2_f1024_engram_6x_sd | RDRAM | resident_weight_image_or_head_and_core_banks | 5,782,720 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D D_pingpong_g2_2_f1024_engram_6x_sd | RDRAM | kv_delta | 98,304 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D D_pingpong_g2_2_f1024_engram_6x_sd | SC64 SDRAM | resident_weights | 9,337,216 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D D_pingpong_g2_2_f1024_engram_6x_sd | SC64 SDRAM | engram_projections | 279,072 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D D_pingpong_g2_2_f1024_engram_6x_sd | SD | Engram table | 213,909,504 | ANALYTIC INT4 table size; MEASURED-PHYS read path; docs/research_notes/2026-10-17_sd_measured_v1.md |
| A+C cr C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | RDRAM | system_and_unattributed_base | 943,680 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C cr C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | RDRAM | resident_weight_image_or_head_and_core_banks | 4,327,424 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C cr C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | RDRAM | expert_route_banks | 1,253,376 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+C cr C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | SC64 SDRAM | resident_weights | 4,557,088 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C cr C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | SC64 SDRAM | expert_pool | 40,108,032 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C cr C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | SC64 SDRAM | engram_projections | 279,072 | ANALYTIC INT4 packed bytes; predictions.json |
| A+C cr C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | SD | Engram table | 213,909,504 | ANALYTIC INT4 table size; MEASURED-PHYS read path; docs/research_notes/2026-10-17_sd_measured_v1.md |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | RDRAM | system_and_unattributed_base | 943,680 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | RDRAM | resident_weight_image_or_head_and_core_banks | 5,783,536 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | RDRAM | kv_delta | 98,304 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | RDRAM | streamed_ffn_buffer | 417,792 | SIM-EXTRAP; capacity_candidates_v1.py |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | SC64 SDRAM | resident_weights | 9,338,848 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | SC64 SDRAM | streamed_ffn_banks | 7,520,256 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | SC64 SDRAM | engram_projections | 279,072 | ANALYTIC INT4 packed bytes; predictions.json |
| A+D ring_cr D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | SD | Engram table | 213,909,504 | ANALYTIC INT4 table size; MEASURED-PHYS read path; docs/research_notes/2026-10-17_sd_measured_v1.md |

## In-sample residual check of the strict frontier and family winners

Primary numbers are SIM v2.3 (`494c7c1`) without any held-out correction. The column below applies the measured held-out residual of the row's family: MoE x1.0715 (MoE v3 worst case t2, b2c3391) and ring exposed core PI wait x0.564 (X5 v3, 8f2b14a). Both are IN-SAMPLE correction (fitted on the held-out captures it would be scored on); they are a sensitivity check, not a new prediction. Families A, B and depth-1 D passed their held-out checks within 2.2% and are left unadjusted.

| Budget | Candidate | SIM v2.3 ms [80%] | In-sample corrected ms | Under budget after correction |
|---|---|---:|---|---|
| ≤667 | dense_d512_l3_f1024_x1_int4 | 143.8 [134.1, 221.4] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | dense_d512_l3_f1024_x2_int4 | 242.4 [225.5, 326.2] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | dense_d512_l3_f1024_x3_int4 | 340.9 [316.7, 432.1] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | stream_f512_per_pass_int4_resident | 431.6 [387.8, 542.3] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | per_layer_embedding_l3_d256 | 442.7 [414.5, 538.7] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | per_layer_embedding_l3_d512 | 446.0 [417.6, 542.0] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | R0_engram_1x | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | lookup_engram_1x | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | A_engram_sd_14x_clustered | 448.5 [416.6, 547.5] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | B_resident_f1408_engram_6x_sd | 534.7 [495.5, 640.8] | = SIM (family passed held-out unadjusted) | yes |
| ≤667 | C_moe_e32_f512_s512_prev_token_engram_6x_sd | 487.0 [449.8, 591.2] | 521.8 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | yes |
| ≤667 | C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | 482.7 [445.7, 591.0] | 517.2 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | yes |
| ≤667 | D_pingpong_g2_2_2_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | 652.6 [590.4, 864.1] | 652.6 (ring exposed core PI wait x0.564 (X5 v3 51.6/91.5 ms)) | yes |
| ≤1000 | dense_d512_l3_f1024_x1_int4 | 143.8 [134.1, 221.4] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | dense_d512_l3_f1024_x2_int4 | 242.4 [225.5, 326.2] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | dense_d512_l3_f1024_x3_int4 | 340.9 [316.7, 432.1] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | stream_f512_per_pass_int4_resident | 431.6 [387.8, 542.3] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | per_layer_embedding_l3_d256 | 442.7 [414.5, 538.7] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | per_layer_embedding_l3_d512 | 446.0 [417.6, 542.0] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | R0_engram_1x | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | lookup_engram_1x | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | A_engram_sd_14x_clustered | 448.5 [416.6, 547.5] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | B_resident_f1408_engram_6x_sd | 534.7 [495.5, 640.8] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | C_moe_e32_f512_s512_prev_token_engram_6x_sd | 487.0 [449.8, 591.2] | 521.8 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | yes |
| ≤1000 | C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr | 482.7 [445.7, 591.0] | 517.2 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | yes |
| ≤1000 | D_pingpong_g2_2_f1024_engram_6x_sd | 891.1 [789.6, 1059.5] | = SIM (family passed held-out unadjusted) | yes |
| ≤1000 | D_pingpong_g3_3_3_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr | 943.1 [851.3, 1184.3] | 943.1 (ring exposed core PI wait x0.564 (X5 v3 51.6/91.5 ms)) | yes |

## Memory-stretch tier (owner 2026-10-19 23:5x)

Owner: "Let's allow things that slightly violate memory - we may find other optimizations later or very slightly detune the model at the end. This is important." Stretch rows may exceed the strict limits by up to 10%: RDRAM high-water <= 8,357,228 B (strict 7,597,480 B; physical 8,388,608 B) and SC64 payload + 8 MiB reserve <= 73,819,750 B (strict 67,108,864 B; the stretch eats into the 8 MiB reserve, payload stays under the physical 64 MiB). The strict frontier above is unchanged; this frontier admits both tiers and marks each row. Recovery levers are ANALYTIC: the FFN detune is the width cut that frees the overshoot at the row's RDRAM copy count; placement savings and the 9th bit are not measured yet.

### Stretch INT4 frontier ≤667 ms/token

| Candidate | Tier | Unique params | Active params/token | ms/token [80%] | In-sample corrected ms | RDRAM B | Overshoot and recovery |
|---|---|---:|---:|---:|---|---:|---|
| dense_d512_l3_f1024_x1_int4 | strict | 10.88M | 10.88M | 143.8 [134.1, 221.4] | = SIM (family passed held-out unadjusted) | 6,495,920 | — |
| dense_d512_l3_f1536_x1_int4 | stretch | 13.24M | 13.24M | 170.5 [158.6, 250.4] | = SIM (family passed held-out unadjusted) | 7,767,728 | RDRAM +170,248 B (+2.2%) — detune shared FFN -128 (1536->1408); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| dense_d640_l3_f1024_x1_int4 | stretch | 14.10M | 14.09M | 179.4 [167.2, 260.3] | = SIM (family passed held-out unadjusted) | 8,212,756 | RDRAM +615,276 B (+8.1%) — detune shared FFN -256 (1024->768); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| dense_d640_l3_f1024_x2_int4 | stretch | 14.10M | 22.94M | 302.8 [281.4, 391.9] | = SIM (family passed held-out unadjusted) | 8,213,776 | RDRAM +616,296 B (+8.1%) — detune shared FFN -256 (1024->768); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| dense_d640_l3_f1024_x3_int4 | stretch | 14.10M | 31.78M | 426.1 [395.5, 523.8] | = SIM (family passed held-out unadjusted) | 8,214,796 | RDRAM +617,316 B (+8.1%) — detune shared FFN -256 (1024->768); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| stream_f512_per_pass_int4_resident | strict | 15.61M | 24.25M | 431.6 [387.8, 542.3] | = SIM (family passed held-out unadjusted) | 5,661,968 | — |
| per_layer_embedding_l3_d256 | strict | 17.57M | 31.33M | 442.7 [414.5, 538.7] | = SIM (family passed held-out unadjusted) | 6,498,368 | — |
| per_layer_embedding_l3_d512 | strict | 24.26M | 31.72M | 446.0 [417.6, 542.0] | = SIM (family passed held-out unadjusted) | 6,498,368 | — |
| R0_engram_1p5x | stretch | 112.08M | 31.46M | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | 6,779,776 | SC64 +820,544 B (+1.2%) — shrink the 8 MiB SC64 reserve or move tables to SD |
| lookup_engram_1p5x | stretch | 112.08M | 31.46M | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | 6,779,776 | SC64 +820,544 B (+1.2%) — shrink the 8 MiB SC64 reserve or move tables to SD |
| A_engram_sd_14x_clustered | strict | 950.94M | 31.46M | 448.5 [416.6, 547.5] | = SIM (family passed held-out unadjusted) | 6,498,368 | — |

### Stretch INT4 frontier ≤1000 ms/token

| Candidate | Tier | Unique params | Active params/token | ms/token [80%] | In-sample corrected ms | RDRAM B | Overshoot and recovery |
|---|---|---:|---:|---:|---|---:|---|
| dense_d512_l3_f1024_x1_int4 | strict | 10.88M | 10.88M | 143.8 [134.1, 221.4] | = SIM (family passed held-out unadjusted) | 6,495,920 | — |
| dense_d512_l3_f1536_x1_int4 | stretch | 13.24M | 13.24M | 170.5 [158.6, 250.4] | = SIM (family passed held-out unadjusted) | 7,767,728 | RDRAM +170,248 B (+2.2%) — detune shared FFN -128 (1536->1408); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| dense_d640_l3_f1024_x1_int4 | stretch | 14.10M | 14.09M | 179.4 [167.2, 260.3] | = SIM (family passed held-out unadjusted) | 8,212,756 | RDRAM +615,276 B (+8.1%) — detune shared FFN -256 (1024->768); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| dense_d640_l3_f1024_x2_int4 | stretch | 14.10M | 22.94M | 302.8 [281.4, 391.9] | = SIM (family passed held-out unadjusted) | 8,213,776 | RDRAM +616,296 B (+8.1%) — detune shared FFN -256 (1024->768); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| dense_d640_l3_f1024_x3_int4 | stretch | 14.10M | 31.78M | 426.1 [395.5, 523.8] | = SIM (family passed held-out unadjusted) | 8,214,796 | RDRAM +617,316 B (+8.1%) — detune shared FFN -256 (1024->768); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| stream_f512_per_pass_int4_resident | strict | 15.61M | 24.25M | 431.6 [387.8, 542.3] | = SIM (family passed held-out unadjusted) | 5,661,968 | — |
| per_layer_embedding_l3_d256 | strict | 17.57M | 31.33M | 442.7 [414.5, 538.7] | = SIM (family passed held-out unadjusted) | 6,498,368 | — |
| per_layer_embedding_l3_d512 | strict | 24.26M | 31.72M | 446.0 [417.6, 542.0] | = SIM (family passed held-out unadjusted) | 6,498,368 | — |
| R0_engram_1p5x | stretch | 112.08M | 31.46M | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | 6,779,776 | SC64 +820,544 B (+1.2%) — shrink the 8 MiB SC64 reserve or move tables to SD |
| lookup_engram_1p5x | stretch | 112.08M | 31.46M | 447.5 [419.1, 543.5] | = SIM (family passed held-out unadjusted) | 6,779,776 | SC64 +820,544 B (+1.2%) — shrink the 8 MiB SC64 reserve or move tables to SD |
| A_engram_sd_14x_clustered | strict | 950.94M | 31.46M | 448.5 [416.6, 547.5] | = SIM (family passed held-out unadjusted) | 6,498,368 | — |

### Stretch family winners (rows that only the stretch tier admits)

| Budget | Family | Stretch winner | ms/token [80%] | In-sample corrected ms | Unique params | Active params/token | Strict winner (unique params) | Overshoot and recovery |
|---|---|---|---:|---|---:|---:|---|---|
| ≤667 | B — resident width | B_resident_f1536_engram_6x_sd | 561.4 [520.0, 669.8] | = SIM (family passed held-out unadjusted) | 416.43M | 40.90M | B_resident_f1408_engram_6x_sd (415.84M) | RDRAM +172,696 B (+2.3%) — detune shared FFN -128 (1536->1408); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| ≤667 | C — MoE + Engram | C_moe_e32_f512_s1024_prev_token_engram_6x_sd | 593.9 [554.8, 700.0] | 636.4 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | 489.61M | 40.95M | C_moe_e32_f512_s512_prev_token_engram_6x_sd (487.25M) | RDRAM +180,376 B (+2.4%) — detune shared FFN -128 (1024->896); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| ≤667 | C — MoE + Engram (variant) | C_moe_e32_f512_s1024_prev_token_engram_6x_sd_cr | 589.6 [550.7, 699.8] | 631.8 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | 489.61M | 40.95M | C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr (487.25M) | RDRAM +180,376 B (+2.4%) — detune shared FFN -128 (1024->896); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| ≤1000 | B — resident width | B_resident_f1536_engram_6x_sd | 561.4 [520.0, 669.8] | = SIM (family passed held-out unadjusted) | 416.43M | 40.90M | B_resident_f1408_engram_6x_sd (415.84M) | RDRAM +172,696 B (+2.3%) — detune shared FFN -128 (1536->1408); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| ≤1000 | C — MoE + Engram | C_moe_e32_f512_s1024_prev_token_engram_6x_sd | 593.9 [554.8, 700.0] | 636.4 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | 489.61M | 40.95M | C_moe_e32_f512_s512_prev_token_engram_6x_sd (487.25M) | RDRAM +180,376 B (+2.4%) — detune shared FFN -128 (1024->896); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |
| ≤1000 | C — MoE + Engram (variant) | C_moe_e32_f512_s1024_prev_token_engram_6x_sd_cr | 589.6 [550.7, 699.8] | 631.8 (MoE x1.0715 (worst MoE v3 case t2, measured/SIM 534.8/499.1)) | 489.61M | 40.95M | C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr (487.25M) | RDRAM +180,376 B (+2.4%) — detune shared FFN -128 (1024->896); code/data placement + cache audit (workstream ab789dd, savings unmeasured); RDRAM 9th bit (research 8d42086, pending) |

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
LoRA and per-layer embedding projection timings are `LOWER BOUND (pure MAC)`; router/top-k CPU costs are `ANALYTIC-SCENARIO`; other uncalibrated shapes are `SIM-EXTRAP`. See each stage's `evidence_label` and `source` in `codesign/results/capacity-candidates-v3/predictions.json`.
