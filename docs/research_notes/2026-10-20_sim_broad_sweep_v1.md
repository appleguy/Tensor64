# Broad SIM v2.3 architecture sweep v1 (owner Q4)

t64-codesign worker (Sonnet 5.5, medium), 2026-10-20. Host CPU only: no console, cart, USB, SD, GPU, WRX80 or model loads.
Owner question (verbatim, 23:5x 10-19): "Are we running broad SIM sweeps and trying many architectures and parameters to come up with concepts and vet our understanding of the machine?" Owner memory rule (verbatim): "Let's allow things that slightly violate memory - we may find other optimizations later or very slightly detune the model at the end. This is important." (= the +10% stretch tier, used throughout.)

Labels: **SIM (v2.3)** = `capacity_candidates_v1.py` as of `464e075`, unchanged; **ANALYTIC** = arithmetic outside the generator (vocab scaling only); **in-sample** = the generator's MoE x1.0715 / ring-wait corrections, carried in the stored rows (`in_sample_ms`) but not used for any frontier below. Every ms is a SIM prediction for a candidate that has never run; no number here is a physical measurement and nothing here says anything about model quality (training owns quality).

Code: `codesign/tools/sim_broad_sweep_v1.py` (sampler + driver), `sim_broad_sweep_analyze_v1.py` (frontiers, sensitivity, vetting), `test_sim_broad_sweep_v1.py`. Tables and rows: `codesign/results/sim-broad-sweep-v1/` (`rows.json`, `analysis.json`, `tables.md`, `sweep_summary.json`; private symlinked tree, not in Git). Regenerate: `python3 codesign/tools/sim_broad_sweep_v1.py && python3 codesign/tools/sim_broad_sweep_analyze_v1.py` (seed 20261020, about 12 s + 20 s).

## Answer to the owner question

Until now, no: W1 was a hand-enumerated 787-row grid over 11 families. This sweep draws 136,000 Latin-hypercube candidates (per sampler structure) across every knob the generator models, keeps the **20,246** that are valid and fit the +10% stretch memory, and adds all 787 v3 rows as anchors. Evaluating them takes 12 seconds on one core, so sweeps of this size are now cheap. The sweep is a sample, not an optimiser: frontier values below are lower bounds on what SIM allows.

## What I built and proved

- The driver imports the generator unchanged (`evaluate_candidate`, `_config`, `make_candidate`, `pareto`, `_mem_ok`, `binding_resource`, `in_sample_correction`) and uses the calibration/stream-fit snapshots embedded in the v3 `predictions.json` (the stored `e2e-stage-primitives-sol5-v1/*.json` files differ from those snapshots only in `code_git_head` and the stream leave-one-out table, neither used for predictions).
- **Reproduction test** (`test_v3_candidates_reproduce_v3_predictions_exactly`): all 787 v3 candidates re-evaluated through the driver equal v3 `predictions.json` exactly on ms/token, lo80/hi80, parameters, the full memory block and the in-sample correction. A second test shows the O(n log n) frontier used here equals the generator's `pareto` / `pareto_int4` on v3 for all four (gate x tier) cases. A third checks seeded determinism, validity of every kept row (GQA, loops_per_group, SD Engram implies Engram, stretch memory) and that rejected + kept = attempted. 4 tests pass.
- **Knobs sampled:** d_model 384-1024 (step 64) with head_dim 64 (80%) or 128 (20%) and n_heads = d/head_dim; n_kv_heads 1-4 (15% of draws are raw, so invalid GQA is counted); physical layers 1-8 (1-4 per group for ping-pong); loops 1-8 and `loops_per_group`; n_groups 2-4 with `core_resident=False`, policies `group_depth1` / `ring` (+1 or 2 spare slots), cache maintenance `hitops_x5path` / `cpu_read_ranges`; shared FFN 256-3072; MoE (4-128 experts, expert FFN 256-1536, top_k 1-3, route source `prev_token` / `at_layer` / `early_layer` / `token_id_hash`, held vs refetch, `per_layer` vs `per_step`, `cpu_read_ranges` on held `prev_token`); Engram v2 multiplier 0.5-4x on SDRAM or 1.5-16x on SD (5% clustered, labelled ANALYTIC-SCENARIO, as in v3); `head_rank` none/64/128/256/512; weight formats INT4 (70%) / INT2 / INT8 / INT4_ROW_SCALE for resident, INT4/INT2 for streamed/experts/lookup (scenario labels kept as the generator sets them); streamed-FFN extension (per_layer / per_pass, 256-2048, resident or ping-pong core); per-layer embedding dim 128/256/512; per-loop LoRA rank 2/4/8.
- **Vocab is not a sweep knob.** `stage_counts(vocab=)` takes a vocab argument, but `predict_stages` and `candidate_geometry` do not pass it (embedding bytes and head memory use the module constant `VOCAB`), so varying it needs an edit to calibrated code. I report ANALYTIC-head-scaling for the v3 picks instead (end of the tables).


## Reading the frontiers: two params axes, and why they disagree

The generator's frontier axis (`unique_total`) is dominated by the Engram table on SD (400-950M of it), so on that axis "more params" means "bigger lookup table" and ms barely moves. I therefore report **both** axes: unique params (generator definition) and **active params per token** (the compute actually done; loops reuse weights, so it tracks MACs). Headline (INT4-eligible, SIM, sweep + v3 vs v3 alone; max params on the frontier):

| Gate | Memory | v3 only: active M (ms) | sweep + v3: active M (ms) | v3 only: unique M | sweep + v3: unique M (ms) |
|---|---|---|---|---|---|
| <= 667 | strict | 44.3 (637) | **57.3** (666) | 950.9 | 1044.7 (394, MoE e32 + Engram 14x SD) |
| <= 667 | stretch | 44.8 (645) | **58.6** (624) | 950.9 | 1060.7 (190, MoE e64 refetch; SC64 stretch) |
| <= 1000 | strict | 45.5 (894) | **71.6** (950) | 950.9 | 1048.0 (725) |
| <= 1000 | stretch | 45.5 (894) | **75.4** (981) | 950.9 | 1060.7 (190) |

Active-axis gains are +29% / +31% / +57% / +66%. Unique-axis gains are 10-12% but come from MoE experts and Engram 14x, not from anything new about the machine. Frontier sizes: INT4 active frontiers have 52-63 rows (v3 alone 23-25); the unique frontier is 10-13 rows. Full per-frontier tables are below (`S` = sweep row, `V` = v3 row; v3 rows appear only where nothing sampled dominates them).

## Concepts: what the good designs spend, and why it works on this machine (all SIM)

1. **One wide block, looped many times (the dominant cluster).** 84% of INT4-frontier rows (74% of all-format) have 1 physical layer, with 5-8 loops, d_model 640-900, shared FFN 1.3-3k, and often n_kv_heads=1. It spends RDRAM on width instead of depth. In SIM a pass is a pass: at fixed 12 passes and d512/ffn1024, 3x4 / 2x6 / 1x12 layers/loops give 439.5 / 437.6 / 435.7 ms (-0.9%) while resident dense params drop 10.9M -> 6.4M and RDRAM high-water 6.50 -> 4.13 MB, so the freed ~2.4 MB buys width. This is a property of the cost model (the only per-layer term is `kvstore`, 0.1-0.3 ms), not a measured fact about the console; and it says nothing about whether a 1-layer model trains well. Restricting to physical layers >= 3 (or a streamed core) gives frontiers topping out at 48.8M active (667 ms) and 72.9M (1000 ms stretch), still above v3 but with the depth the T64 family has actually trained.
2. **Bulk knowledge on SD, small compute on the RSP.** Engram 9-14x on SD adds 600-950M unique params for a flat +15.0 ms (8.07 ms Engram compute proxy + 6.93 ms SD H=8 reads, the latter MEASURED-PHYS); SIM makes ms independent of table size and of d_model (`engram_mult:x2` = +0.0 ms in every pick). The table is capped by the 512 MB SD target (1,997 draws rejected for exceeding it). 42% of frontier rows use SD Engram.
3. **Low-rank head.** `head_rank` 64-256 appears in 69% of INT4-frontier rows (79% all-format) and saves 10-17 ms per pick (2-4%) and some RDRAM. SIM prices the factored head as two small GEMVs; the product has never run on the console, and quality is untested.
4. **The memory-stretch dividend is large on the active axis.** 44 of the 63 rows on the INT4 active 1000 ms stretch frontier bind on "RDRAM infeasible" (they sit in the +0-10% band), versus 14 of 24 for v3 alone: relaxing memory by 10% moves the 1000 ms ceiling from 71.6M to 75.4M active. Every one of those rows needs one of the recovery levers in the v3 note (FFN detune, placement audit, 9th bit).
5. **Format scenarios are the cheapest large lever, and the least measured.** INT2 resident GEMV cuts 28-128 ms per pick and INT4_ROW_SCALE 32-69 ms (rates 145 / 150 MMAC/s, both ANALYTIC-FROZEN-PREDICTION, 80% intervals 80-230 and 115-185); INT8 adds 143-550 ms and breaks strict memory. 59% of the all-format frontier's ms is under a frozen label.
6. **Ping-pong streamed core is a last resort, not a frontier member.** No streamed-core row (0%) is on any INT4 or all-format frontier. For D1024/D1536 the resident wide-and-looped alternatives beat them on every axis in SIM (joint beats: 142 and 119 rows). The one machine-level lever D has is the cache/ring policy: flipping ring -> depth-1 costs +355 / +477 ms. D is only worth its PI cost if quality needs 6 distinct physical layers.
7. **MoE is nearly free in ms and bounded by memory in SIM.** Doubling experts 32 -> 64 costs +11.4 ms (and breaks stretch memory); +1 top_k costs +171 ms. MoE is 6% of INT4-frontier rows (14% all-format), concentrated on the unique axis. The W5 MoE quality concern from the v3 note applies: SIM cannot see routing quality.

## Sensitivity and binding resource

Marginal cost around the v3 picks (table below): d_model +/-64 = 11-13 ms per million active params; shared FFN +/-128 = 11.3 (12.9 for D) ms/MA; loops +/-1 = 14-15 ms/MA (7.5-8.9 on D's cheap-direction); layers +/-1 = 14-19 ms/MA (the most expensive way to add compute because the SIM counts a full set of attention + FFN passes); Engram off = -15.0 ms; resident INT2 = -28 to -128 ms; ring flip = +355 to +477 ms. Engram multiplier is free in ms but costs SD bytes. So the cheapest compute in SIM is FFN width at 11.3 ms/MA and the dearest is depth.

Binding resource on the frontiers (generator definition: largest of RSP GEMV+head, RSP attention, CPU stages, PI wait): RSP GEMV+head binds 47 of 52 (667 strict) and 58 of 63 (1000 strict) INT4 active-frontier rows; CPU stages binds only the 5 cheapest rows on each active frontier (d448-768, 1 loop, 30-110 ms) and 7 of 12 unique-frontier rows (those are Engram-heavy: the flat 15 ms is CPU). PI wait binds none on any frontier; it binds 2,402 of 20,246 sampled rows (the ping-pong and streamed-FFN draws), none of them competitive. The strict v3 frontiers bind RSP GEMV+head on all rows. The machine, as modelled, is an RSP-GEMV-bound device on every competitive design.

## Generated tables (SIM v2.3 / ANALYTIC)

### Sweep volume and rejections (SIM driver, seed 20261020)

| Item | Count |
|---|---:|
| attempted draws | 136,000 |
| valid sampled rows kept (evaluated, within +10% stretch memory, <= 1500 ms) | 20,246 |
| v3 anchors (all 787 v3 candidates, incl. every pick) | 787 |
| rejected before eval: n_heads not divisible by n_kv_heads (GQA) | 8,502 |
| rejected before eval: d_model not divisible by head_dim | 12,239 |
| rejected before eval: head_rank >= min(d_model, vocab) | 1,708 |
| rejected after eval: RDRAM beyond +10% stretch | 84,132 |
| rejected after eval: SD tables > 512 MB | 1,997 |
| rejected after eval: SC64 SDRAM beyond +10% stretch | 4,612 |
| rejected after eval: ms/token > 1500 | 2,564 |
| evaluation errors | 0 |
| runtime (sample + evaluate, one CPU core) | 12.0 s |

Kept rows by sampler structure: dense 6,629, moe 1,702, pingpong 7,025, streamed_ffn 2,144, extras 2,746. Strict-memory feasible 16,406; stretch-only 3,840; INT4-eligible (no frozen-kernel / scenario label) 8,644.

### Frontier sizes (sweep + v3 anchors vs v3 alone) and binding resource

| Axis | Formats | Gate | Memory | Frontier rows (sweep+v3) | v3-only rows | Binding histogram (sweep+v3) | v3-only binding |
|---|---|---:|---|---:|---:|---|---|
| unique | int4 | 667 | strict | 12 | 9 | CPU stages 7, RSP GEMV+head 5 | RSP GEMV+head 9 |
| unique | int4 | 667 | stretch | 10 | 11 | CPU stages 7, RSP GEMV+head 2, SC64 SDRAM infeasible 1 | RSP GEMV+head 5, RDRAM infeasible 4, SC64 SDRAM infeasible 2 |
| unique | int4 | 1000 | strict | 13 | 9 | CPU stages 7, RSP GEMV+head 6 | RSP GEMV+head 9 |
| unique | int4 | 1000 | stretch | 10 | 11 | CPU stages 7, RSP GEMV+head 2, SC64 SDRAM infeasible 1 | RSP GEMV+head 5, RDRAM infeasible 4, SC64 SDRAM infeasible 2 |
| unique | allfmt | 667 | strict | 17 | 20 | RSP GEMV+head 9, CPU stages 8 | RSP GEMV+head 20 |
| unique | allfmt | 667 | stretch | 18 | 19 | CPU stages 8, RSP GEMV+head 7, SC64 SDRAM infeasible 2, RDRAM infeasible 1 | RSP GEMV+head 14, RDRAM infeasible 3, SC64 SDRAM infeasible 2 |
| unique | allfmt | 1000 | strict | 17 | 20 | RSP GEMV+head 9, CPU stages 8 | RSP GEMV+head 20 |
| unique | allfmt | 1000 | stretch | 18 | 19 | CPU stages 8, RSP GEMV+head 7, SC64 SDRAM infeasible 2, RDRAM infeasible 1 | RSP GEMV+head 14, RDRAM infeasible 3, SC64 SDRAM infeasible 2 |
| active | int4 | 667 | strict | 52 | 24 | RSP GEMV+head 47, CPU stages 5 | RSP GEMV+head 24 |
| active | int4 | 667 | stretch | 52 | 23 | RDRAM infeasible 34, RSP GEMV+head 13, CPU stages 4, SC64 SDRAM infeasible 1 | RDRAM infeasible 14, SC64 SDRAM infeasible 5, RSP GEMV+head 4 |
| active | int4 | 1000 | strict | 63 | 25 | RSP GEMV+head 58, CPU stages 5 | RSP GEMV+head 25 |
| active | int4 | 1000 | stretch | 63 | 24 | RDRAM infeasible 44, RSP GEMV+head 14, CPU stages 4, SC64 SDRAM infeasible 1 | RDRAM infeasible 14, RSP GEMV+head 5, SC64 SDRAM infeasible 5 |
| active | allfmt | 667 | strict | 39 | 26 | RSP GEMV+head 33, CPU stages 6 | RSP GEMV+head 26 |
| active | allfmt | 667 | stretch | 42 | 29 | RSP GEMV+head 30, CPU stages 6, SC64 SDRAM infeasible 4, RDRAM infeasible 2 | RSP GEMV+head 22, RDRAM infeasible 7 |
| active | allfmt | 1000 | strict | 47 | 32 | RSP GEMV+head 41, CPU stages 6 | RSP GEMV+head 32 |
| active | allfmt | 1000 | stretch | 53 | 36 | RSP GEMV+head 38, CPU stages 6, RDRAM infeasible 5, SC64 SDRAM infeasible 4 | RSP GEMV+head 26, RDRAM infeasible 10 |

#### INT4 active-params frontier, <= 667 ms, strict memory: 52 rows (every 3th shown; `S`=sweep, `V`=v3 anchor)

| src | ms | unique M | active M | binding | RDRAM B | config |
|---|---:|---:|---:|---|---:|---|
| S | 30.0 | 5.6 | 5.6 | CPU stages | 3,678,442 | d448h7kv1 L1 x1 ffn256 hrank128 |
| S | 44.3 | 13.3 | 9.1 | CPU stages | 5,379,048 | d768h12kv1 L1 x1 ffn256 hrank64 ple512 |
| S | 83.1 | 12.5 | 12.5 | RSP GEMV+head | 7,382,274 | d704h11kv1 L1 x1 ffn1600 hrank256 |
| S | 110.1 | 11.6 | 15.2 | RSP GEMV+head | 6,925,712 | d896h14kv2 L1 x2 ffn640 hrank64 lora8 |
| S | 160.1 | 215.0 | 19.7 | RSP GEMV+head | 7,509,356 | d896h7kv1 L1 x3 ffn448 engram3x@sd hrank256 |
| S | 205.7 | 12.0 | 21.8 | RSP GEMV+head | 7,149,704 | d896h14kv1 L1 x4 ffn576 hrank128 lora8 |
| S | 219.3 | 11.9 | 23.0 | RSP GEMV+head | 7,056,238 | d704h11kv1 L1 x3 ffn2112 hrank64 |
| S | 241.6 | 11.8 | 26.7 | RSP GEMV+head | 7,030,704 | d768h6kv2 L1 x4 ffn1472 hrank64 |
| S | 289.6 | 12.1 | 28.6 | RSP GEMV+head | 7,162,148 | d896h14kv1 L1 x5 ffn896 hrank64 |
| S | 327.8 | 11.9 | 33.3 | RSP GEMV+head | 7,102,172 | d896h7kv1 L1 x7 ffn640 hrank64 lora8 |
| S | 420.9 | 212.0 | 37.5 | RSP GEMV+head | 6,119,840 | d512h4kv1 L1 x6 ffn3072 engram3x@sd hrank64 |
| S | 440.1 | 12.3 | 40.7 | RSP GEMV+head | 7,276,000 | d704h11kv1 L1 x6 ffn2176 hrank64 lora4 |
| S | 486.1 | 113.0 | 43.7 | RSP GEMV+head | 6,432,688 | d512h4kv2 L1 x7 ffn3008 engram1.5x@sd hrank128 ple128 |
| S | 502.5 | 12.6 | 47.1 | RSP GEMV+head | 7,454,328 | d768h12kv3 L1 x7 ffn1856 hrank64 |
| S | 545.6 | 12.2 | 48.5 | RSP GEMV+head | 7,199,892 | d576h9kv3 L1 x8 ffn2496 hrank256 |
| S | 598.9 | 79.6 | 51.5 | RSP GEMV+head | 7,554,912 | d512h4kv4 L2 x6 ffn1856 engram1x@sdram |
| S | 646.0 | 12.7 | 54.0 | RSP GEMV+head | 7,481,030 | d704h11kv1 L1 x7 ffn2752 |
| S | 665.6 | 11.8 | 57.3 | RSP GEMV+head | 6,995,048 | d640h5kv1 L1 x8 ffn2880 |

#### INT4 active-params frontier, <= 1000 ms, strict memory: 63 rows (every 4th shown; `S`=sweep, `V`=v3 anchor)

| src | ms | unique M | active M | binding | RDRAM B | config |
|---|---:|---:|---:|---|---:|---|
| S | 30.0 | 5.6 | 5.6 | CPU stages | 3,678,442 | d448h7kv1 L1 x1 ffn256 hrank128 |
| S | 56.5 | 11.1 | 10.0 | RSP GEMV+head | 6,011,010 | d704h11kv1 L1 x1 ffn384 hrank256 ple128 |
| S | 109.0 | 950.2 | 13.7 | CPU stages | 6,006,144 | d768h12kv4 L1 x2 ffn640 engram14x@sd hrank64 |
| S | 160.1 | 215.0 | 19.7 | RSP GEMV+head | 7,509,356 | d896h7kv1 L1 x3 ffn448 engram3x@sd hrank256 |
| S | 209.8 | 10.9 | 22.0 | RSP GEMV+head | 6,550,640 | d512h4kv4 L1 x3 ffn2944 hrank128 |
| S | 239.1 | 11.1 | 23.5 | RSP GEMV+head | 6,666,730 | d832h13kv1 L1 x5 ffn640 hrank128 lora2 |
| S | 289.6 | 12.1 | 28.6 | RSP GEMV+head | 7,162,148 | d896h14kv1 L1 x5 ffn896 hrank64 |
| S | 370.4 | 12.0 | 34.6 | RSP GEMV+head | 7,100,384 | d768h12kv1 L1 x6 ffn1408 hrank128 |
| S | 428.6 | 12.7 | 40.2 | RSP GEMV+head | 7,492,460 | d640h10kv2 L1 x5 ffn3072 hrank64 |
| S | 486.1 | 113.0 | 43.7 | RSP GEMV+head | 6,432,688 | d512h4kv2 L1 x7 ffn3008 engram1.5x@sd hrank128 ple128 |
| S | 503.5 | 12.7 | 47.8 | RSP GEMV+head | 7,506,552 | d768h12kv4 L1 x7 ffn1856 hrank64 |
| S | 580.5 | 815.7 | 50.1 | RSP GEMV+head | 6,013,120 | d512h4kv4 L1 x8 ffn3008 engram12x@sd |
| S | 646.0 | 12.7 | 54.0 | RSP GEMV+head | 7,481,030 | d704h11kv1 L1 x7 ffn2752 |
| S | 684.3 | 12.7 | 57.4 | RSP GEMV+head | 7,493,392 | d768h12kv2 L1 x8 ffn2176 |
| S | 751.8 | 12.4 | 60.6 | RSP GEMV+head | 7,319,600 | d640h5kv1 L2 x8 ffn1280 lora2 |
| S | 886.4 | 24.5 | 69.2 | RSP GEMV+head | 6,965,512 | d384h3kv3 L3 x8 ffn1856 ple512 |

#### INT4 active-params frontier, <= 1000 ms, stretch memory (+10%): 63 rows (every 4th shown; `S`=sweep, `V`=v3 anchor)

| src | ms | unique M | active M | binding | RDRAM B | config |
|---|---:|---:|---:|---|---:|---|
| S | 30.0 | 5.6 | 5.6 | CPU stages | 3,678,442 | d448h7kv1 L1 x1 ffn256 hrank128 |
| S | 56.5 | 11.1 | 10.0 | RSP GEMV+head | 6,011,010 | d704h11kv1 L1 x1 ffn384 hrank256 ple128 |
| S | 103.4 | 14.0 | 14.0 | RDRAM infeasible | 8,200,572 | d832h13kv1 L2 x1 ffn384 hrank256 |
| S | 132.8 | 47.1 | 17.1 | RDRAM infeasible | 7,773,896 | d832h13kv1 L1 x2 ffn832 engram0.5x@sdram hrank256 |
| S | 162.3 | 81.4 | 19.8 | RDRAM infeasible | 8,185,544 | d832h13kv1 L1 x2 ffn1600 engram1x@sdram hrank128 |
| S | 241.6 | 11.8 | 26.7 | RSP GEMV+head | 7,030,704 | d768h6kv2 L1 x4 ffn1472 hrank64 |
| S | 310.5 | 954.5 | 31.4 | RDRAM infeasible | 8,206,408 | d896h14kv1 L1 x4 ffn1408 engram14x@sd hrank128 |
| S | 351.2 | 14.1 | 34.7 | RDRAM infeasible | 8,237,444 | d896h14kv1 L1 x5 ffn1280 hrank128 lora8 |
| S | 400.6 | 80.6 | 37.2 | RDRAM infeasible | 7,810,704 | d704h11kv1 L1 x6 ffn1728 engram1x@sdram hrank256 |
| S | 453.6 | 621.4 | 43.4 | RDRAM infeasible | 8,268,288 | d896h14kv2 L1 x6 ffn1408 engram9x@sd hrank128 ple256 |
| S | 488.5 | 617.4 | 44.4 | RSP GEMV+head | 7,428,266 | d832h13kv1 L1 x7 ffn1472 engram9x@sd hrank64 |
| S | 514.7 | 15.8 | 48.5 | RDRAM infeasible | 7,905,804 | d960h15kv3 L1 x8 ffn960 hrank64 ple256 |
| S | 567.7 | 13.3 | 53.2 | RDRAM infeasible | 7,823,888 | d768h12kv4 L1 x8 ffn1792 hrank128 lora2 |
| S | 690.1 | 620.8 | 59.6 | RDRAM infeasible | 8,072,056 | d768h12kv4 L1 x7 ffn2560 engram9x@sd ple256 |
| S | 734.8 | 13.4 | 62.9 | RDRAM infeasible | 7,862,032 | d768h12kv3 L1 x8 ffn2432 |
| S | 821.1 | 13.8 | 71.2 | RDRAM infeasible | 8,227,904 | d512h4kv4 L2 x7 ffn2432 |

#### INT4 unique-params frontier, <= 667 ms, strict memory: 12 rows (every 1th shown; `S`=sweep, `V`=v3 anchor)

| src | ms | unique M | active M | binding | RDRAM B | config |
|---|---:|---:|---:|---|---:|---|
| S | 30.0 | 5.6 | 5.6 | CPU stages | 3,678,442 | d448h7kv1 L1 x1 ffn256 hrank128 |
| S | 35.9 | 10.3 | 6.2 | CPU stages | 3,861,226 | d448h7kv1 L1 x1 ffn512 hrank128 ple512 |
| S | 44.3 | 13.3 | 9.1 | CPU stages | 5,379,048 | d768h12kv1 L1 x1 ffn256 hrank64 ple512 |
| S | 51.8 | 76.2 | 9.1 | CPU stages | 5,502,300 | d640h5kv1 L1 x1 ffn576 engram1x@sdram hrank128 |
| S | 54.3 | 206.4 | 6.2 | CPU stages | 3,225,936 | d384h3kv3 L1 x2 ffn384 engram3x@sd hrank64 |
| S | 64.5 | 948.9 | 9.4 | CPU stages | 5,351,452 | d640h10kv2 L1 x1 ffn704 engram14x@sd hrank128 |
| S | 92.6 | 953.1 | 6.3 | RSP GEMV+head | 4,424,164 | d384h3kv3 L1 x1 ffn1024 moe e8f896k1 prev_token/refetch engram14x@sd |
| S | 127.6 | 957.4 | 9.5 | RSP GEMV+head | 5,265,332 | d448h7kv1 L2 x1 ffn1472 engram14x@sd ple512 |
| S | 143.5 | 985.1 | 9.1 | CPU stages | 5,351,820 | d384h6kv1 L3 x1 ffn448 moe e16f704k1 prev_token/held engram14x@sd hrank64 |
| S | 225.5 | 1003.7 | 11.1 | RSP GEMV+head | 6,291,190 | d576h9kv3 L1 x1 ffn768 moe e32f1024k2 prev_token/held engram14x@sd |
| S | 337.8 | 1021.6 | 19.8 | RSP GEMV+head | 4,082,192 | d448h7kv1 L1 x6 ffn256 moe e128f448k3 prev_token/held engram14x@sd |
| S | 393.9 | 1044.7 | 20.5 | RSP GEMV+head | 7,006,736 | d448h7kv1 L2 x2 ffn384 moe e32f1152k2 prev_token/held engram14x@sd |

#### INT4 unique-params frontier, <= 1000 ms, stretch memory (+10%): 10 rows (every 1th shown; `S`=sweep, `V`=v3 anchor)

| src | ms | unique M | active M | binding | RDRAM B | config |
|---|---:|---:|---:|---|---:|---|
| S | 30.0 | 5.6 | 5.6 | CPU stages | 3,678,442 | d448h7kv1 L1 x1 ffn256 hrank128 |
| S | 35.9 | 10.3 | 6.2 | CPU stages | 3,861,226 | d448h7kv1 L1 x1 ffn512 hrank128 ple512 |
| S | 44.3 | 13.3 | 9.1 | CPU stages | 5,379,048 | d768h12kv1 L1 x1 ffn256 hrank64 ple512 |
| S | 51.8 | 76.2 | 9.1 | CPU stages | 5,502,300 | d640h5kv1 L1 x1 ffn576 engram1x@sdram hrank128 |
| S | 54.3 | 206.4 | 6.2 | CPU stages | 3,225,936 | d384h3kv3 L1 x2 ffn384 engram3x@sd hrank64 |
| S | 64.5 | 948.9 | 9.4 | CPU stages | 5,351,452 | d640h10kv2 L1 x1 ffn704 engram14x@sd hrank128 |
| S | 92.6 | 953.1 | 6.3 | RSP GEMV+head | 4,424,164 | d384h3kv3 L1 x1 ffn1024 moe e8f896k1 prev_token/refetch engram14x@sd |
| S | 127.6 | 957.4 | 9.5 | RSP GEMV+head | 5,265,332 | d448h7kv1 L2 x1 ffn1472 engram14x@sd ple512 |
| S | 143.5 | 985.1 | 9.1 | CPU stages | 5,351,820 | d384h6kv1 L3 x1 ffn448 moe e16f704k1 prev_token/held engram14x@sd hrank64 |
| S | 189.9 | 1060.7 | 11.5 | SC64 SDRAM infeasible | 5,990,476 | d384h6kv1 L3 x1 ffn960 moe e64f512k2 prev_token/refetch engram14x@sd |

### Rows that beat a v3 pick (INT4-eligible rows unless marked; SIM v2.3)

`joint` = no worse than the pick on unique params, active params (>= 0.99x) and ms (<= 1.0x) and >= 5% better on one of the three. `literal` = the owner-task wording on one params axis only (>= 5% more params at <= ms, or >= 0.99x params at >= 5% lower ms).

| v3 pick | tier | pick ms | pick unique / active M | joint (all / INT4) | literal-unique (all / INT4) | literal-active (all / INT4) |
|---|---|---:|---|---:|---:|---:|
| `A_engram_sd_14x` | strict | 454.5 | 950.9 / 31.5 | 36 / 9 | 599 / 271 | 559 / 197 |
| `C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr` | strict | 482.7 | 487.3 / 31.5 | 160 / 58 | 1964 / 829 | 823 / 335 |
| `B_resident_f1408_engram_6x_sd` | strict | 534.7 | 415.8 / 38.5 | 90 / 22 | 2725 / 1116 | 340 / 99 |
| `D_pingpong_g3_3_3_f1024_engram_6x_sd_ring_cr` | strict | 687.2 | 420.8 / 44.8 | 142 / 36 | 3076 / 1212 | 588 / 166 |
| `D_pingpong_g3_3_3_f1536_engram_6x_sd_ring_cr` | stretch | 870.0 | 425.5 / 59.0 | 119 / 21 | 4058 / 1583 | 439 / 86 |

#### `A_engram_sd_14x` (454.5 ms, 950.9M unique, 31.5M active, strict): best joint beats

| kind | ms | unique M | active M | binding | RDRAM B | full config |
|---|---:|---:|---:|---|---:|---|
| INT4 | 447.1 | 950.7 | 37.6 | RSP GEMV+head | 6,333,888 | d640h5kv1 L1 x6 ffn2240 engram14x@sd |
| INT4 | 387.4 | 952.5 | 36.5 | RSP GEMV+head | 7,204,832 | d768h12kv3 L1 x6 ffn1408 engram14x@sd hrank128 |
| INT4 | 439.1 | 951.9 | 36.3 | RSP GEMV+head | 7,003,100 | d576h9kv3 L2 x5 ffn1216 engram14x@sd hrank128 |
| INT4 | 426.4 | 953.1 | 34.9 | RSP GEMV+head | 7,496,740 | d896h14kv1 L1 x5 ffn1344 engram14x@sd |
| ANALYTIC-FROZEN-PREDICTION | 406.6 | 963.4 | 44.5 | RSP GEMV+head | 7,203,244 | d960h15kv3 L2 x3 ffn1024 engram14x@sd hrank512 fmt:r=INT2 |
| ANALYTIC-FROZEN-PREDICTION | 451.2 | 955.3 | 43.7 | RSP GEMV+head | 4,936,900 | d896h14kv2 L1 x5 ffn1920 engram14x@sd lora8 fmt:r=INT2 |

#### `C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr` (482.7 ms, 487.3M unique, 31.5M active, strict): best joint beats

| kind | ms | unique M | active M | binding | RDRAM B | full config |
|---|---:|---:|---:|---|---:|---|
| INT4 | 464.0 | 613.7 | 40.4 | RSP GEMV+head | 5,590,464 | d512h4kv1 L1 x8 ffn2432 engram9x@sd hrank64 |
| INT4 | 477.9 | 617.1 | 39.6 | RSP GEMV+head | 7,335,130 | d704h11kv1 L1 x5 ffn2624 engram9x@sd |
| INT4 | 480.6 | 952.2 | 39.5 | RSP GEMV+head | 7,073,488 | d768h12kv2 L1 x6 ffn1728 engram14x@sd lora4 |
| INT4 | 448.3 | 617.9 | 38.9 | RSP GEMV+head | 6,489,976 | d768h6kv2 L1 x7 ffn1280 engram9x@sd ple256 |
| ANALYTIC-FROZEN-PREDICTION | 457.1 | 817.9 | 46.0 | RSP GEMV+head | 7,089,428 | d640h10kv1 L1 x7 ffn2432 engram12x@sd hrank128 fmt:r=INT4_ROW_SCALE |
| ANALYTIC-SCENARIO: localit | 469.9 | 619.3 | 44.8 | RSP GEMV+head | 4,801,568 | d1024h16kv2 L1 x6 ffn1152 engram9x@sd fmt:r=INT2 |

#### `B_resident_f1408_engram_6x_sd` (534.7 ms, 415.8M unique, 38.5M active, strict): best joint beats

| kind | ms | unique M | active M | binding | RDRAM B | full config |
|---|---:|---:|---:|---|---:|---|
| INT4 | 488.5 | 617.4 | 44.4 | RSP GEMV+head | 7,428,266 | d832h13kv1 L1 x7 ffn1472 engram9x@sd hrank64 |
| INT4 | 518.8 | 416.0 | 44.1 | RSP GEMV+head | 7,431,928 | d768h12kv4 L1 x6 ffn1984 engram6x@sd lora2 |
| INT4 | 533.4 | 818.0 | 43.8 | RSP GEMV+head | 7,117,776 | d704h11kv1 L1 x6 ffn2432 engram12x@sd |
| INT4 | 524.9 | 818.5 | 43.6 | RSP GEMV+head | 7,334,368 | d768h12kv2 L1 x6 ffn2048 engram12x@sd |
| ANALYTIC-FROZEN-PREDICTION | 504.9 | 957.3 | 51.4 | RSP GEMV+head | 5,488,888 | d896h14kv1 L1 x8 ffn1152 engram14x@sd hrank512 fmt:r=INT2 |
| ANALYTIC-FROZEN-PREDICTION | 493.8 | 424.8 | 50.8 | RSP GEMV+head | 6,795,196 | d704h11kv1 L2 x3 ffn2880 engram6x@sd hrank128 lora2 fmt:r=INT2/s=INT2/e=INT2/l=INT2 |

#### `D_pingpong_g3_3_3_f1024_engram_6x_sd_ring_cr` (687.2 ms, 420.8M unique, 44.8M active, strict): best joint beats

| kind | ms | unique M | active M | binding | RDRAM B | full config |
|---|---:|---:|---:|---|---:|---|
| INT4 | 664.7 | 952.0 | 54.1 | RSP GEMV+head | 6,973,372 | d704h11kv1 L1 x8 ffn2304 engram14x@sd |
| INT4 | 680.7 | 618.1 | 53.3 | RSP GEMV+head | 6,649,776 | d640h5kv1 L2 x8 ffn1024 engram9x@sd ple128 |
| INT4 | 641.6 | 416.9 | 52.9 | RSP GEMV+head | 7,335,878 | d704h11kv1 L1 x7 ffn2624 engram6x@sd ple128 |
| INT4 | 637.3 | 616.7 | 52.3 | RSP GEMV+head | 7,097,872 | d768h12kv2 L1 x8 ffn1856 engram9x@sd |
| ANALYTIC-FROZEN-PREDICTION | 642.9 | 424.5 | 66.1 | RSP GEMV+head | 6,789,952 | d768h6kv3 L2 x4 ffn2432 engram6x@sd fmt:r=INT2 |
| ANALYTIC-FROZEN-PREDICTION | 629.6 | 432.2 | 64.9 | RSP GEMV+head | 7,355,392 | d1024h8kv1 L1 x5 ffn1152 g3[5,3,1] core:ring+1/cpu_read_ranges engram6x@sd hrank256 fmt:r=INT2 |

#### `D_pingpong_g3_3_3_f1536_engram_6x_sd_ring_cr` (870.0 ms, 425.5M unique, 59.0M active, stretch): best joint beats

| kind | ms | unique M | active M | binding | RDRAM B | full config |
|---|---:|---:|---:|---|---:|---|
| INT4 | 851.3 | 616.8 | 65.5 | RSP GEMV+head | 7,241,992 | d576h9kv3 L2 x8 ffn1664 engram9x@sd |
| INT4 | 779.9 | 953.3 | 64.9 | RDRAM infeasible | 7,699,132 | d704h11kv1 L1 x8 ffn2944 engram14x@sd |
| INT4 | 838.6 | 954.3 | 64.9 | RDRAM infeasible | 8,317,984 | d512h8kv1 L2 x6 ffn2880 engram14x@sd |
| INT4 | 868.4 | 816.9 | 63.8 | RSP GEMV+head | 6,662,584 | d448h7kv1 L2 x8 ffn2432 engram12x@sd |
| ANALYTIC-FROZEN-PREDICTION | 733.6 | 624.0 | 80.2 | RSP GEMV+head | 6,145,088 | d1024h16kv2 L1 x7 ffn2496 engram9x@sd hrank64 fmt:r=INT2 |
| ANALYTIC-FROZEN-PREDICTION | 706.9 | 425.7 | 79.0 | RSP GEMV+head | 6,978,848 | d1024h16kv2 L1 x6 ffn2880 engram6x@sd hrank256 fmt:r=INT2 |

### Sensitivity: marginal SIM ms per million params, one knob at a time around each v3 pick

`ms/MA` = delta ms per +1M active params/token (knobs that move compute); `ms/MU` = per +1M unique params. Memory columns: S = still strict-feasible, T = still stretch-feasible.

| knob change | A14x | C-MoE | B1408 | D1024 | D1536 |
|---|---|---|---|---|---|
| d_model:-64 | -52.4 ms 11.3/MA ST | -55.9 ms 12.1/MA ST | -60.2 ms 10.9/MA ST | -85.4 ms 12.9/MA ST | -104.8 ms 12.5/MA ST |
| d_model:+64 | +54.1 ms 11.2/MA ST | +57.7 ms 12.0/MA ST | +62.0 ms 10.9/MA -- | +88.6 ms 12.8/MA -T | +108.1 ms 12.4/MA -- |
| layers:-1 | -133.3 ms 15.0/MA ST | -139.6 ms 15.6/MA ST | -160.1 ms 14.2/MA ST | -328.5 ms 16.4/MA ST | -430.2 ms 15.9/MA ST |
| layers:+1 | +133.3 ms 15.0/MA -T | +139.6 ms 15.6/MA -T | +160.1 ms 14.2/MA -- | +384.8 ms 19.2/MA -T | +494.2 ms 18.2/MA -- |
| loops:-1 | -98.6 ms 14.7/MA ST | -100.4 ms 15.0/MA ST | -118.6 ms 14.0/MA ST | -119.1 ms 8.9/MA ST | -135.4 ms 7.5/MA -T |
| loops:+1 | +98.6 ms 14.7/MA ST | +100.4 ms 15.0/MA ST | +118.6 ms 14.0/MA ST | +198.3 ms 14.8/MA ST | +251.9 ms 13.9/MA -T |
| shared_ffn:-128 | -26.7 ms 11.3/MA ST | -26.7 ms 11.3/MA ST | -26.7 ms 11.3/MA ST | -45.7 ms 12.9/MA ST | -45.7 ms 12.9/MA -T |
| shared_ffn:+128 | +26.7 ms 11.3/MA ST | +26.7 ms 11.3/MA ST | +26.7 ms 11.3/MA -T | +45.7 ms 12.9/MA ST | +45.7 ms 12.9/MA -- |
| expert_ffn:-128 | n/a | -29.1 ms 12.3/MA ST | n/a | n/a | n/a |
| expert_ffn:+128 | n/a | +29.7 ms 12.6/MA ST | n/a | n/a | n/a |
| top_k:+1 | n/a | +170.8 ms 18.1/MA -T | n/a | n/a | n/a |
| num_experts:16 | n/a | -5.7 ms 232.7/MA ST | n/a | n/a | n/a |
| num_experts:64 | n/a | +11.4 ms 232.7/MA -- | n/a | n/a | n/a |
| engram:off | -15.0 ms 28.5/MA ST | -15.0 ms 28.5/MA ST | -15.0 ms 28.5/MA ST | -15.0 ms 28.5/MA ST | -15.0 ms 28.5/MA -T |
| engram_mult:x2 | +0.0 ms  ST | +0.0 ms  ST | +0.0 ms  ST | +0.0 ms  ST | +0.0 ms  -T |
| head_rank:256 | -17.3 ms  -T | -9.7 ms  -T | -17.3 ms  -- | -17.4 ms  -T | -11.8 ms  -- |
| resident_fmt:INT2 | -41.3 ms  ST | -27.9 ms  ST | -51.3 ms  ST | -86.2 ms  ST | -127.6 ms  ST |
| resident_fmt:INT4_ROW_SCALE | -48.1 ms  ST | -32.2 ms  ST | -59.8 ms  ST | -55.2 ms  ST | -69.1 ms  -T |
| resident_fmt:INT8 | +211.0 ms  -- | +142.9 ms  -- | +262.1 ms  -- | +397.4 ms  -- | +549.8 ms  -- |
| stream_policy:flip | n/a | n/a | n/a | +355.2 ms  ST | +477.4 ms  ST |

### Term vetting (INT4 frontier union, 119 rows; all-format union, 72 rows)

Share of frontier ms by evidence class (generator labels):

| Evidence class | INT4 frontier | all-format frontier |
|---|---:|---:|
| MEASURED-PHYS calibrated stage | 95.7% | 36.2% |
| SIM-EXTRAP | 2.7% | 3.4% |
| MEASURED-PHYS primitive (SD) | 0.7% | 1.0% |
| SIM discrete-event (PWD5 MEASURED-PHYS) | 0.5% | 0.2% |
| LOWER BOUND (pure MAC) | 0.2% | 0.3% |
| SIM-FIT in-sample (v2.3 captures) | 0.1% | 0.2% |
| ANALYTIC-FROZEN-PREDICTION | 0.0% | 58.6% |

Stage ms share and distance from the SOL5 calibrated shape (work ratio vs d512 / 3x4 / ffn1024 / 8 heads / vocab 8192; p10-p90 across frontier rows; score = ms share x |log2 ratio|):

| stage | ms share (INT4 / all-fmt) | work ratio p10 / median / p90 (INT4) | score INT4 | score all-fmt | rows with >= 5% of ms (INT4) |
|---|---:|---|---:|---:|---:|
| gemv | 57.6% / 54.7% | 0.13 / 1.04 / 2.18 | 0.477 | 0.655 | 119 |
| act | 9.3% / 7.5% | 0.06 / 0.65 / 1.96 | 0.092 | 0.059 | 86 |
| asoft | 7.3% / 7.5% | 0.12 / 0.54 / 1.00 | 0.044 | 0.063 | 98 |
| head | 4.5% / 5.5% | 0.14 / 0.28 / 1.50 | 0.033 | 0.040 | 46 |
| norm | 3.0% / 2.9% | 0.17 / 0.50 / 1.17 | 0.030 | 0.037 | 10 |
| epilogue | 3.5% / 3.5% | 0.12 / 0.71 / 1.49 | 0.030 | 0.038 | 17 |
| quant | 3.6% / 3.7% | 0.16 / 0.72 / 1.36 | 0.022 | 0.032 | 7 |
| akey | 2.3% / 2.6% | 0.15 / 0.69 / 1.25 | 0.013 | 0.024 | 0 |
| aval | 1.9% / 2.1% | 0.15 / 0.69 / 1.25 | 0.010 | 0.020 | 0 |

Knob prevalence among frontier rows (fraction of frontier-union rows):

| feature | INT4 frontier | all-format frontier |
|---|---:|---:|
| layers==1 | 84% | 74% |
| layers>=3 | 5% | 10% |
| n_kv_heads==1 | 48% | 38% |
| head_dim==128 | 26% | 26% |
| d_model>=768 | 58% | 72% |
| ffn>=2048 | 29% | 29% |
| loops>=6 | 53% | 25% |
| head_rank set | 69% | 79% |
| engram on | 50% | 61% |
| engram on SD | 42% | 47% |
| engram >= 6x | 34% | 32% |
| MoE | 6% | 14% |
| streamed core | 0% | 0% |
| ring | 0% | 0% |
| non-INT4 resident | 0% | 78% |
| per-layer embedding | 18% | 22% |
| LoRA | 13% | 8% |

### Physical layers >= 3 (calibrated depth) or streamed core: INT4 active-params frontier

| gate | memory | rows | ms range | active M range | sample of config |
|---|---|---:|---|---|---|
| 667 | strict | 36 | 64-596 | 7.0-48.8 | d512h4kv4 L4 x6 ffn512 engram14x@sd |
| 667 | stretch | 41 | 64-596 | 7.0-48.8 | d512h4kv4 L4 x6 ffn512 engram14x@sd |
| 1000 | strict | 48 | 64-906 | 7.0-70.9 | d384h3kv3 L4 x8 ffn1280 engram12x@sd hrank64 ple512 |
| 1000 | stretch | 51 | 64-920 | 7.0-72.9 | d512h4kv1 L3 x8 ffn1408 engram14x@sd hrank64 |

### Vocabulary (ANALYTIC-head-scaling; not part of the sweep)

`stage_counts(vocab=)` exists, but `predict_stages` and `candidate_geometry` do not pass it (embedding/memory use the module constant VOCAB), so vocab cannot be a sweep knob without editing calibrated code. Instead, for each v3 pick: head-GEMV ms scaled linearly in vocab (epilogue/argmax/embedding-gather not scaled), tied-embedding params and RDRAM bytes added at the resident format.

| pick | vocab | +head ms | +params M | +RDRAM B | RDRAM after (limit 7,597,480) |
|---|---:|---:|---:|---:|---:|
| A14x | 12,288 | +17.2 | +2.10 | +1,114,112 | 7,612,480 |
| A14x | 16,384 | +34.4 | +4.19 | +2,228,224 | 8,726,592 |
| C-MoE | 12,288 | +17.2 | +2.10 | +1,114,112 | 7,638,592 |
| C-MoE | 16,384 | +34.4 | +4.19 | +2,228,224 | 8,752,704 |
| B1408 | 12,288 | +17.2 | +2.10 | +1,114,112 | 8,566,336 |
| B1408 | 16,384 | +34.4 | +4.19 | +2,228,224 | 9,680,448 |
| D1024 | 12,288 | +17.2 | +2.10 | +1,114,112 | 7,939,632 |
| D1024 | 16,384 | +34.4 | +4.19 | +2,228,224 | 9,053,744 |
| D1536 | 12,288 | +17.2 | +2.10 | +1,114,112 | 9,205,296 |
| D1536 | 16,384 | +34.4 | +4.19 | +2,228,224 | 10,319,408 |

(Tables above regenerate from `analysis.json`; the rows shown are an every-Nth sample of each frontier, full lists are in `analysis.json`. "binding = RDRAM infeasible" on a stretch row means it sits in the +0-10% band, not that it is invalid.)

## Vetting the machine model: the five least-validated terms the frontier depends on

Frontier ms is 95.7% under the SOL5 stage-model label for the INT4 frontier, but that label means "scaled from one measured geometry", not "measured at this shape": every sampled frontier row is extrapolated (median d_model 1.5x, shared FFN 1.4x, heads 1.4x, passes 0.5x the d512 / 3x4 / ffn1024 calibration geometry; held-out checks so far cover FFN width to 1344, SD Engram, a 3x2 ring and slot-resident MoE). `gemv` alone is 57.6% of the INT4 frontier's ms. Ranked by (ms share x distance from the calibrated shape) and by how little is measured:

1. **INT2 / INT4_ROW_SCALE / INT8 kernel rates (ANALYTIC-FROZEN-PREDICTION).** 58.6% of the all-format frontier's ms; 78% of those rows use a non-INT4 resident format; INT2 moves the picks by -28 to -128 ms. Nothing here has run (rates 145 / 150 / 65 MMAC/s with 80% intervals up to 230 MMAC/s). *Probe ROM:* one SOL5-style GEMV kernel per format at the two shapes (512x1024 and 1024x2048 rows x cols) plus the 8192 x 512 head, measure MMAC/s with PI idle. *Moves the frontier:* if INT2 measures below ~100 MMAC/s the all-format frontier collapses onto the INT4 one; at 230 the picks gain another 50-100 ms.
2. **GEMV on wide / large-FFN shapes.** The 120.7 MMAC/s INT4 rate and the A (ms/MAC) + B (ms/row) fit come from d512, ffn1024 (body and head, two points); 58% of INT4-frontier rows have d_model >= 768 and 29% have FFN >= 2048, with GEMV work 0.13-2.18x the base (p10-p90). *Probe ROM:* GEMV grid d in {512, 768, 1024} x ffn in {1024, 2048, 3072} (gate/up/down shapes) and the KV projection at n_kv_heads 1/2/4, PI idle, resident weights. *Moves the frontier:* a 10% rate drop at d >= 768 is +6% ms (about +40 ms at 667), enough to reverse the wide-block ranking in cluster 1 back toward d512-640; a flat rate keeps it.
3. **Per-layer and per-pass fixed costs at 1 layer x many loops.** SIM charges almost nothing per layer (`kvstore` 0.1-0.3 ms) and the 84% L1 share of the frontier is entirely a consequence. *Probe ROM:* the SOL5 decode build with total passes fixed at 12 and layers x loops in {1x12, 2x6, 3x4, 6x2} (weights resident, same d/ffn), measuring ms and RDRAM high-water. *Moves the frontier:* SIM says 435.7-445.2 ms across the four splits; if 1x12 costs +5% or more (layer-switch, I-cache / weight-pointer effects, 10 ms each), the L1 cluster loses its edge; if it matches SIM, the memory freed by depth buys the width gains above.
4. **Attention stages at other head counts, head_dim and KV groups.** `asoft` is 7.3% of frontier ms (>= 5% of ms in 98 of 119 rows; work ratio 0.12-1.0x the base); it scales with n_heads and ctx fit on only two context points (64 and 128), while `akey` / `aval` scale with d_model regardless of head_dim. SIM therefore says head_dim 128 saves 28.6 ms at d512 (439.5 -> 410.9), and 26% of frontier rows use head_dim 128; n_kv_heads=1 saves only 2.2 ms yet appears in 48%. *Probe ROM:* an attention-only ROM at ctx 128 over (n_heads, n_kv_heads, head_dim) in {(8,2,64) base, (4,2,128), (16,4,64), (12,3,64), (6,2,128), (8,1,64)}, plus ctx 64 / 256 for the base, reporting aquant / akey / asoft / aval / afin. *Moves the frontier:* if head_dim 128 does not save time, about a quarter of the frontier rows lose ~6% and d_model>=768 designs with h=6 give way to h=12.
5. **Low-rank head and larger vocab.** `head_rank` appears in 69% of INT4-frontier rows (79% all-format); the head stage is calibrated only for the full 8192 x 512 head (two-point A/B fit with the body), and the factored path (rank x d then vocab x rank) plus the epilogue/argmax for it has never run. Vocab 12K / 16K (ANALYTIC-head-scaling) adds +17.2 / +34.4 ms of head GEMV and +1.11 / +2.23 MB RDRAM at INT4 with a tied head, which breaks strict RDRAM on every v3 pick (A14x is only 15 kB over at 12K) and is the biggest memory item the tokenizer comparison should price. *Probe ROM:* head-only ROM, full head at vocab {8192, 12288, 16384} x d {512, 768, 1024}, factored head at ranks {64, 128, 256, 512}, reporting head + epilogue + argmax ms and RDRAM high-water. *Moves the frontier:* the 10-17 ms head-rank saving (2-4%) and the vocab verdict in either direction.

Honourable mention (6th): **Engram compute is a flat 8.07 ms regardless of table multiplier or d_model**, and the whole unique-axis frontier is "Engram 14x on SD" (33% of INT4-frontier rows use >= 6x). The SD half is MEASURED-PHYS at H=8 on the v3 picks (ROM A, -1.5%); the compute proxy has one measured point (L110, 1x, d512). A cheap probe (Engram E2E at d 512 / 768 / 1024 x tables 1x SDRAM, 6x and 14x SD) would settle it; it moves the unique-axis frontier by at most 15 ms, so it ranks below the five above.

## Limits

- Frontier values come from a sample of the knob space (20,246 kept draws), not a search; a local optimiser around the cluster-1 designs would likely push the active-params frontier further.
- SIM is quality-blind: it prefers layers=1 and head_rank=64 because they are cheap, not because they are good. Training must decide which of cluster 1-3 are worth a GPU run; those rows are best read as "where the machine allows a model to be", not as candidate models.
- Memory accounting is the generator's (ANALYTIC deltas from the SOL5 high-water); stretch rows carry the recovery levers in the v3 note.
- INT4-eligible means no frozen-kernel label on any stage; all-format frontiers are labelled by the scenario in each row's config (`fmt:`).
