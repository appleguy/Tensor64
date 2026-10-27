# Independent cost-model review

Reviewed: 2026-10-27

Target: `docs/research_notes/diffusion/diffusion_text_lm_cost_model_v1.md` at `db01ceedc3d3063457a43e0abb387becb63839b3`, against `missions/diffusion-text-lm/slices/02-cost-model/SPEC.md`.

## Re-derived cells

Inputs are the 10-block geometry and work terms in `docs/research_notes/tick_multi_position_preregister_v1.md` (§§ Fixed candidate and evidence; Pre-registered one-factor loop comparison), `W = 14,795,024 B` in the streamed-head scenario from `docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md` (§6c), and the tile equation and Count rate in `docs/research_notes/2026-10-27_rsp_multipos_i4_screen_readout_v1.md` (§§ Screen, transcribed; Derived). The tile note labels this as a PHYS screen summary from an owner photo, not analyzer-grade telemetry; the whole-model extension remains ANALYTIC.

The work count is `F = 10 × 2,719,744 + 2,162,688 = 29,360,128 MACs`; therefore `F / 2,048 = 14,336` tile-equivalents. For block width `M` and passes `K`, I recomputed:

```text
tile_ticks(M) = 494.56 + 663.01 × M
total_ticks   = 14,336 × K × tile_ticks(M)
ceiling       = M × 46,875,000 / total_ticks
bytes/output  = K × 14,795,024 / M
traffic ratio = K / M
```

| M | K | Tile ticks used | Total tile-scaled ticks | Bytes/output | Ratio | Re-derived ceiling | Note |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1,157.57 | 16,594,923.52 | 14,795,024 | 1.00 | 2.8247 tok/s | AGREE: 2.825 |
| 4 | 2 | 3,146.60 | 90,219,315.20 | 7,397,512 | 0.50 | 2.0783 tok/s | AGREE: 2.078 |
| 8 | 4 | 5,798.64 | 332,517,212.16 | 7,397,512 | 0.50 | 1.1278 tok/s | AGREE: 1.128 |

The `M=4` equation gives 3,146.60 ticks while the screen's rounded median is 3,146.59; this 0.01-tick display-rounding difference does not change any reported cell. The byte and ratio values agree exactly with `K×W/M` and `K/M`.

## Findings and rulings

**HIGH — Incorrect compute-win region (`diffusion_text_lm_cost_model_v1.md:45`).** The sentence says the tile-scaled ceiling exceeds the autoregressive baseline at some `K=M` cells. The table's own baseline is `M=1,K=1 = 2.825 tok/s`; its equal-pass cells are `M=2,K=2 = 1.796`, `M=4,K=4 = 1.039`, and `M=8,K=8 = 0.564 tok/s`, all below baseline. From the screen's per-position costs, the optimistic compute break-even pass counts are `1,157.57/910.28 = 1.272` at M=2, `1,157.57/786.65 = 1.472` at M=4, and `1,157.57/724.83 = 1.597` at M=8. Thus, among the listed integer K values, the ceiling beats AR only at K=1 for M=2, 4, and 8; it does not beat AR at K=M. Correct this bullet and state the compute-screen boundary separately from the byte-only kill line. This is an ANALYTIC conclusion from the diagnostic tile screen, not a production-kernel result.

**MEDIUM — RDRAM and streamed-byte inputs name different head scenarios (`diffusion_text_lm_cost_model_v1.md:11, 13, 50–52`).** The base `9,551,768 B` estimate is the plan's 256-context, resident rank-128 head, double expert-staging row (`2026-10-27_lightning_teacher_match_plan_v1.md:60–74`), while `W=14,795,024 B` is its streamed-head traffic figure; the plan separately gives `13,705,232 B` for resident-head PI bytes. The cost note does disclose each input's scenario, but then combines them in a single grid and calls the high-water estimate the champion estimate. The resident row is `1,089,792 B` larger than the 256-context streamed/double row. Make explicit that this is a conservative cross-scenario bound, or use a matching row from the plan. The strict-fit conclusion remains AGREE: even the plan's 256-context streamed-head rows are above the `7,597,480 B` strict tier before adding diffusion KV or scratch.

**RDRAM arithmetic — AGREE for the stated resident-head baseline.** `9,551,768 − 7,597,480 = 1,954,288 B` over strict; `9,551,768 − 8,388,608 = 1,163,160 B` over physical capacity. Active-block KV is `10 × 2 × 128 × 1 = 2,560 B` per position, so each listed width adds `2,560×M B`. The baseline already exceeds strict, hence none of the grid cells fits the stated estimate under strict policy, before scratch. This is an ANALYTIC plan estimate, not a built allocation map or live high-water measurement.

**Kill-line wording.** The byte-only line is correct as written: `K>M` is strictly worse on idealized streamed bytes, `K=M` is parity, and `K<M` saves bytes. Add the separate optimistic compute-screen boundary above; do not conflate it with a measured route verdict, since the tile-to-layer extrapolation is outside the measured feature domain and omits attention, sampler/remask, reload, and scheduling costs.

## Evidence limits

No hardware, Tick, model, or build was run for this review. The tile timings are the cited PHYS screen summary; all whole-model rate, traffic, and memory arithmetic here is ANALYTIC. The exact note and slice contract were inspected; source line references above refer to the cited committed note and plan.
