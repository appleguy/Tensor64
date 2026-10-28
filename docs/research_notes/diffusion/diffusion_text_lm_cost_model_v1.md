# Diffusion block cost model: analytic break-even screen

**Scope:** preregistered arithmetic for `diffusion-text-lm/02-cost-model`, before any slice 03 run. No Tick prediction, whole-token latency prediction, model-quality result, or deployment-fit claim is made. No hardware or model was run for this note.

## Candidate eligibility policy

`FACT`: Tensor64's root policy excludes fully resident dense models from the candidate portfolio. The diffusion route is considered only with a non-resident dense-weight schedule that uses cartridge storage and PI transfers as part of inference; resident buffers and selected components remain allowed within that architecture. Source: root [`SPEC.md`](../../../SPEC.md), owner policy committed as `14b44405`.

The streamed-weight grid below therefore prices a non-resident schedule; it is not an endorsement of a fully resident dense diffusion model. Any later comparison must use actually emitted tokens per second and report denoising passes, quality, live RDRAM high-water, and how cartridge, PI, RDRAM, CPU, and RSP work overlap. The current tile-scaled figures do not establish any of those end-to-end outcomes.

## Inputs and evidence classes

| Input | Value and source |
|---|---|
| Champion geometry | `FACT`: `d_model=512`, `5` groups × `2` layers (`10` block invocations per pass), shared FFN width `704`, `10` experts with one active width-`640` expert, and a rank-`128` separate-input `16,384`-token head. The fixed loop candidate uses shared K/V across loops. Source: [Tick multi-position preregistration](../tick_multi_position_preregister_v1.md), `Fixed candidate and evidence`; read `2026-10-27`. |
| Work per full forward pass | `ANALYTIC`: `F=29,360,128` counted RSP MACs per output-position pass at loop count one. Source derivation: `10 × 2,719,744` block MACs plus `2,162,688` head MACs in the [preregistration](../tick_multi_position_preregister_v1.md), `RSP work estimate`; excludes attention score/softmax, norms, routing CPU, sampler/remask, Engram, and all service/transfer work. |
| Streamed weight bytes | `ANALYTIC`: `W=14,795,024 B` per autoregressive output-position pass, from the plan's `256`-context streamed-head scenario. This grid combines that higher streamed-traffic case with the resident-head / double-expert-staging RDRAM scenario below as a conservative cross-scenario bound; these are not one matched layout. Source: [Lightning teacher match plan](../2026-10-27_lightning_teacher_match_plan_v1.md), champion multi-position pricing; read `2026-10-27`. This uses a uniform-weight idealization across positions; routed-expert union, regrouping, and reload behavior can make actual block traffic differ. |
| Physical tile-stage input | `PHYS`: for a `32×64` INT4 tile, `2,048` MACs per activation position and launch-to-wait cost `494.56 + 663.01×M` CP0 ticks for `M={1,2,4,8}`. The CP0 timebase is `46.875 MHz`. The screen summary reports per-position cost reductions of `21.4%`, `32.0%`, and `37.4%` at `M=2,4,8` versus `M=1`. Source: [RSP INT4 multi-position screen readout](../2026-10-27_rsp_multipos_i4_screen_readout_v1.md), screen transcription and derivation; owner-screen summary, diagnostic and not analyzer-grade; read `2026-10-27`. The interval excludes microcode load, input DMA, and output. |
| RDRAM policy and base layout | `FACT`: strict high-water policy `7,597,480 B`; physical Expansion Pak capacity `8,388,608 B`. `ANALYTIC`: proposed `256`-context champion estimate with resident rank-128 head and double expert staging is `9,551,768 B`, before diffusion's extra active-block state; not a built or measured allocation map. Source: [Lightning teacher match plan](../2026-10-27_lightning_teacher_match_plan_v1.md), champion physical accounting audit; read `2026-10-27`. |
| KV width | `ANALYTIC`: `10` block invocations × `2` K/V tensors × `128` channels × `1 B` per stored element gives `2,560 B` per active position. The one-byte KV representation is an explicit sizing assumption; confirm it against a diffusion runtime contract before implementation. |
| Scratch representation | `ANALYTIC`: a single `512`-wide hidden-state tensor uses `512`, `1,024`, or `2,048 B` per position at `8`, `16`, or `32` bits per element. Number of simultaneously live tensors and their lifetimes are unknown because no production diffusion kernel or allocation manifest exists. |

Every calculated grid row below is `ANALYTIC`. The grid uses `M,K ∈ {1,2,4,8}`. For the tile-scaled ceiling, `14,336 = F/2,048` tile-equivalents are multiplied by the observed per-tile time, divided by `M`, and multiplied by `K`. The resulting `46,875,000 / ticks-per-output` is an optimistic MAC-only tile-scaled rate. It extrapolates a small tile's fixed launch cost across the whole champion pass, although the actual model has different matrix shapes and has no calibrated `M`-position full-layer kernel.

## Break-even table

`K×W/M` is idealized streamed weight traffic per generated position; `K/M` is its ratio to one AR pass. The tile-scaled throughput column is only an optimistic compute ceiling and excludes the costs listed below.

| Block width `M` | Passes `K` | Ideal streamed bytes/output (`K×W/M`) | Weight traffic ratio (`K/M`) | Counted MACs/output (`K×F`) | Tile-scaled MAC-only ceiling (tok/s) | Extra active-block KV (B) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 14,795,024 | 1.00 | 29,360,128 | 2.825 | 2,560 |
| 1 | 2 | 29,590,048 | 2.00 | 58,720,256 | 1.412 | 2,560 |
| 1 | 4 | 59,180,096 | 4.00 | 117,440,512 | 0.706 | 2,560 |
| 1 | 8 | 118,360,192 | 8.00 | 234,881,024 | 0.353 | 2,560 |
| 2 | 1 | 7,397,512 | 0.50 | 29,360,128 | 3.592 | 5,120 |
| 2 | 2 | 14,795,024 | 1.00 | 58,720,256 | 1.796 | 5,120 |
| 2 | 4 | 29,590,048 | 2.00 | 117,440,512 | 0.898 | 5,120 |
| 2 | 8 | 59,180,096 | 4.00 | 234,881,024 | 0.449 | 5,120 |
| 4 | 1 | 3,698,756 | 0.25 | 29,360,128 | 4.157 | 10,240 |
| 4 | 2 | 7,397,512 | 0.50 | 58,720,256 | 2.078 | 10,240 |
| 4 | 4 | 14,795,024 | 1.00 | 117,440,512 | 1.039 | 10,240 |
| 4 | 8 | 29,590,048 | 2.00 | 234,881,024 | 0.520 | 10,240 |
| 8 | 1 | 1,849,378 | 0.125 | 29,360,128 | 4.511 | 20,480 |
| 8 | 2 | 3,698,756 | 0.25 | 58,720,256 | 2.256 | 20,480 |
| 8 | 4 | 7,397,512 | 0.50 | 117,440,512 | 1.128 | 20,480 |
| 8 | 8 | 14,795,024 | 1.00 | 234,881,024 | 0.564 | 20,480 |

### Region that can and cannot win

- `ANALYTIC`: under the idealized uniform-weight formula, weight traffic is lower only where `K<M` (the `M=2,K=1`; `M=4,K∈{1,2}`; and `M=8,K∈{1,2,4}` cells). `K=M` is traffic parity; `K>M` is strictly worse on bytes alone. This is the route's byte-only kill line.
- `ANALYTIC` diagnostic compute-screen boundary: in the tile screen, per-position costs at `M=2,4,8` are `910.28`, `786.65`, and `724.83` ticks against the `M=1` baseline `1,157.57` ticks. The optimistic MAC-only ceiling beats its AR baseline only below `K=1.272`, `1.472`, and `1.597` at those widths, respectively; among the listed integer pass counts this leaves only `K=1`. The tile screen is outside the measured domain of the champion's full-layer kernels, so this is a screening boundary, not a calibrated model result.
- `ANALYTIC`: the per-output work is `K×F + A_block(M,C) + S_sampler(M,K)`, where `A_block` is active-block/prefix attention work and `S_sampler` is CPU mask, remask, token-selection, and commit work. Neither addend is quantified here. Per-step weight reloads, cartridge service, PI/RSP scheduling, synchronization, and head/expert routing can also raise actual time and traffic. The shown `tok/s` figures are therefore ceilings, not performance predictions.

## RDRAM and live-state check

The champion plan's proposed resident-head / double-staging estimate of `9,551,768 B` already exceeds the strict tier by `1,954,288 B` and physical `8 MiB` by `1,163,160 B`. It is an analytical plan estimate, not an exact allocation map or live high-water measurement. It includes the prefix KV at `256` context positions. In the same plan, both `256`-context streamed-head alternatives are also over the strict tier before any diffusion KV or scratch: double expert staging is `8,461,976 B` (over by `864,496 B`) and half staging is `7,966,616 B` (over by `369,136 B`). These layout rows do not have diffusion's extra current-block state. The table's `2,560×M B` is additional active-block KV under the stated one-byte assumption; it must not be counted twice as prefix KV.

For each grid width, the cross-scenario conservative projected high-water before scratch is `9,551,768 + 2,560×M B`; strict-tier excess is `1,954,288 + 2,560×M B`. One additional live hidden tensor would add `512×M`, `1,024×M`, or `2,048×M B` for `8`-, `16`-, or `32`-bit elements. A real diffusion kernel may need multiple live tensors and more scratch. Neither the resident-head bound nor the lower streamed-head alternatives fit strict policy before diffusion state; this does not establish whether a redesigned layout can fit.

## What this screen does not claim

The physical source is a diagnostic single-tile screen, not analyzer-grade telemetry. Its interval includes launch and wait, but excludes microcode load, input DMA, and output. The tile-scaled extension is outside its measured feature domain: it is not a production `M`-position layer, does not measure per-step cartridge reloads, and does not include sampler/remask work on the CPU, attention, activation lifetimes, or queue/driver overhead. No calibrated Tick prediction or whole-token timing follows from it. The capacity estimate also lacks the exact diffusion build manifest, lifetime trace, and live high-water validation. Keep all performance and memory claims as `ANALYTIC` until those gaps are closed.
