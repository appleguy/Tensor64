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

## BD-16K denoise-and-commit screen (turn-003 addendum)

This addendum uses the recovered Pro turn-003 as a hypothesis and corrects the comparison for clean-cache finalization and actual text emitted. It is a separate candidate from the earlier champion-geometry grid above: do not combine that grid's `F=29,360,128` MAC estimate or `W=14,795,024 B` with BD-16K. No BD checkpoint, build map, complete runtime, or accepted production Q6 timing is supplied here.

### Candidate and formula inputs

| Input | Value and status |
|---|---|
| Candidate | `ANALYTIC` proposal: 8 distinct layers, `d=512`, `F=1,024`, clean prefix `P=128`, block `B=16` or `32`, rank-128 16K head; body `W_body=11,141,120 B`. Recovered Pro turn-003, “Complete BD-16K denoise-and-commit schedule”; proposal dimensions and byte count are not a checkpoint or measured package. |
| Loop semantics | `ANALYTIC` proposal: fixed B16/K4 accepts four positions per pass; adaptive B32 uses K=2…8, confidence threshold, progress fallback and forced-fill at the cap. Every denoise pass executes all B backbone positions, recomputes active KV, scores the selected positions, updates masks; one extra clean body pass creates committed KV. Recovered Pro turn-003, same section. Any terminal exception must be a separately declared policy. |
| Physical limit | `FACT`: strict RDRAM high-water `7,597,480 B`; source: slice 02 SPEC and `docs/research_notes/2026-10-27_multi_position_decode_study_v1.md`, read 2026-10-27. |
| Timing evidence | `PHYS`: 32×64 INT4 screen is a screen transcription, explicitly not analyzer-grade; its launch-to-wait interval excludes microcode load, input DMA and output. Source: `docs/research_notes/2026-10-27_rsp_multipos_i4_screen_readout_v1.md`, read 2026-10-27. It is not Q6 or full-block evidence. The recovered Pro turn says Pak timing changes earn zero speedup credit; no Pak timing adjustment is applied here. |

The proposal's all-position denoise MAC equation is `C_den(B)=B L(4d²+3dF)+2LB(P+B)d+2Bdr+BVr`, with `L=8`, `r=128`, and `V=16,384`. Its clean pass removes `B(dr+Vr)` head work, so `C_clean(B)=C_den(B)-B(dr+Vr)`. The formula/table remain `ANALYTIC`: the second `d×r` term must be mapped to an actual module in a future frozen graph; there is no model graph here to verify it. This explicit formula reproduces the proposal's B16/K4 and B32 cells.

For one complete block, counted logical MACs are `K×C_den(B)+C_clean(B)`. The table divides by `N_emit=B` only to show the full-block upper-denominator case; actual per-emitted work is the block total divided by actual `N_emit`, and grows when EOS or other policy emits fewer than B text tokens. All table values below are `ANALYTIC`, arithmetic from the proposal inputs above, not measured work or timing.

| B | K | Body PI B/output if all B emit | Body PI B/output with one pinned layer | Body byte ratio to AR | All-position head position-evals/block | int32 logit-output bytes/block | Logical MACs/emitted at N_emit=B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2 | 2,088,960 | 1,827,840 | 0.1875 | 32 | 2,097,152 | 70,975,488 |
| 16 | 4 | 3,481,600 | 3,046,400 | 0.3125 | 64 | 4,194,304 | 119,734,272 |
| 16 | 8 | 6,266,880 | 5,483,520 | 0.5625 | 128 | 8,388,608 | 217,251,840 |
| 32 | 2 | 1,044,480 | 913,920 | 0.09375 | 64 | 4,194,304 | 71,368,704 |
| 32 | 4 | 1,740,800 | 1,523,200 | 0.15625 | 128 | 8,388,608 | 120,389,632 |
| 32 | 8 | 3,133,440 | 2,741,760 | 0.28125 | 256 | 16,777,216 | 218,431,488 |

Body PI assumes `(K+1)W_body` bytes per block: K noisy body traversals plus the clean traversal. One pinned layer changes the per-pass body transfer to the proposal's `9,748,480 B`. Ratios compare body bytes only against one AR body pass per irrevocably emitted token; they omit the streamed head, embeddings, scales, alignment, metadata, rereads and all service overhead. The full PI ledger must add `K×W_head` if the head is streamed, or count its exact pinned bytes/lifetime in RDRAM. All-position int32 logit bytes are an output-traffic ceiling; never allocate the full B×V matrix by implication. The proposal's B16/K4 masked-only refinement scores 16+12+8+4=40 positions, or `655,360` logits / `2,621,440 B` int32 output per block, but still runs the backbone on all B positions each pass. Confidence normalization/reduction, mask updates and CPU selection remain additional work.

**Decision-changing byte threshold (`ANALYTIC`):** with same `W_body` for diffusion and AR, body traffic is strictly lower only when `N_emit > K+1`; it is parity at `N_emit=K+1` and worse when `N_emit<K+1`. Thus B16/K4 needs at least 6 actually emitted ordinary text tokens in that block for any body-byte advantage. Corresponding B32 minimums are 4, 6 and 10 tokens for K=2,4,8. Apply the full-byte inequality using the frozen manifest—`D_PI,diff=(K+1)W_body+K W_head+W_inputs+W_meta` versus `D_PI,AR=N_emit(W_body+W_head+W_inputs+W_meta,AR)`—before claiming a cartridge-byte win. If it fails, kill the cell on bytes alone. Passing this necessary test does not imply a time win.

### Work, transfers, memory and actual rate

For each block, the final ledger must count: all B body projections/FFN/attention for every noisy pass and the clean pass; prefix plus bidirectional active-block attention; each head projection and vocabulary tile for each actually scored position; confidence/softmax or LUT work; sampling, remasking, EOS, forced-fill, synchronization and output commitment. The proposal's reference SP weight expression is `(K+1)ceil(B/M)W_body + Σ_k ceil(m_k/M)H16`, where M is the implemented activation batch and `m_k` is the position count scored at denoise pass k. Treat this as an accounting hypothesis only: no PI reuse earns SP-DMA reuse, and attention needs separately measured query reuse. Add activation, prefix/active KV read-write, output and metadata DMA, cache writeback/invalidate, launches, waits and queue service. Count RDRAM cache effects and actual command counts; no overlap credit without a dependency trace.

Keep clean-prefix KV live; overwrite tentative active-block KV each pass; append clean KV only after finalization. Count pinned layer(s), PI ping-pong staging, all simultaneously live hidden/attention/selection tensors, tiled logits, stack/heap, overlay/code and telemetry in the exact linker map and high-water run. Recovered Pro turn-003 gives `ANALYTIC` estimates of `6,146,048 B` for B16 and `6,408,192 B` for B32 with one pinned layer; these leave `1,451,432 B` and `1,189,288 B` under strict policy before reconciling exact runtime lifetimes. These are proposal allocations, not a validated fit. Any measured/build high-water above `7,597,480 B` kills that layout.

The measured outcome is `sum(N_emit)/sum(T_decode)`, not B divided by an idealized kernel time. `N_emit` counts only finalized, non-special new response tokens actually surfaced; exclude prompt, MASK, PAD, tentative/replaced IDs and discarded suffix; report EOS separately. Time from before the first block's first PI transfer (after separately reported prefill/cold-load) through final clean pass, KV append, output commit and required DMA completion. Report first-token latency and longest output gap separately. Require ≥1.0 emitted text token/s for the product target, using the actual emission denominator. Quality remains a separate gate: K=4 or adaptive forced-fill failure cannot be rescued by speed.

### Host-only minimal falsifier before training

Freeze a candidate manifest (weights/quantization and hashes if available, layer shapes, `W_body`, `W_head`, buffer map, masks, sampler, confidence rule, EOS and terminal policy). On CPU only, replay a deterministic prompt/block panel through fixed B16/K4 and B32 K=2/4/8 traces. For adaptive traces, freeze the confidence thresholds and fallback schedule in advance; log every `m_k`, pass, accepted/replaced ID, EOS and `N_emit`. Run the integer oracle for each primitive and final clean KV/commit; compare serial and batched outputs, check canaries/overflow and assert modeled MAC/PI/SP counters against emitted event records. Track peak live allocations. Do not label host elapsed time PHYS or a physical TPS result.

Stop a cell before training if the full manifest PI inequality fails, if `N_emit≤K+1` for the body-only necessary screen, if any numerical/cache/commit check fails, or if live RDRAM exceeds strict policy. If a cell passes, that only earns a later production-shaped hardware probe after the current Q6 numerical failure is resolved and the SC64 control path is independently ready. The host harness can falsify bookkeeping, numerics and memory; it cannot establish N64 timing or model quality.

**Slice decision:** proceed with the host-only slice 03 screen for B16/K4 and B32 K=2/4/8 as an analytic/host falsifier; do not proceed to training or claim physical viability from these cells. The deciding thresholds are actual `N_emit>K+1` for body bytes, exact full-manifest bytes below the matched AR ledger, strict live high-water ≤`7,597,480 B`, and eventual measured aggregate ≥1.0 emitted text token/s. The present inputs establish none of the final timing or quality conditions.
