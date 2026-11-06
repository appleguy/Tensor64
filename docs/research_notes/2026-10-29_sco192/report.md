# SCO-193 — Mamba2 expansion-one phase-0 ledger

**UNCLEAN. HOST source inspection and CPU arithmetic; ANALYTIC deployment scenarios. No independent review.** This task uses the explicitly assigned `sco192/` directory despite its issue number. No model execution, dataset access, checkpoint loading, inference, GPU, training, teacher scoring, console, lock, host change, paid service or spend occurred. Public source was read through the web; no model or data download occurred. Lockbox material was not accessed.

**Decision: condition (c) is not established; do not reopen the GPU screen on this ledger.** At the requested context of 256 tokens, even the most favorable retained baseline proxy exceeds the one-mebibyte reserve limit by **626,584 B ANALYTIC**. An expansion-one hybrid increases the live state under separate recurrent loop histories. Replacing four of five two-block groups also exceeds the fast-bus timing budget on weight traffic alone. Missing runtime allocations and scan service costs prevent a complete timing or fit verdict. This is a failed take-forward screen under stated assumptions, **not proof that every possible Mamba2 implementation is infeasible**.

## Meaning and evidence boundary

Tensor64 is the proposed language model for a Nintendo 64 with an Expansion Pak and SummerCart64 cartridge. RDRAM is the console's main memory; cartridge SDRAM and MicroSD backing are separate. The Peripheral Interface (PI) transfers cartridge data into RDRAM. The Reality Signal Processor (RSP) operates on its separate data memory (DMEM). A mixture of experts (MoE) activates selected expert networks; Engram is the hashed text-memory component. A multiply-accumulate is abbreviated MAC. INT4/INT8/INT16 specify integer precision; FP16/FP32 specify floating-point precision. MiB and KiB are binary units; MB/s here is decimal.

Every computed byte, operation count, margin and converted second below is **ANALYTIC**, including values derived from physical inputs. **PHYS** means an existing console observation, **HOST** means retained exporter/oracle results or source inspection, and **SIM** would mean a simulator run; no simulator was run. Identifiers, dates and source revisions are not measurement claims.

The real strict-tier ledger does **not** contain a complete allocator map for Arch A. Its exact-boundary rows are artificial fixtures; they must not be mistaken for candidate builds. It contains retained host exporter blobs, incomplete resident inventories, and a physical A2 stand-in plus analytical adjustments. I reproduced its scenario rows exactly in memory, using its existing Python functions and current config. The current result is `CONFIG_FIELDS_MATCH_PIN_NOT_RUNTIME`.

The candidate [config](/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json:1) is SHA-256 `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`. It has five groups, two physical blocks/group and two tied loops: **ten unique mixers and twenty logical applications**, not five unique mixers. `kv_share_loops=true` reuses the attention keys and values between loops. The draft maximum context is 512; the task's target is 256. The 1,024-token rows are hypothetical architecture extensions.

Primary table interpretation: replacing one of five positions replaces **both physical mixers in that group**. One/two/four groups therefore replace two/four/eight unique blocks. The JSON also includes the alternative literal interpretation of replacing only one/two/four individual blocks; it does not reverse the reserve-screen outcome. No candidate is silently changed into a dense network. Shared feed-forward networks, selected experts, routing, Engram, head, cartridge/RDRAM/DMEM deployment are retained.

The [SCO-133 report](/Volumes/NVM/Paperclip/workspaces/tensor64/sco133/report.md:11) and [SCO-157 audit](/Volumes/NVM/Paperclip/workspaces/tensor64/sco157_audit/report.md:9) correct the old Engram interpretation: non-null `engram_v2` enables version two; `use_engram=false` disables only the legacy implementation. The exporter retained **491,693,408 B HOST** in 103 tensor blobs. Another 36 learned tensors / 74,240 parameters lack deployed serialization. This is neither an approximately 90-million-total-parameter artifact nor a complete executable image.

## Mixer geometry, packing and state

The shape equations follow official [Mamba2 v2.2.2, constructor and step](https://github.com/state-spaces/mamba/blob/v2.2.2/mamba_ssm/modules/mamba2.py). This is source-derived geometry, not a transferred model result. Width is 512, state width N=64, head width P=64, one B/C group and convolution width four. Expansion e=1 has eight heads; e=2 has sixteen. e=2 cannot retain eight heads *and* head width 64 at this model width.

| ANALYTIC per unique mixer / per independent temporal history | Attention GQA2 | Mamba2 e=1 | Mamba2 e=2 |
|---|---:|---:|---:|
| Linear projection parameters/MACs per full invocation | 655,360 | 856,064 | 1,646,592 |
| Raw INT4 payload, including convolution where applicable B | 327,680 | 429,312 | 825,600 |
| Packed linear weights and FP16 tile scales B | 330,240 | 431,376 | 829,728 |
| Proposed convolution taps plus per-channel FP16 scales B | — | 2,560 | 4,608 |
| Proposed convolution bias, gated norm, A/dt/D scalars B | baseline small tensors unresolved | 2,400 | 4,544 |
| Planned mixer backing/staging charge B | 330,240 | 436,336 | 838,880 |
| INT16 recurrent state B | — | 65,536 | 131,072 |
| INT16 convolution ring B | — | 5,120 | 9,216 |
| Raw recurrent state + ring B | — | 70,656 | 140,288 |
| Proposed FP32 state-scale metadata B | KV scales included below | 2,592 | 4,672 |
| Planned temporal history B | 272 × context | 73,248 | 144,960 |

Linear INT4 packing uses the baseline convention: parameter_count/2 plus one FP16 scale per 512 parameters (8×64 tiles). Both new matrices are tile-divisible. The new convolution format uses four INT4 taps plus one FP16 scale per channel, with separate 16-byte-aligned charges. Convolution bias and gated norm assume FP16, A/dt-bias/D FP32, no linear biases and headwise D. State scales assume one FP32 value/head for recurrence and one/channel for the convolution ring. These are explicit proposed formats, **not exporter output or an implemented asset interface**. Container headers, model-specific scratch and alignment beyond these charges remain unknown.

The approximately 70-KiB premise is the raw **70,656 B = 69 KiB ANALYTIC** recurrent-plus-ring history, not a whole-model memory saving. The baseline already stores INT8 K/V plus FP32 scales at **272 B/context-position/unique block ANALYTIC**. At context 256 this is 69,632 B/block, shared across the tied loops. Two independent recurrent loop histories require 146,496 B/replaced block under the proposed format. Thus a replaced block adds **76,864 B ANALYTIC** at context 256. Tying the two recurrent histories would define a different recurrence and needs its own numerical/quality contract; it cannot be assumed equivalent to sharing static weights or cached attention K/V. The independent-history crossover is about 539 context positions with the assumed scale format. INT32-state alternative bytes are included in the JSON; this does not solve the reserve deficit.

## Resident and transfer ledger

The physical-capacity policy is **8,388,608 B ANALYTIC**, strict-tier high-water **7,597,480 B ANALYTIC**, and the task's stricter one-MiB-reserve limit is **7,340,032 B ANALYTIC**. The usual strict budget leaves only 791,128 B to physical capacity, so merely passing strict would not satisfy this task's reserve.

The best retained proxy uses streamed head and one expert staging slab. Its context-256 value is **7,966,616 B ANALYTIC**, from `strict_rdram_candidates.json` and the SCO-133 correction. It is an A2 stand-in with additions, not a new measured Arch-A peak. The original equation is `7,924,104 + 189,440 + 272 + 348,160 − 495,360`; only the first term is a historical **PHYS** aggregate for the other workload. Its Engram allowance is not the actual exported projection placement.

For context T and b replaced physical blocks, with s bytes per recurrent history:

`state = (10−b) × 272 × T + 2 × b × s`

`optimistic_proxy = 7,966,616 + 10 × 272 × (T−256) + state − 10 × 272 × T`

`planned_proxy = optimistic_proxy + 3 × max(0, new_mixer_bytes−330,240)`

Three max-sized core slabs follow the current partial inventory's provisioning model. Their exact lifetimes are unknown. The JSON preserves the optimistic zero-growth proxy, so this choice cannot create the failure by itself. **Every primary and literal-block arm exceeds the reserve limit even with zero staging growth.** This is conditional rejection against this proxy, not a proven lower bound on all possible deployments.

The partial resident column separately totals three core slabs, two expert slabs, resident head, temporal state and exported Engram projections, exactly reproducing the baseline **5,666,432 B ANALYTIC** inventory. It uses a different head/buffer policy from the best proxy; it is an incomplete inventory, not a peak. **Do not add it to the aggregate proxy.** Unknown baseline code/data/BSS, heap/stack, tokenizer/display/telemetry, metadata, input/head/SD staging and temporary live tensors prevent an exact resident total. New scan scratch is also unknown. The JSON supplies all four original resident/streamed-head and single/double-expert policy scenarios.

Weight traffic starts at **14,795,024 B/token ANALYTIC**: core 8,751,360 + selected experts 4,953,600 + rank-128 head 1,089,792 + input row 272. Each selected block/expert is assumed loaded once and reused within both loops; real reloads are not verified. New weight traffic adds b times the mixer-byte difference. The JSON also shows resident-head traffic and the more expensive no-loop-reuse sensitivity.

Engram keeps the retained **427,824,992 B HOST** table payload separate from the **433,698,816 B ANALYTIC** sector-padded/prefixed MicroSD proposal. Useful requested rows are 272 B/token, with eight distinct-sector requests of 4,096 B/token assumed. Sector bytes are not equivalent to PI weight bytes. SD-path staging/transfer costs remain unpriced. Conditional cartridge row-layout payload starts at **64,246,272 B ANALYTIC** and increases by the mixer weight difference; complete mapping/container overhead and loadability are unresolved. The cartridge's PI-addressable window must not be conflated with a large SD-backed image.

| ANALYTIC arm | Context | KV + recurrent/ring/scales B | Partial resident B | Proxy peak B | Margin to 1 MiB reserve B | PI weight B/token |
|---|---:|---:|---:|---:|---:|---:|
| Arch A | 256 | 696,320 | 5,666,432 | 7,966,616 | -626,584 | 14,795,024 |
| Arch A | 512 | 1,392,640 | 6,362,752 | 8,662,936 | -1,322,904 | 14,795,024 |
| Arch A | 1024 | 2,785,280 | 7,755,392 | 10,055,576 | -2,715,544 | 14,795,024 |
| e1: replace 1/5 two-block groups | 256 | 850,048 | 6,138,448 | 8,438,632 | -1,098,600 | 15,007,216 |
| e1: replace 1/5 two-block groups | 512 | 1,407,104 | 6,695,504 | 8,995,688 | -1,655,656 | 15,007,216 |
| e1: replace 1/5 two-block groups | 1024 | 2,521,216 | 7,809,616 | 10,109,800 | -2,769,768 | 15,007,216 |
| e1: replace 2/5 two-block groups | 256 | 1,003,776 | 6,292,176 | 8,592,360 | -1,252,328 | 15,219,408 |
| e1: replace 2/5 two-block groups | 512 | 1,421,568 | 6,709,968 | 9,010,152 | -1,670,120 | 15,219,408 |
| e1: replace 2/5 two-block groups | 1024 | 2,257,152 | 7,545,552 | 9,845,736 | -2,505,704 | 15,219,408 |
| e1: replace 4/5 two-block groups | 256 | 1,311,232 | 6,599,632 | 8,899,816 | -1,559,784 | 15,643,792 |
| e1: replace 4/5 two-block groups | 512 | 1,450,496 | 6,738,896 | 9,039,080 | -1,699,048 | 15,643,792 |
| e1: replace 4/5 two-block groups | 1024 | 1,729,024 | 7,017,424 | 9,317,608 | -1,977,576 | 15,643,792 |
| e2: replace 1/5 two-block groups | 256 | 1,136,896 | 7,632,928 | 9,933,112 | -2,593,080 | 15,812,304 |
| e2: replace 1/5 two-block groups | 512 | 1,693,952 | 8,189,984 | 10,490,168 | -3,150,136 | 15,812,304 |
| e2: replace 1/5 two-block groups | 1024 | 2,808,064 | 9,304,096 | 11,604,280 | -4,264,248 | 15,812,304 |
| e2: replace 2/5 two-block groups | 256 | 1,577,472 | 8,073,504 | 10,373,688 | -3,033,656 | 16,829,584 |
| e2: replace 2/5 two-block groups | 512 | 1,995,264 | 8,491,296 | 10,791,480 | -3,451,448 | 16,829,584 |
| e2: replace 2/5 two-block groups | 1024 | 2,830,848 | 9,326,880 | 11,627,064 | -4,287,032 | 16,829,584 |
| e2: replace 4/5 two-block groups | 256 | 2,458,624 | 8,954,656 | 11,254,840 | -3,914,808 | 18,864,144 |
| e2: replace 4/5 two-block groups | 512 | 2,597,888 | 9,093,920 | 11,394,104 | -4,054,072 | 18,864,144 |
| e2: replace 4/5 two-block groups | 1024 | 2,876,416 | 9,372,448 | 11,672,632 | -4,332,600 | 18,864,144 |

| ANALYTIC ctx256 arm | Stock PI s | Production PI s | Fast PI s | Q6 matrix proxy s | Ideal PI/matrix overlap proxy s | Serial PI + matrix proxy s |
|---|---:|---:|---:|---:|---:|---:|
| Arch A | 2.807405 | 0.999664 | 0.760279 | 0.905845 | 0.905845 | 1.666124 |
| e1: replace 1/5 two-block groups | 2.847669 | 1.014001 | 0.771183 | 0.923143 | 0.923143 | 1.694325 |
| e1: replace 2/5 two-block groups | 2.887933 | 1.028338 | 0.782087 | 0.940440 | 0.940440 | 1.722527 |
| e1: replace 4/5 two-block groups | 2.968461 | 1.057013 | 0.803895 | 0.975034 | 0.975034 | 1.778929 |
| e2: replace 1/5 two-block groups | 3.000437 | 1.068399 | 0.812554 | 0.974502 | 0.974502 | 1.787056 |
| e2: replace 2/5 two-block groups | 3.193469 | 1.137134 | 0.864830 | 1.043159 | 1.043159 | 1.907989 |
| e2: replace 4/5 two-block groups | 3.579534 | 1.274604 | 0.969380 | 1.180473 | 1.180473 | 2.149853 |

## Time terms and provenance

PI tuples below are `(LAT, PWD, PGS, RLS)` for domain one. Rates depend on transaction size, placement and contention. No timing setting was applied by this task.

| Existing PHYS input | Exact setting and local primary locator | ANALYTIC scenario rate used |
|---|---|---:|
| Stock: 262,144 B in 2,332,968–2,332,987 Count ticks; seven repetitions/selector | `(64,18,7,3)`; [stock baseline](/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-29_rdram_stock_baseline_v1.md:25), ROM `b1c20ab791c5e3e53c7ebd4cf50c4cb62b0466dde650084cf910b16d80503993` | 5.27 MB/s (rounded from nominal 5.267) |
| Geometry PI-only control: 830,852 Count ticks/256-KiB transfer, nominal 14.790 MB/s | `(5,5,15,1)`; [geometry note](/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-29_rdram_geometry_expansion_v1.md:24), ROM `d4466ae11709c3b17731a210e41e988171606614c91ccaac145f29dd9b99fd49`; [executable setting](/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/rdram_geometry_probe/main.c:220) | 14.8 MB/s |
| Fast: about 19.46 MB/s on 64-KiB unloaded transfers, soak with zero observed errors | `(5,4,15,0)`; [fast soak Parts 1–4](/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_fast_pi_soak_v1.md:1), build `pi-dom1-soak-v1`, cart `SC64A9NQ69` | 19.46 MB/s |

The geometry note says no timing writes and cites boot readback `(64,18,7,3)`. Its executable `pi_set_production()` writes `(5,5,15,1)` for timed PI and restores boot afterwards. The [SCO-157 audit](/Volumes/NVM/Paperclip/workspaces/tensor64/sco157_audit/report.md:9) records this contradiction. **Timed source setting takes precedence over boot metadata.** The three rates are not interchangeable calibrations of a candidate schedule. Fast PI remains an **owner/hardware production item**: one cart/console, first-run-after-power-cycle evidence, no multi-hour/thermal/other-unit certification, no general fast-write qualification, restore production timing before USB/SD/control access. Under SP-DMA contention the soak records about 18.587 MB/s, not the unloaded 19.46 scenario.

Q6 is the production-INT4 probe's identifier, **not a claim of six-bit weights**. The [current Q6 result](/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/rsp_multipos_i4_probe/RESULT.md:27) reports schedule A, one position, **12,474 raw Count ticks PHYS** for a 32×512 tile on the first confirmation boot. ROM `f901620c754bfc8bdd55a29bc746e0eae6c45c43aef50dbdd9bb4ae5598a8cdc`, private raw digest `b2a0ce642bc832977b6e85cfb75cba9ca1bbe349ee9241faf821eb710cd6c200`. This task read the published aggregate, not private raw captures. Nominal **46.875 MHz ANALYTIC conversion, uncalibrated** gives 0.000266112 seconds/tile and 61.568 million useful MAC/s. It is a diagnostic, not a registered/calibrated complete-token service model.

One sentence in RESULT says input/output transfers are excluded; `main_q6.c:236–245` and its candidate contract show timed submission through wait, including final output-plane DMA. The executable boundary and SCO-157 correction take precedence. Fixture/cache preparation and host upload/readback are outside. Consequently this proxy is **not** a pure arithmetic instruction-rate measurement, and scaling it by useful MACs transfers queue/DMA overhead too. Do not add those same Q6 transfer windows again.

The matrix proxy is `matrix_MACs × 12,474 / (46,875,000 × 16,384)`. Baseline matrix work is **55,771,136 MAC/token ANALYTIC**: 11,796,480 attention projections with second-loop K/V reuse; 21,626,880 shared feed-forward; 19,660,800 selected experts; 2,162,688 head; 524,288 Engram projections. Each replaced block substitutes two Mamba2 projections for its first-loop full and second-loop Q/O attention projections. Scalar/norm/gate/router work is additional and unknown. Shape/precision differences make this MAC-proportional transfer unvalidated.

The time table's ideal-overlap column is `max(PI, matrix_proxy)`, and the serial column is `PI + matrix_proxy`. Neither is a validated bound on physical token time: contention, dependencies and changed tile shapes can alter both. Complete token time is deliberately `null` in the ledger, rather than a fabricated sum with zero scan cost. The matrix proxy alone exceeds the task's 0.8-second limit by 0.106–0.380 seconds across the primary arms. This is a reason the cheap preflight cannot pass, not a measured throughput failure.

Context-dependent QK/AV costs are separately enumerated as `(10−b) × 2 loops × 2 × T × 512 MAC/token ANALYTIC`. At context 256 these range from 5,242,880 MAC for Arch A to 1,048,576 MAC for the four-group hybrid. An optional Q6 MAC-rate transfer is stored separately; it is **not a measured attention-kernel time**. The main matrix proxy excludes it. Scan, convolution, nonlinearities, state movement outside any measured window, CPU work, Engram SD service, cache maintenance and unbound synchronization remain unknown. These omissions cannot be called a timing pass.

## Scan cost and the contradictory kernel premise

For one e=1 recurrent invocation, core state-update/readout work is **98,816 multiplications and 65,024 additions ANALYTIC**, including 512 dt×x multiplies. Skip D×x adds another 512 multiplies and 512 additions; decay discretization adds eight multiplies, eight dt-bias additions, eight softplus and eight exp evaluations. Four-tap convolution adds 2,560 MAC. Gate/normalization/nonlinear costs are additional. e=2 core counts are 197,632 multiplications and 130,048 additions, with doubled inner-width skip work and sixteen decay heads. These are operation counts, not RSP instructions or Q6-equivalent timings.

Each e=1 invocation also requires at least **131,072 B ANALYTIC** recurrent state read/write; e=2 requires 262,144 B. Ring and metadata traffic are extra. One/two/four replaced groups have four/eight/sixteen invocations per token. These bytes are RDRAM/SP state traffic, **not cartridge weight PI traffic**.

The task's literal request to say no RSP scan kernel exists is contradicted by [existing `rsp_mamba_scan.S`](/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/rsp/rsp_mamba_scan.S:1): an experimental row-of-64, INT16 update/C-dot overlay for the older 768-row geometry exists. Its host oracle also exists. **No validated, integrated e=1 hybrid scan kernel or measured physical scan service time is established by the inspected evidence.** Q6's matrix tile cannot price recurrent update, reduction, rounding, saturation, nonlinearities or scan state DMA. No RSP scan was executed here. The existing source is a starting artifact, not evidence that the new path already works or is fast.

The [local trained-checkpoint oracle note](/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md:48) reports **HOST** INT16 scan-output relative-RMS errors of median 0.19%, p99 2.0%, max 9.7%; 5.2% of head-windows exceed 1%. INT8's median is about 42% and cannot be used as free memory relief. These are four 256-token windows of local repository documents on `AntonV/mamba2-130m-hf`, a public conversion with 24 layers, 24 heads × 64 and N=128. Oracle-calibrated per-head ranges are a best case. They are not e=1/N=64/MoE/Engram results, and scan-output error is not language-model negative log-likelihood. The saved result pins its oracle script digest but **does not record an exact checkpoint revision/weight hash**; this lineage gap is explicit, not filled by inference. A future candidate needs saturation stress and matched FP32 versus deployed-state quality checks. Widening state would increase the byte deficit.

## Take-forward conditions, margins and sensitivities

The Lead defined these three triggers as **alternatives**; the reserve and timing parts within (c) are conjunctive. Unknown is not pass.

| Lead condition | Present disposition | Margin / evidence limit | Single assumption most sensitive to |
|---|---|---|---|
| (a) Attention/KV or the 256-token context binds quality/memory on the knowledge-distillation student pair | **NOT ESTABLISHED**; no new student quality result inspected here | Quality margin unknown; the existing memory proxy is over reserve, but does not attribute the bottleneck to attention alone | A controlled student ablation actually identifying attention/context as the binding limit |
| (b) Product context target moves to at least 1,024 | **NOT MET by this assignment** | ANALYTIC gap from requested 256 target is 768 tokens; even the pinned draft maximum 512 is 512 short | Owner's product-context requirement |
| (c) e=1 hybrid fits with at least one MiB reserve and complete token cost at most 0.8 seconds at fast PI | **FAIL TO ESTABLISH; screen stays parked** | At ctx256, planned one/two/four-group reserve deficits are ANALYTIC 1,098,600 / 1,252,328 / 1,559,784 B. Zero-growth deficits remain 780,312 / 934,040 / 1,241,496 B. Fast PI-only headroom is ANALYTIC +0.028817 / +0.017913 / −0.003895 seconds; full token cost is unknown. Matrix proxy exceeds budget in all three. | Whether an exact candidate lifetime/map materially lowers the inherited A2 proxy |

Within (c), the byte gate is the decisive present rejection. The timing screen independently cannot pass: even the optimistic PI-only headroom is tiny, the operation-transferred matrix estimate exceeds the budget, and scan service is unmeasured. Its largest timing sensitivity is the unvalidated transfer of Q6's tiny diagnostic window to full candidate matrix work. For the four-group e=1 arm, fast PI alone exceeds the byte/time envelope by **75,792 B/token / 0.003895 seconds ANALYTIC**. e=2 has more weight traffic and substantially larger state/slab charges; it does not fix this screen.

## What would change the decision

A revised **CPU-only runtime/lifetime ledger**, bound to the exact sparse-MoE/Engram candidate, is the cheapest discriminator. Eliminating the prefetched core slab was the prior proposed lever. Under the present e=1 max-slab accounting, removing one enlarged **981,232 B ANALYTIC** slab reduces the one/two/four-group peaks to 7,457,400 / 7,611,128 / 7,918,584 B. They still exceed the reserve limit by **117,368 / 271,096 / 578,552 B ANALYTIC**, before any uncounted allocations. This is a conditional schedule change, not verified memory relief, and may lose PI/RSP overlap.

The decision could change with a complete source-to-asset-to-live-allocation binding that closes those residual bytes, plus a justified matrix/scan/synchronization/SD schedule whose complete-token budget is within the threshold. Useful unmeasured possibilities include more economical staging, fewer redundant loads, a specifically designed recurrent kernel, or a revised context requirement. They require evidence, not arithmetic removal of MoE, Engram, runtime overhead or reserve. A loop-shared recurrent state is a new architecture treatment; it is not an allocator optimization.

Because (c) does not pass, **no GPU screen is proposed for launch or queued and no GPU admission is requested**. The task's conditional four-GPU-hour screen deliverable is not activated. Any later screen would need a new scoped assignment, public FineWeb-Edu data only, no teacher, equal stored-byte control against the same Arch A trunk, a frozen metric/stop rule, and fresh resource admission. This report changes no training authority.

## Reproduction, lineage and wiki handoff

Run only:

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python /Volumes/NVM/Paperclip/workspaces/tensor64/sco192/cost_model.py
```

The calculator imports the existing strict ledger without running its CLI, checks its reproduced scenarios against the saved output, verifies the active Engram/config pin, checks retained exporter sums, preserves all original policy variants, and checks the reserve/timing-screen arithmetic. It writes only `sco192/cost_ledger.json`, `ledger.csv`, and `tables.md`. The ledger pins inspected inputs by absolute path, exact-file SHA-256 and byte size, and records observed Git HEADs. Shared dirty files are not treated as immutable through HEAD alone. These are meaningful accounting checks, not numerical inference or kernel tests. `verification.json` records the final checks; `SHA256SUMS` and the commit receipt identify the delivered files.

Manual skill loads, read in full: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research` (catalog and canonical-source copy), `n64-reference`, `n64-corpus-retrieval`, `tensor64-codesign`, `t64-ml-research`, `t64-training-knowledge`, `n64-rdram-floorplan-codesign`, `n64-pi-dma-analysis`, `n64-rsp-and-sp-dma`, `tensor64-evidence`, `codesign-provenance`, `physical-evidence`, `z-agent-tensor64-hil`, and the legacy `tensor64-branch-workflow` reference. `manual_skills.json` records exact paths/hashes. Current workspace/task main-only and write-scope instructions take precedence over that legacy isolated-branch workflow. Console-loop, ROM build, firmware, expansion-board design, data acquisition and unrelated graphics/audio skills were skipped because no such action was in scope. All selected skill paths were readable. The manual-loading workaround remains active; no all-package launch proof is claimed.

**Plain-language summary for the Wiki Maintainer:** The smaller Mamba2 mixer does not reopen the training experiment on current evidence. The existing memory proxy is already too large to leave the required reserve, and separate recurrent histories across reused layers add memory at the current short context. The larger hybrid also uses too many cartridge-transfer bytes for the proposed timing budget. A scan implementation source exists, but its real hybrid cost and trained precision remain unresolved. File under the Tensor64 architecture/memory research section, with pointers to this report, `cost_ledger.json`, the SCO-133 baseline and SCO-157 corrections. No useful-model quality, physical speed, exact fit, clean data or independent review is claimed.

Residual list: UNCLEAN/no leakage certification; no candidate runtime/map/peak trace; missing baseline tensor serialization; assumed mixer/state packing; unknown headers/scratch/placement/SD scheduling; A2-to-Arch-A proxy transfer; uncalibrated Count; unvalidated Q6 shape transfer; no measured e=1 scan service; oracle checkpoint lineage gap; no trained e=1 hybrid evaluation; no independent review. Findings concern the Tensor64 model, so this task leaves the general N64 corpus unchanged and supplies this filing summary rather than editing the Wiki Maintainer's paths.
