# Tensor64 job C: SDRAM + PI + CPU + RSP co-use, phase 1

**State:** Phase 1 scratch deliverable. **STATUS: CONTINUE** (phase 2 requires explicit owner follow-up and graphics branch retirement). All writes are under this scratch directory. No canonical changes, worktree, ROM build, console run, or push.

## Source and provenance

- Repo: `/Volumes/NVM/AI Coding Projects/Tensor64`; simulator hashes, source revisions, and machine-readable rows: `candidate_sim.json`.
- A2 patch base: exact origin/main SHA in `patch_manifest.json`. It is distinct from the simulator snapshot because origin/main advanced while this read-only study ran. The patch was generated with `git show <base>:path` and applies to scratch copies, never to canonical.
- Physical CDB3 real-Engram strict captures: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures_sol11_g5l2/20261021-131408_s1_real_g5l2/strict.json`, `20261021-132451_s2_real_g5l2/strict.json`. Both strict PASS. Full SHA-256 and per-engine `trace.engines` in `physical_utilization.json`. The capture directory has **two**, not three, real-g5 sessions.
- SIM: `codesign/tools/x5v6_phase_model_v3.py` + `cdb3_moe_predict_v1.py`, calibrated with measured v4 and held-out x5 v6 console values. **Known model defect:** SOL10 g4 RSP callback phase; never extrapolate its scheduled-SD wall time to g5 as validated.
- Hardware behavioral sources: `docs/research_notes/2026-10-21_x5v6_physical_results_v1.md`, `2026-10-21_moe_stream_physical_results_v1.md`, `2026-10-22_sol10_sd_sched_physical_results_v1.md`, `2026-10-21_cdb3_rdram_map_v1.md`, `2026-10-21_cdb3_moe_sim_check_v1.md`, `2026-10-21_a2_cdb3moe_streaming_rom_spec_v1.md`. Original document notes distinguish MEASURED-PHYS and ANALYTIC.

## Physical utilization ledger, CDB3 (MEASURED-PHYS)

These values come from two strict four-token windows; each interval is divided by four to express milliseconds per token. Percentages are per-engine busy / observed window, **not additive**. The PI trace includes only 38 loads in the four-token window, so the window average of 886.3 ms is below the steady-state analytical 10 x 93.40 = 934.0 ms PI/token floor.

| Engine | Busy ms/token (s1 / s2) | Busy % of trace (s1 / s2) | Idle opportunity |
|---|---:|---:|---|
| PI | 886.323 / 886.297 | 93.47 / 93.47 | ~6.53% of observed window |
| CPU | 357.657 / 357.621 | 37.72 / 37.71 | ~62.3%; trace excludes meaning of blocked intervals |
| RSP | 471.700 / 471.675 | 49.74 / 49.74 | ~50.3%; scheduling and SP DMA limit usable portion |
| SD | 6.736 / 6.739 | 0.71 / 0.71 | ~99.3% *of token*, but cannot run independently during cart SDRAM PI DMA |
| ISR | 0.303 / 0.252 | ~0.03 | Not an architecture compute lane |

**RDRAM:** CDB3 real-Engram model+runtime high-water 8,117,872 B **MEASURED-PHYS**, +520,392 B above strict 7,597,480 B, 239,356 B below 8,357,228 B stretch tier. This includes the single 256x240x16 framebuffer, two measurement buffers, and trace ring. The earlier A2 model-relevant 7,686,224 B value omits live allocations and cannot be used as the total runtime high-water.

**SC64 SDRAM:** dense ROM 16,547,840 B **ANALYTIC from verified build**. A2 top-1 63,600,640 B and top-2 63,651,840 B are **ANALYTIC frozen-spec values**, not A2 built images. The currently drafted aligned-F640 packer gives 495,360 B per expert record. This differs from the 522,240 B cited in some capacity prose: **check actual ROM image, packer offsets and reference arithmetic before making a capacity claim**. No A2 image was built.

**SD:** eight 512 B sector reads = 4,096 B/token **ANALYTIC**. 6.8-6.9 ms/job on physical SOL10; 427,819,008 B Engram table on SD, separate from 64 MiB cartridge SDRAM. The observed real-g5 SD busy is 6.74 ms/token. SD->BRAM lookahead slowed 8 MB weight loads by ~1.83x in the physical test; use an idle PI gap, never overlap a weight DMA.

## Candidate rows (ANALYTIC params/bytes; SIM timing)

All timing points below are **SIM** for the SD hold schedule; the current real-CDB3 **MEASURED-PHYS** reference is 950.99 ms/token, not the SIM 953.957. A2 SIM bands are parameter bands for H-CALLS/H-ROUTER, **not full held-out confidence intervals**. CPU/RSP-exclusive work for new candidates is a **SIM gap**: the simulator's `cpu_pass` includes RSP waiting, and cannot be called CPU busy time. Available CPU/RSP baseline is the physical ledger above. PI values are SIM steady-state busy floor; SD ~6.8-6.9 ms physical proxy, not candidate-validated.

| Candidate | Total / active params | Cart ROM B | RDRAM B | PI ms SIM | CPU/RSP ms | SD B/token | SIM ms/token (band) |
|---|---:|---:|---:|---:|---|---:|---:|
| CDB3 dense real Engram | 31.39M / 31.39M | 16,547,840 | 8,117,872 PHYS | 933.98 | 357.6/471.7 PHYS baseline | 4,096 | 953.96 |
| **A2 S704 + 1-of-10 F640, CPU FP32 router** | **119.92M / 31.44M** | **63,600,640†** | **8,323,056‡** | 934.68 | SIM gap; CPU router +11.9 ms/token ANALYTIC | 4,096 | **958.90 [957.02,962.61]** |
| A2, synthetic hashed route | 119.87M / 31.39M | 63,600,640† | 8,118,256‡ | 934.68 | SIM gap | 4,096 | 956.52 [955.32,958.52] |
| A2 top-2 S704 + 2-of-20 F320, CPU FP32 router | 119.97M / 31.49M | 63,651,840† | **8,528,240‡ (over stretch by 171,012)** | 935.38 | SIM gap; real top-2 engine schedule not built | 4,096 | 963.84 [960.09,971.27] |
| g4l2 S704 + 1-of-12 F640 | 112.51M / 26.00M | SIM gap (principal note ~59.8MB) | SIM gap | 747.74 | SIM gap | 4,096 | **772.40 [770.39,776.46]** |
| CDB3 dense +1ms/pass CPU workload | 31.39M / 31.39M | 16,547,840 | 8,117,872 | 933.98 | SIM gap: synthetic CPU sensitivity | 4,096 | 957.96 |

† Frozen ROM estimate, not measured A2 builder receipt. ‡ **ANALYTIC** estimate of live high-water based on real CDB3 8,117,872 B, plus 3 ring scale overhead and **FP32** router weights. The prior 8,169,456 B estimate used an INT8 router assumption despite the ROM spec requiring a real FP32 router GEMV. FP32 A2 has only **34,172 B stretch-tier margin**; the same FP32 router makes top-2 not fit. These rows do not include allocator or linker drift; phase 2 must measure.

**Quality evidence:** held-out CDB3 physical timing is established, and earlier S1/GPU notes motivate its dense architecture; **the relative quality benefit of MoE, its trained router, top-2, attention changes, and larger Engram head/order counts remains HYPOTHESIS pending matched GPU training and evaluation.** Synthetic routing provides no quality evidence. Do not drop Engram for a small latency overshoot.

## Recommended rows and why

1. **A2 top-1, aligned F640, CPU-router vs synthetic-router paired probe.** Dominates SDRAM occupancy without changing active FFN width or PI bytes much. The real bottleneck is router placement/RDRAM, not number of dormant experts. Upcycling, training quality, and routing predictability remain gating issues.
2. **g4l2 1-of-12 F640** as the ~772 ms SIM speed/headroom alternative, particularly if real A2 routing or extra memory violates the ceiling. Less depth may cost quality; GPU evidence needed before switching.
3. **Top-2 F320 only with a compressed/RSP router and independent correctness tests.** It offers different representation capacity at ~964 ms hold SIM, but the straightforward FP32 router violates the RDRAM stretch bound, and two experts may increase PI control overhead. Do not throw it away based on a small ms difference alone.

**Compute headroom study (SIM):** adding +0.25 / +0.5 / +1.0 / +2.0 ms of CPU-pass workload to each of 20 passes grows the g5 hold wall period by +1 / +2 / +4 / +8 ms. Some extra work hides beneath PI, but the three-slot ring fence serializes other work. Additional loops reuse loaded weights and increase compute per PI byte, yet hold slots longer and can expose stalls; the physically measured g3l3 777.93 ms and g4l2 765.16 ms tradeoff requires GPU quality to decide.

**Architecture SIM gaps and terms to implement:**
- More/finer experts: `E*F` cart image capacity, one or two selected records per layer, router `2G*512*E` MACs/token, tile-alignment, DMA startup and ring slot stride.
- Attention KV4/KV8, longer context, per-loop KV and gated attention: integrate extra attention projection bytes, KV cache, softmax and cache/RDRAM traffic with measured concurrent PI arbitration (resource sweep currently has a C4-only simplified H-ATT).
- More Engram heads/orders: SD sectors/job, SD read queueing under PI preemption, Engram RSP projection and CPU gate, table size/quality separately. No calibrated g5 scheduled-SD runtime.
- Lower-bit weights: `saved PI bytes / calibrated PI rate` minus `RSP unpack + cache + scale + layout + reduced throughput`. **SIM gap** until a kernel/probe supplies the unpack term. Quantization quality remains hypothesis.

## Intrinsic conflicts (not "idle engine = free work")

1. **SD and cart-SDRAM PI full bandwidth cannot both saturate:** SC64 bus/arbiter serialization, 1.83x slowdown for SD->BRAM lookahead under heavy weights (MEASURED-PHYS); scheduling the SD job in the PI gap is useful, but SD and PI peak rates are not independently additive.
2. **CPU/RSP and PI can overlap only while RDRAM/cache and ring-slot lifetime permit.** Physical CPU cached + PI overlap can be near free; streaming layer epilogues, SP transfers, cache operations, and three-slot fences can expose compute. SIMD speedups do not remove a ~934 ms PI floor in CDB3.
3. **More loops reuse PI-loaded weights but consume compute and retain ring slots.** Additional loop effort is valuable only when quality improves enough to justify visible stall and additional KV/activation load. A longer loop and a fresh group are not interchangeable in accuracy.
4. **More dormant experts consume cart SDRAM without consuming proportional PI time, until the capacity limit.** Top-2 activates double expert traffic/calls and routing, so stored capacity and active bandwidth cannot both grow without costs.
5. **Resident router and long-context KV compete with the 8 MiB RDRAM, especially with a framebuffer and tracing.** FP32 router storage is 4x INT8. Top-2 FP32 cannot fit the measured CDB3 allocation baseline within stretch. Product ROM removal of ~245,760 B measurement buffers or compressed routers can recover some of this, requiring a corresponding memory/telemetry tradeoff.
6. **PI byte reduction by lower-bit format is paid in RSP unpack/quantization accuracy.** Without measured unpack and accuracy data there is no credible ms/token or quality verdict.

## Frozen probes and test gate

See `frozen_probes.json` (SHA-256 in `SHA256SUMS`) for three pre-physical proposals: P1 A2 synthetic-router top-1, P2 same ROM width with FP32 router, P3 top-2 only after its compressed-router and oracle implementation. Source predictions are the SIM, not retrofitted to physical runs. Validate each prediction against the existing frozen A2 table (commit 8dffd75) and score mismatches openly.

A2 patch: `a2_cdb3moe_streaming_origin_main.patch`, base in `patch_manifest.json`. Verified in **scratch only**: seven files applied cleanly to exact-base copies, patched Python ASTs parse, F640 packer yields 495,360 B aligned expert records and valid 2-layer E10 directory/oracle bank; standalone FP32 synthetic-weight 512x10 route compiles and runs. **No full builder or N64 build, no 4-token oracle, no legacy MoE8/14 byte-for-byte regression, no physical validation yet.** Existing build fingerprints include builder source hashes; changing the shared builder changes ROM build IDs even when math is unchanged. Preserve legacy expected.json and resolve byte-identical image receipt requirement in phase 2, preferably with an A2-specific source/receipt path.

STATUS: CONTINUE
