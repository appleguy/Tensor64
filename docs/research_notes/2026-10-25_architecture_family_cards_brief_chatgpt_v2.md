> BANNER (t64-codesign, 2026-10-25 03:2x AM PDT): ChatGPT thread 20261025-025227-e797, turn 2 deliverable (corrected cards brief), copied unmodified below this banner. A proposal until re-read; my checks are rows T8-10..T8-16 of `2026-10-25_chatgpt_queue_c_disposition_v1.md`; frozen numbers live in `codesign/architecture_family_cards_v1/` (v2 JSON SHA-256 ce734070..., v1 09bf7ac4... unchanged). Re-read verdict: v2 JSON rebuilds byte for byte from v1 with the delivered script; hybrid size match (+0.808052%), A2 budget sums, scan issue accounts, every cited PHYS anchor and source line re-verified. One erratum: the hypothetical all-expert signature bank is 14,400 B above the dense directory, not 14,320 (the check directory holds a Fletcher-64 of TWO u64 words = 16 B per layer, not 8 B; `x5v6_wcheck.h` lines 3-5, `wcheck_directory.py` docstring), so the hypothetical remaining headroom is 36,817 B physical / 5,437 B stretch, not 36,897 / 5,517; the frozen v2 file keeps the delivered figure and the erratum is pinned in tests/test_family_cards_v2.py. The JSON also tags that 14,320 item ANALYTIC while the prose calls it HYPOTHESIS.

# Tensor64 architecture family cards v2: corrections and anchored decisions

**Status:** corrected task handoff, 2026-10-25; lane C / t64-codesign. **No new console, GPU, WRX80, Ares, Tick, ROM or training run.** v1 remains byte-for-byte unchanged (SHA-256 `09bf7ac4...`). v2 analytic freeze: `2026-10-25_architecture_family_cards_frozen_v2.json`; SHA-256 `ce7340705a0b1a864755b701e8ddbea4c3296f85f77cfb51557fb937e9739961`, reproducible by `build_family_cards_v2.py`. All three `sim_tick` fields remain empty.

## v1 → v2: what changed and why

1. **SOURCE + PHYS: MoE is the existing A2 family, not unprobed.** `docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md` lines 12-16 establish exactly the card geometry, real previous-token router, same top-1 expert on both loops, synthetic checkpoints and strict verification. `2026-10-24_a2_fastpi_heldout_n3_result_v1.md` Verdict: **PHYS n=3** fast PI no-SD **885.294 ms/token**, SD-hold **913.856 ms/token**. No deterministic route misprediction exists. `benchmarks/n64/heldout_x5_v6/README.md` §§9,15 explicitly says same route across loops and no lookahead mispredictions; `2026-10-14_moe_lookahead_routing_v1.md` lines 7,12 says selected route exact and prefetch advisory. The ladder removes the redundant basic prefetch/router ROMs.
2. **PHYS: original A2 cart fits, but two rules bind.** Score only with `64DD mode: Disabled`: **SOURCE** 64DD IPL map from cart offset `0x3BC0000` covers layer-9 weights. USB debug write at cart offset `0x3800000` would corrupt an expert without `--moe-gap`; builder blocks runtime-read overlap. `2026-10-22_a2_cdb3moe_physical_results_v1.md` lines 16, 66-73. Full combined cart/SRAM fit stays **UNVERIFIED**.
3. **SOURCE: new MoE integration is real SD Engram and two-DMA pack checking.** `scripts/build_heldout_x5_v6.py` lines 579, 583-584 explicitly refuse `moe_e` with real Engram and `wcheck` with MoE. A2 already reads SD sectors into a stand-in path, so neither sector DMA nor second-pass route reuse is newly invented; what is new is real Engram numerics/fusion and protecting shared + selected-expert weight records.
4. **PHYS anchoring replaces anonymous end-to-end nulls for D/M only.** No invented full-token latency. Report anchored arithmetic as a measured sibling plus named UNKNOWN deltas (below). Bare PI/GEMV occupancy is still only a lower floor; `sim_tick` is still empty.
5. **PHYS citation repair:** `2026-10-24_fast_pi_soak_v1.md` **Part 2**, not “Parts 4-5,” measured **18.587..18.596 decimal MB/s** on SP/both-loaded configurations; **Part 3** reported **18.589 decimal MB/s** worst loaded; **Part 4 line 47** recorded **18.545 decimal MB/s** worst loaded, first post-power-cycle run. This note has **Parts 1-4 only**. Isolated fast-PI **19.466 decimal MB/s PHYS** appears in Part 2; neither the load rate nor isolated rate is a calibrated new-family whole-token transfer rate.
6. **SOURCE corrected SSM pattern:** `S A S A S` has attention at **layers 2 and 4 (1-indexed)**; the earlier “2 and 5” note was a typo. The live hybrid preregistration has itself been corrected (`2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md` line 20).
7. **ANALYTIC size match:** T0 nonembedding **15,073,280** params, original H3 **15,686,600** (+4.070%, outside **SOURCE ±3%**). One geometry change: all **5** FFNs hidden width **1536 → 1472**, keeping state N=64. Revised H3 nonembedding **15,195,080** (+121,800, **+0.808052%**), total with independent 8K head and embedding **23,583,688** params. This is a design candidate, **not** an approved training-run change.
8. **ANALYTIC three-layer scan issue accounts:** **3 × 38,912 = 116,736** scalar-side instruction-issue slots and **3 × 52,224 = 156,672** serial instruction-issue slots at 512 rows/layer; no physical timing or RSP pairing guarantee. `2026-10-25_chatgpt_queue_c_disposition_v1.md` T6-4/T6-10.

## M: A2 combined-build RDRAM budget (ANALYTIC unless specified)

**PHYS baseline:** A2 P3p stand-in, **8,152,736 B** high-water (`2026-10-22_a2_cdb3moe_physical_results_v1.md` Results). **ANALYTIC capacity:** 8,388,608 B physical → **235,872 B remaining**; **SOURCE owner stretch** 8,357,228 B → **204,492 B remaining**. This is a conditional delta from the original slow-PI stand-in run, *not* a measured combined-ROM peak.

| Incremental allocation over A2 P3p | Bytes | Evidence |
|---|---:|---|
| 8-sector SD buffer + second verification buffer | **0 ANALYTIC**, already 4,096 B each | SOURCE `x5v6_main.c`:175-176 |
| LBA, entry, read-tick indices | **0 ANALYTIC**, already 96 B | SOURCE `x5v6_main.c`:177 |
| Cart SD staging | **0 ANALYTIC N64 RDRAM**, separate cart 65,536 B | SOURCE `sc64_sd_engram.h`:22-29; using it in combined A2 is UNVERIFIED |
| Router, route tables, hot KV, existing 2-DMA ring | **0 ANALYTIC** if shape and lifetimes unchanged | SOURCE existing A2 + `heldout_x5_v6/README.md` |
| Real Engram fused projection replacing stand-in | **+132,096 ANALYTIC B** | SOURCE `x5v6_main.c`:51,1913-1929 |
| Raw + decoded real Engram norm copies | **+8,192 ANALYTIC B** | SOURCE `x5v6_main.c`:52,1918-1924 |
| Real Engram trace/epilogue BSS net | **+40,256 ANALYTIC B** | SOURCE `x5v6_main.c`:180-195,1746-1762; layout alignment UNVERIFIED |
| Minimum dense-style check directory | **+3,520 ANALYTIC B** | SOURCE `x5v6_wcheck.h`:6-12, but does not cover full MoE expert bank |
| Check signature RDRAM buffer | **+64 ANALYTIC B** | SOURCE `x5v6_wcheck.h`:12 |
| Check stats/events/offset arrays | **+527 ANALYTIC B** | SOURCE `x5v6_wcheck*.h`, excludes padding and metadata |
| All-expert signature extension | **+14,320 HYPOTHESIS B** above dense minimum | HYPOTHESIS 10 layers × (7 shared + 3 × 10 expert matrices) × 48 B signatures + 8 B Fletcher/layer = 17,840 B versus 3,520 B minimum |
| Alignment, heap allocator overhead, stack peak, additional buffers/guards | **UNKNOWN / UNVERIFIED** | No combined executable, linker map or physical high-water |

**ANALYTIC subtotal:** minimum **+184,655 B**, leaving **51,217 B** physical or **19,837 B** stretch. With **HYPOTHESIS** full-bank signatures, **+198,975 B**, leaving **36,897 B** physical or **5,517 B** stretch. **No fit claim follows**, especially against the owner stretch. Source-level allocation counts are optimistic about memory alignment and potential altered runtime lifetimes. The **first MoE gate** is an instrumented host/linker high-water accounting and constructor manifest for real Engram plus per-expert checks before a new ROM is submitted to hardware.

## Anchored end-to-end expressions: PHYS sibling + deltas

**D (existing G5, real 1x SD Engram, hold):** `2026-10-24_fast_pi_per_pack_check_integration_console_v1.md` Verdict has **PHYS plain 839.298..839.319 ms/token**, **PHYS checked 875.922..876.073 ms/token**, paired **PHYS +36.689 ms/token** on the specific checked/control ROMs (layout confound noted). For prospective 12x packed Engram: **PHYS checked interval [875.922,876.073] + UNKNOWN(packed 15-row SD lookup/CPU extraction) + UNKNOWN(any ROM/cache/integration shift)**. **ANALYTIC zero additional** real-versus-stand-in delta because this baseline already runs real Engram. Do not add the +36.689 again.

**M (existing A2, SD stand-in, hold):** **PHYS 885.294 ms/token** no-SD and **PHYS 913.856 ms/token** stand-in SD-hold, **ANALYTIC 28.562 ms** difference of PHYS case medians, *not* isolated SD transfer time. Combined build expression: **PHYS 913.856 + UNKNOWN(real Engram minus stand-in numerics/fusion) + UNKNOWN(per-pack check on two-DMA selected-expert loads) + UNKNOWN(added verification fences and changed cache/RDRAM/PI layout)**. The **PHYS dense-only +36.689** is a reference, **not** a known MoE term. Both existing second-pass route reuse and two-phase expert DMA are included in the A2 anchor (**ANALYTIC additional zero** when retained).

**H (new matched SSM):** **PHYS same-family anchor UNKNOWN**. **ANALYTIC revised** total weights **23,583,688 params**, cart raw INT4 codes **11,791,844 B**, weight stream **7,597,540 B/token**, RSP GEMV **19,378,176 MAC/token**. PI occupancy floor **390.298..409.681 ms/token** (19.466..18.545 MB/s PHYS rate sensitivity); GEMV occupancy floor **149.063..160.599 ms/token** (130.0 HYPOTHESIS optimistic /120.662 PHYS stage rate). **End-to-end remains UNKNOWN** until Tick includes projection/FFN GEMV, scan INT16 + 32-bit-limb alternatives, conv, dt softplus/exponential and Q15 coefficient construction, gated RMSNorm/SiLU, sparse QK/AV, hot KV read/write, SP DMA scan state read/write, CPU fence/cache, RI contention, PI streamed check, SD Engram and head/logit work. Those are *stage declarations*, not judged latencies.

## Evidence and decision

**New probe effort:** H exact INT16 scan and 32-bit precision cost, and M real-Engram/two-DMA integrity/RDRAM integration. **Existing control:** D G5 checked fast-PI; M already has its own physical stand-in A2 baseline. Hardware lane should **not** rebuild M1/M2 for deterministic routing; it should first close the host fit gap. All novel-family full-token predictions still require fresh, calibrated SIM-TICK runs and independent PHYS tests. Trained-model quality still **UNKNOWN**.

**Artifacts:** v2 frozen JSON/SHA sidecar, v2 generation script, this corrected brief and `2026-10-25_architecture_family_probe_ladder_v2.md` in the task directory. v1 artifacts unchanged.

STATUS: DONE
