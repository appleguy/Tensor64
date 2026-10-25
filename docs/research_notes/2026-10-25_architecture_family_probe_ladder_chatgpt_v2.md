> BANNER (t64-codesign, 2026-10-25 03:2x AM PDT): ChatGPT thread 20261025-025227-e797, turn 2 deliverable (probe ladder v2), copied unmodified below this banner. A proposal until re-read (rows T8-15 and T8-16 of `2026-10-25_chatgpt_queue_c_disposition_v1.md`). Re-read verdict: dropping the redundant lookahead-MoE routing ROMs and ordering the host gates first (M0 link/RDRAM manifest, H0 scan numerical parity) is accepted; the M0 numbers carry the 80 B signature-bank erratum noted in the cards-brief banner; hardware rungs H1 and M1 need a console slot and the owner's lift of the architecture gate, neither exists now.

# Tensor64 probe ladder v2: A2-aware, ordered by information gain

**No ROM or Tick run was performed.** PHYS means physical console; HOST/SOURCE means source or host numerical result; ANALYTIC means arithmetic; HYPOTHESIS means prospective design. No console/GPU/WRX work. t64-codesign owns the freeze and the hardware lane owns later probes.

## M: reuse A2; delete old prefetch/router M1 and M2

**Already PHYS:** CDB3 g5l2, exact previous-token top-1 route reused in both passes, two PI DMAs per selected pack, A2 fast **PHYS 885.294 ms/token no SD** and **PHYS 913.856 ms/token stand-in SD-hold**. There is no route misprediction. Original A2's cart fit requires **SOURCE 64DD Disabled** and the **SOURCE --moe-gap** skip around USB debug offset **0x3800000**. Evidence: docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md lines 12-16 and 66-73; benchmarks/n64/heldout_x5_v6/README.md §§9,15; 2026-10-24_a2_fastpi_heldout_n3_result_v1.md Verdict.

1. **M0 (HOST first, smallest ROM none):** combine source-level real Engram and MoE two-phase pack check contracts, build a proposed linker/RDRAM allocation manifest (no actual ROM or console in this task). Prove physical cart extents with USB debug and 64DD exclusions, live BSS, heap, stacks, IMEM/DMEM, all-expert signature records, and ring lease lifetimes. **ANALYTIC** incremental minimum **184,655 B** or **HYPOTHESIS 198,975 B** with full-bank signatures against only **ANALYTIC 204,492 B** headroom to owner stretch. **Falsifier:** stretch breach, unmodeled live allocation, a colliding cart address or check directory unable to cover experts. SOURCE builder line 579 gates real SD+MoE, line 583 gates MoE+check.
2. **M1 (first NEW small ROM after host fit):** a single actual shared+selected-expert two-DMA pack, real SD Engram sector and per-pack check with injected one-word error. Measure **PHYS** pack loads, CRC/signature, exact route, slow re-read/recovery, cache barriers, IMEM/DMEM, SD staging. **Falsifier:** checksum misses selected expert, wrong recovery, extra unseen lease or SD corruption. **Not** a router prediction comparison.
3. **M2 (full existing A2, only after M0/M1):** real Engram fusion + two-DMA integrity check, matched I-cache padding, 64DD disabled, USB gap, stringent output/token CRC and RDRAM high-water, paired checked/unchecked and real/stand-in trials. **Falsifier:** stretch/physical memory breach, cart overwrite, changed outputs, preregistered Tick miss. **PHYS dense +36.689 ms/token** is NOT assumed for MoE.

**Do not repeat** prior M1/M2 deterministic-routing ROMs, because A2 already measures them. A genuinely different route family/top-2 would need a different spec and training justification.

## H: matched S-A-S-A-S, 5 layers, FFN 1472

1. **H0 (HOST first, no ROM):** strict Q15 state/B/r/c, Q14 C, exact INT64 dot, saturating floor-round recurrence parity against codesign/mamba2_ref; compare the old overlay's Q15 C / INT32 behavior. **ANALYTIC** worst case 64×32768² = 2^36. **Falsifier:** numerical mismatch or overflow without an exact fix. Source: docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md T6-12.
2. **H1 (smallest ROM, 8 scan rows):** INT16 1-KiB double-buffered state ROM. Measure **PHYS** row slope at **HYPOTHESIS 8, 32, 128, 512** rows, compute-only vs DMA-only vs both, randomized A/B order, strict CRC. **ANALYTIC issue accounts** at 512 rows/layer: scalar-side **38,912** and serial **52,224**. Across **3 scan layers**, **116,736** and **156,672** issue slots, **NOT** a hardware latency or physical cycle bound. **Falsifier:** parity failure, IMEM/DMEM overflow or expensive scan-state movement.
3. **H2 (next ROM):** independently implemented 32-bit-limb scan for 20-bit numerical state, matched physical comparisons with INT16. **ANALYTIC** three-layer 16-bit/32-bit state **196,608 / 393,216 B**, read+write **393,216 / 786,432 B per token**. **HOST** trained public Mamba2 precision: INT16 median **0.19%** and **5.2%** head-windows >1%; 20-bit median **0.024%** with none >1%. PHYS scan timings **UNKNOWN** until probe. **Falsifier:** added state traffic/compute erases viable benefit.
4. **H3 (only after H0-H2):** matched F1472, exact S-A-S-A-S, SD Engram, checked streamed INT4 ROM, contexts **HYPOTHESIS 256/512/1024**. Tick must model GEMV, scan, conv, dt/softplus, gated norm, attention/KV, PI, SP DMA, CPU cache, RI and SD fusion separately. Pre-freeze prediction before hardware capture. **Falsifier:** Tick heldout failure, precision loss or state/RDRAM fit failure.

## D: existing checked dense control

1. **D0 HOST:** correct 15×34-B Engram rows/sector packed reference against the prior table and independent decoder; test sector boundaries, collisions and 12x capacity. **Falsifier:** any row mismatch.
2. **D1 minimal SD ROM extension:** eight 512-B sectors/token while fast PI streams weights in FIFO-safe bounded transfers; CRC/fingerprint, PI/SD arbitration. **Falsifier:** corrupted sector or unhidden SD wait.
3. **D2 reuse G5 checked control:** ABBA exact tokens/CRC and physical high-water for packed table; compare to preregistered Tick without editing v1. **Falsifier:** quality/numerical mismatch or measured delta outside frozen band.

## Priority

**M0 and H0** are highest-information CPU-only design gates. Next justified console probes when the hardware lane has an authorized slot: **H1 scan stopwatch and M1 checked two-DMA pack**. M2/H2 only after that; D controls serve integration. No new simulator scores now; all three sim_tick fields stay empty.

STATUS: DONE
