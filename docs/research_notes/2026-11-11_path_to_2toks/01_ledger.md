# Phase 1 — token-time ledger and evidence boundary

## Decision supported now

The current trained fast-PI counter receipt is **MEASURED 778.213142 ms/token**. Two earlier same-ROM profiled receipts are **778.196640** and **778.218071 ms/token**, each with 128 timed tokens. The current Tick ring-prefetch reference is **MODELED 774.088896 ms/token**. Removing every priced PI transfer from that graph leaves **MODELED 456.607936 ms/token**, not the small wall-minus-PI residual. Thus a 500 ms target requires a substantial reduction in transferred bytes or their service time while preserving enough compute headroom. It is not established by eliminating the measured PI-wait counter.

The physical measurements are trained weights; the Tick graph is a synthetic/reference schedule with matching principal geometry. They are deliberately separate ledgers. No console operation, firmware flash, training, server start, or calibration edit is part of this study.

Scope: the brief's explicit repo-only output scope overrides the generic Guidance research-archive and external-ledger/INBOX workflow. The durable integration target is tensor64-lead through this committed study; no outside dispatch is duplicated. There was no TASK file in the new study directory at entry; the supplied brief is the task.

## Receipt identity and reproduction

Use the checkout root `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
python3 docs/research_notes/2026-11-11_path_to_2toks/reproduce_ledger.py
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_ring_prefetch
```

The first command checks physical/trained/passed flags, token count, clock, mutually exclusive bucket sums, fast DOM1 setting and source hashes. Its derived output is frozen in `ledger_receipts.json`. It reads but does not modify private receipts. The second command reproduces the existing serialized and ring-prefetch priced-only replays. `phase1_tick.json` records the additional PI-zero diagnostic and resource loads; Phase 3 supplies the reusable tested runner for that scenario.

| Item | Source / identity |
|---|---|
| Current trained counter run | `/Volumes/NVM/Tensor64-Private/working/t64_gate_guest_fast_profile_counter_final/{result.json,telemetry.txt,inputs.json}`; result `330ba7e6` |
| Earlier fast profiled runs | `.../t64_gate_guest_fast_profile_run1` result `d6045f49`; `.../t64_gate_guest_fast_profile_run2` result `e3ca9f30` |
| Trained ROM / ELF / model / expected | `f0678839` / `5c5a47b6` / `e3f80bf0` / `8c7f1e35`; full hashes only in machine evidence |
| DOM1 and nominal clock | `(5,4,15,0)` in timed decode; CP0 Count 46,875,000 ticks/s as recorded by the runtime |
| Telemetry semantics | `benchmarks/n64/g3_champ16k_runtime_v1/stage_sustained_profile.py:10–60,94–145`; compact mode omits stage/op detail |
| PI fit | `codesign/tick_e2e/service_catalog.py:20–23,57–61,96–102`; `docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md` |
| Tick schedule and prices | `codesign/tick_e2e/analyze_ring_prefetch.py`, `token_sequence.py`, `g3_recipe.py`, `service_catalog.py`; scope in `TICK_BOUND_SCOPE.md` |

`TRAINED_ROM_GAP.md` compares the older 928.643398 ms trained slow-PI run with the synthetic baseline. It is useful for source and counter semantics but is not the current trained fast-PI receipt. The 16 DEV prompts were separately checked by the quality lane against the host expected files: 2,048/2,048 index/input/token-ID/logit-CRC records match. This proves integer runtime parity for those cases, not general language quality or equivalence to the floating trainer.

## Physical trained ledger

Values below are per timed token of the final counter run. MEASURED means an actual console software observation, not automatically exclusive hardware occupancy. ESTIMATED means a source-derived inventory or fitted-service calculation. MODELED is reserved for the event replay in the next table.

| Resource or observable | Class | Value | Meaning and source |
|---|---|---:|---|
| Token elapsed | MEASURED | 778.213142 ms | 128 token totals, `result.json:tokens[].total_ticks` |
| Model-stage bucket | MEASURED | 152.842016 ms | CPU-observed stage time with defined SD/Engram overlap removed; includes asynchronous execution/wait effects, **not CPU utilization** |
| Engram bucket | MEASURED | 5.780416 ms | Console aggregate after stage-overlap treatment; projection is already resident |
| SD job bucket | MEASURED | 6.728761 ms | Recorded SD job elapsed; does not measure exclusive SD controller occupancy |
| SD PI-wait bucket | MEASURED | 0 ms | This counter only; not proof that SD and PI have unrestricted overlap |
| Other bucket | MEASURED | 612.861950 ms | Residual containing chain waits and uninstrumented work; not an idle-time measurement |
| Chain PI bytes in token windows | MEASURED | 13,765,338 B | `G3_PROFILE_IO.pi_bytes/128`; boundary-spanning transfers make this differ from a full logical-token inventory |
| PI requests in those windows | ESTIMATED | **unknown physically**; 20 in reference graph | Counters do not emit the trained per-window request count. Do not silently multiply an assumed count into a measured result |
| Chain PI wait | MEASURED | 17.885698 ms | CPU wait observation; overlaps the buckets above |
| Chain PI window, completion observations | MEASURED | 713.858699 ms | `G3_PROFILE_IO.pi_window_ticks`; includes observation latency, not exact wire occupancy |
| Chain flagged-window union | MEASURED | 713.164997 ms | `G3_BUSY_CHAIN` bins 2+3; different counter boundaries from the prior row |
| Queue-wait window union | MEASURED | 253.682342 ms | Bins 1+3; **not RSP utilization** |
| Chain/queue-wait window intersection | MEASURED | 233.404390 ms | Bin 3; overlap of software windows, not useful compute hidden by PI |
| Sampler observation | MEASURED | 6.344837 ms | `t75_sampler.total_ticks/128`; overlaps existing token buckets, never add it again |
| Exclusive CPU, RSP, SP DMA service | ESTIMATED | **unknown** | No exclusive hardware busy-edge census in this trained compact capture |
| Full reference-chain PI inventory | ESTIMATED | 13,786,880 B in 20 logical transfers | Ten shared+expert load pairs, `g3_recipe.py`; 21,542 B above the token-window byte mean |
| Reference SP DMA inventory | ESTIMATED | 35,186,264 B | Expanded graph: weights 27,885,568; attention banks 5,242,880; activations 1,005,824; outputs 705,024; attention vectors 122,880; scales 217,856; sums 6,232. Incomplete reference path, not a measured trained count |
| SD payload geometry | ESTIMATED | 8 × 512 B | Runtime contract / source; an issued-work inventory, not an independent bus counter |
| PI data-only service of measured-window bytes | ESTIMATED | 707.065580 ms | Isolated fast-PI fit `2.407765 ticks/B`; no request setup, interrupts, cache or contention |

The first six bucket rows are mutually exclusive and sum to elapsed. All remaining windows and sub-operations are overlapping diagnostics. The busy bins sum to 778.217098 ms, **0.003955 ms more than the token totals**, because instrumentation boundaries differ. Their 91.641346% chain-window coverage is explicitly a software coverage ratio, not measured PI utilization.

## Tick resource ledger

The baseline uses expanded G3, two non-first tokens, cross-token ring prefetch plus logical PI FIFO ordering, the legacy isolated 608-tick scaled-group price, warm CPU numerics, and PI-idle lower SP-DMA pricing. This matches `analyze_ring_prefetch.py`; no price is fitted to the trained 778 ms observation. Entries below are modeled per-token resource demand; the percentage divides demand by the second-token completion interval. Overlapping resources mean the percentages are not additive and are not physical utilization measurements.

| Resource | Class | Priced demand per logical token | Demand/cadence |
|---|---|---:|---:|
| PI | MODELED | 708.197120 ms | 91.487828% |
| CPU | MODELED | 108.717888 ms | 14.044626% |
| RSP | MODELED | 353.311061 ms | 45.642182% |
| SP DMA | MODELED | 54.658005 ms | 7.060947% |
| SD / input PI / remaining services | MODELED | **unpriced, not measured zero** | unknown |
| Completion interval | MODELED | **774.088896 ms** | — |
| Same graph, zero PI service | MODELED | **456.607936 ms** | — |

There are **66,219 priced and 25,618 unpriced events per token**. In particular, attention chunks, unmatched activation/output/scale/vector DMA geometries, submission/synchronization, input/SD handoff, routing and other CPU events are incompletely priced. RDRAM contention is not modeled. RSP group prices include the observation limitations stated by their calibration. Consequently these are conditional sensitivities, neither certified lower bounds nor predicted production throughput.

## Critical chain and the PI-zero question

The weight path is cart SDRAM → shared/expert PI chain → leased three-slot ring → SP DMA → RSP matrix work, interleaved with dependent CPU, attention, routing, resident head and sampling. The last three ring loads overlap the next token according to source-backed retirement gates. That overlap already exists physically; enabling it in Tick corrects a missing model dependency pattern and is **not a new 19.505 ms runtime optimization**.

Wall minus modeled PI demand is **65.891776 ms**. Calling that the non-PI token cost would be wrong: substantial CPU/RSP/SP activity runs during the PI span and would remain when PI disappeared. The actual zero-PI replay retains all other priced dependencies and costs **456.607936 ms**. Its reduction from baseline is **317.480960 ms**, not the full PI demand. The currently observed counter windows do not establish an exact quantity of useful non-PI work hidden under PI, and they cannot produce a measured zero-PI counterfactual. Phase 3 uses this graph counterfactual and explicit uncertainty rather than inventing a measurement.

## Cheap ceilings that already rule out weak explanations

All 20 reference setup charges total **ESTIMATED 0.024733 ms**. Reducing request setup cannot bridge the target gap. Existing strict sustained RDRAM headroom is 16,016 B; the physically exact scratch reduction adds 3,584 B, for **19,600 B** before new allocations. Even perfect use of that storage to avoid equal-sized streamed bytes has only **ESTIMATED 1.006767 ms data-only PI saving** under the isolated fit, with scheduling effects unresolved. The head, router and Engram projection are already resident; count their sizes as memory pressure, not bytes that can be removed from today's PI stream a second time.

Those findings prioritize transfer-path improvements, packed-weight/ring representations and useful reuse; ordinary request coalescing and a few kilobytes of residency are supporting work. Phase 2 inventories those alternatives, Phase 3 prices them, and Phase 4 separates exact-model changes from quality-risk experiments.
