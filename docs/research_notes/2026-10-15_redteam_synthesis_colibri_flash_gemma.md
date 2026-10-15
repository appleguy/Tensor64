# Tensor64 red-team synthesis (GLM-5.3-Flash & Gemma review)

Evidence basis: remote review packet pinned to `appleguy/Tensor64` main commit `b7c56efe89900db70324eff6e93a8f847348c971` at 2026-10-14 19:05:51Z. Evaluated by local models on Mac Pro (GLM-5.3-Flash via Colibri Metal and resident Gemma) under coordinator review (`/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/`). Source IDs below preserve the packet's PHYS/SRC/TRAIN/ANALYTIC/HYP/UNKNOWN distinctions.

## Decision

No architecture is established as the winner. The pinned note’s provisional direction is a resident INT4 core, streamed full tied output head, and Engram v2; L150/L160 are queued configurations, not evaluated outcomes. The Gemma review usefully retained a no-winner posture and proposed discriminating probes, but its raw answer contained material provenance/arithmetic errors corrected in the coordinator review. Neither review adds a physical, training, or simulator result.

Current evaluation priority is **batch-one latency**. Record opportunities for higher concurrent batches as notes only; single-request prompt-position batching is a distinct workload and must not be conflated with concurrent requests.

## Five architecture risks and discriminating tests

1. **Likelihood/retrieval gains may not produce useful factual answers.** TRAIN: L110 reports NLL 3.305/3.031, repetition 0.30, on-topic 22/48, but strict correctness 0/48; this is specific to L110 and its reported set. The 600-MC/100-free-form evaluator is built, but extraction/results were in-flight in the pinned status. Do not generalize L110’s score to L150/L160 or all Engram designs.
   - **Discriminator:** run the evaluator on hashed, identified checkpoints with contamination report, held-out split, per-category strict correctness/relevance and uncertainty; pair Engram and no-Engram controls under matched training/data/compute. Require owner-approved quality gates before selecting architecture. Preserve existing 0/48 as a warning, not as the new suite result.

2. **The measured resident block points to a CPU critical path, while token rates remain extrapolations.** PHYS: one synthetic d512 resident block ×4 passes took 656.5 ms; scale epilogue 389.5 ms and attention 155.2 ms sum to 544.7 ms (83.0% of that fixture). The 3-layer ×4 estimate of 2.0316 s / 0.49 tok/s is ANALYTIC. The ~0.4 s / 2.5 tok/s RSP-oriented projection is HYP/ANALYTIC and unimplemented. None is trained end-to-end token/s.
   - **Discriminator:** first measure a trained full-token physical forward with real weights, fixed prompt/context/sampling and synchronized per-stage timings. Then isolate scale and attention RSP candidates one at a time; include conversion, setup, cache, scratch, synchronization, precision/correctness and PI/DMA contention. Compare predicted versus measured critical path before extrapolating.

3. **Engram/head/bank capacity and placement may invalidate an otherwise attractive design.** TRAIN/estimate: L110 Engram is estimated ~69 MB off-RDRAM; L160’s ~273 MB is a queued estimate; L150 full tied head is also queued. SRC: inspected SC64 source maps fixed 64 MiB and had no inspected bank registers; source suggests >64 MiB would require another tier. This does not prove all revisions lack banking or establish physical failure. N64’s 8 MiB RDRAM, cart SDRAM and MicroSD are separate resources.
   - **Discriminator:** identify exact cart/firmware/hardware and supported address map, then publish an auditable simultaneous peak budget (weights/scales, KV, activations, head/logits, Engram, code, stacks, game, DMA buffers, alignment). Specify every bank’s storage, addressability, bytes/token and transfer path. Physically test supported mappings and required working set without treating a blind >64 MiB access as evidence.

4. **Proposed overlap and frozen-bank/MoE schedules are workload-dependent and not yet demonstrated.** PHYS fixtures show PI↔SP ~99.35%, CPU↔PI ~98.91%, and CPU-uncached↔SP ≤5% for tested traffic pairs; trained G3 PI+RSP INT4 decode is a transfer/decode fixture, not model forward. R6 says SD→cart-SDRAM overlap is unverified while R8 makes a broader claim. Dense known-next-chunk prefetch is a schedule hypothesis; route-first MoE may serialize until expert choice is known. Pairwise overlap is not proof of a three-way CPU/RSP/PI/SD schedule.
   - **Discriminator:** use fixed, checksummed traffic with exact firmware/revision, lengths/alignment, timestamps, PI/SP/CPU/SD queue and FIFO telemetry, starvation/loss counters, and PI-only/pairwise/three-way phases. Separately trace dense prefetch and MoE route-ready time, destination/cache behavior, stalls and output equivalence. N5’s ~327 μs SD FIFO concern is a source-level risk, not a proven deterministic overflow threshold.

5. **Architecture ranking is underdetermined by unresolved requirements, budgets and simulator validity.** OWNER/UNKNOWN: written goals conflict (broad assistant vs English facts/reasoning; KV 256 vs current shared 128; flat 64 MiB vs possible 512 MB banked); the 4.2 MB high-level weight-room figure is not a complete peak budget. R12 documents incomplete held-out/domain work as of Oct 8/10 only; present simulator readiness is UNKNOWN from this pin, not proven unusable.
   - **Discriminator:** obtain explicit owner decisions for task scope, quality gate, first-token/steady-rate targets, KV units/context, supported cart capacity and full memory budget. For each simulator subsystem, name revision, calibration fixtures, frozen blind holdout, residuals and decision-specific error bounds; run a blind physical fixture before using it to rank candidates. If uncertainty can change ranking, keep the decision open.

## Evidence corrections and useful critique

- Gemma mislabeled 0.49 tok/s as PHYS; it is the three-layer ANALYTIC extrapolation. The PHYS result is the single synthetic block fixture.
- Gemma’s “about 75%” scale-plus-attention share is arithmetically wrong: (389.5+155.2)/656.5 = 83.0%. Scale is 59.3%, attention 23.6%.
- Gemma’s candidate quality/memory/bottleneck ratings and “0.49–2.5 tok/s” range are unsupported as comparable scores. Keep 2.5 tok/s as an unimplemented hypothesis, not a measurement; restrict 0/48 to L110’s stated evaluation.
- Useful retained critiques: full-token physical measurement; narrow RSP bottleneck test; PI/SD/cart-SDRAM contention discriminator; evaluator provenance and confidence; simulator holdout/residual reporting.
- Flash review provided highest methodological rigor: separated L90b from L110, corrected capacity math (273 MB decimal = ~260.4 MiB), noted lack of any full-path physical timing, and structured falsifiable probes with explicit stop rules.
