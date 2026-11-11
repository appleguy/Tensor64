# Tick + CP-SAT ring-buffer tuning (partial, SIM-UNVALIDATED unless noted)

Beads b-gke0, b-7bk.5.5. Lane nl-tick-cpsat. Code: codesign/tick_e2e (g3_recipe.RING_SLOTS, token_sequence.py, analyze_ring_prefetch.py, ring_dma_bracket.py, ring_physical_rows.py).

## Method
Expanded G3 two-token graph (compile_sequence, expanded_g3, cross_token_prefetch), replayed with service_catalog prices. 25,618 of 91,837 events/token have no price; SP DMA events priced by a byte-linear fit of the 512/1024 B pi_idle rows (DIAGNOSTIC-ASSUMPTION); rsp_attention_chunk swept (no probe exists). Cache ops, RSP submit and ordered softmax stay at 0 ticks.

## Physical rows (MEASURED-PHYS, rdram_ledger_v1 / t64-ring-sweep)
| Ring | RDRAM saved B | ms/token | ms per MiB freed |
|---|---:|---:|---:|
| current (3 slots) | 0 | 777.544 | - |
| split | 495,280 | 894.050 | 246.66 |
| two-slot | 1,374,640 | 1109.288 | 253.05 |

Cost per MiB freed is near-constant (247-253): stall scales with bytes removed, not slot count.

## Tick (ring_prefetch, upper DMA edge, chunk 78 ticks)
| Slots | Tick ms/token | Label |
|---:|---:|---|
| 2 | 947.431 | SIM-UNVALIDATED; physical 1109.288 (-14.6%); captures 51% of +331.74 ms penalty |
| 3 | 777.381 | back-solved to the physical row (chunk 78t), not a check |
| 4, 5 | 777.381 | SIM-UNVALIDATED; no gain, PI FIFO chain binds |

Chunk sensitivity (3 slots, ms/token): 50t 776.932, 150t 779.129, 400t 785.273, 1000t 800.019. Prefetch ordering gains 19.5 ms/token (793.594 to 774.089, unpriced baseline); it does not explain the split ring's 116.5 ms loss.

## Open
Price cache/submit/chunk events (needs key-dot probe); split-ring model; CP-SAT search over slots, chunk, order; Pareto of ms/token vs MiB freed; physical ROM requests for the best 2-3 configs.
