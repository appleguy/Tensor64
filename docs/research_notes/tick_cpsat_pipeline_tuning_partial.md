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

## PI bound and cost of RDRAM (computed by tool; PI law pi_v2_ticks = 57.967 + 2.407765 x bytes CP0 ticks, 46.875 MHz)
| Quantity | Value | Label |
|---|---:|---|
| PI ms per MiB streamed | 53.862 (19.47 MB/s) | SIM-CALIBRATED (pi_v2 fit) |
| Bytes streamed per token (10 loads x 1,378,688) | 13,786,880 | source geometry |
| PI busy per token | 708.2 ms (equals Tick PI busy) | SIM-CALIBRATED |
| Physical token, current ring | 777.544 ms | MEASURED-PHYS |
| Exposed non-PI time (ceiling for any overlap/prefetch/order gain) | 69.3 ms (8.9%) | derived |

- Order, chunk size and prefetch distance can recover at most 69.3 ms/token; per-transfer setup (58 ticks x 20) is 0.025 ms. Slots beyond 3 gain 0 in Tick (SIM-UNVALIDATED).
- Making a MiB resident instead of streamed saves at most 53.9 ms/token. Ring MiB freed cost 246.7 (split) to 253.1 (two-slot) ms/MiB measured, 4.6x to 4.7x the gain, so shrinking the ring to enlarge the resident core loses unless the ring loss is a code-layout artefact (split: Tick +1.47 ms vs physical +116.5; two-slot: Tick +183 vs +306).
- Split ring (expert 2-deep, 495,360 B) in Tick: 782.403 vs 780.929 ms/token (SIM-UNVALIDATED).

## Highest-leverage knob: PI timing (PWD/LAT/PGS/RLS)
Streaming is 13,786,880 B/token, so PI-busy ms/token = 13,786,880 / rate: 19.47 MB/s 708.2 (model), 20 689.3, 21 656.5, 22 626.7, 24 574.5 (arithmetic only; rates above the model are not measured). Each +1 MB/s sustained saves about 33-36 ms/token. Timed decode already uses X5_PI_FAST (lat=5,pwd=4,rls=0). Documented PWD=5 runs: 13.99 MB/s peak raw / 14.76 MB/s G3 stream (MEASURED-PHYS, n64-pi-dma-analysis SKILL.md:72). A PWD/LAT/PGS/RLS sweep on the G3 stream (SC64 and PI-bus stability gated) is the only knob with a bound above the 69.3 ms overlap ceiling.
