# Tensor64 / Ultra: Increment 6, expert cache vs SD paging

**2026-10-11 | Reproducible host-side routing stress study, no trained router**

## Decision

**Do not move the current 4×3 / Top-2 expert bank to SD by default.**
Under the current T64-CS model geometry and INT4 payload estimate, all
128 layer-specific experts together occupy **38,043,648 bytes (36.28 MiB)**
and the model's other cart assets raise the analytical total to
**43,749,376 bytes (41.72 MiB)**. This is below 64 MiB; the current
candidate has no capacity pressure that requires per-token SD expert
paging. The actual packed ROM/layout and SC64 banking constraints still
need native verification.

A global, cross-layer **five-entry LRU was ineffective** for the
12-effective-step execution order: it had **zero hits** in all
tested synthetic scenarios, even with repeated selections. Requests
from other layers evicted candidates before reuse. A simple pin of one
fixed ID per physical layer did better, particularly under skewed
routing, but does not prove a learned router will be skewed in this
fashion or that ID 0 is the correct expert to pin.

**SD-backed specialists merit study only as an *additional, optional*
capacity tier**, loaded infrequently into cartridge SDRAM and without
requiring the current model to issue SD requests per generated token.

## Implementation and provenance

Source:
`experiments/t64_quality/expert_cache_frontier.py`.
Tests:
`experiments/t64_quality/test_expert_cache_frontier.py`.
Replay:
`docs/research_notes/2026-10-11_expert_routing_cache_frontier_final.json`.

Read-only, same-tokenizer `val_fineweb.bin`, `val_tinystories.bin`
and `val_instruct.bin` streams: four disjoint windows of 256 genuine
token IDs per domain. Router choices are **five intentionally controlled
synthetic scenarios**, not trained decisions:

1. Uniform independent Top-2 without repeated expert IDs per step.
2. Skewed choices favoring four experts per layer 85% of the time.
3. Step-local sticky choices reused on successive tokens with 80%
   probability.
4. Stable hash over recent genuine token IDs, combined with
   physical layer and recurrent step.
5. Hypothetical per-layer-locked Top-2 across recurrent passes, which
   **would change model training/quality** and cannot be silently
   substituted for `route_mode=per_step`.

Each physical expert key is the pair `(physical_layer, expert_id)`,
not the routed-step index and not just `expert_id`.
RDRAM resident caches include independent metadata allowance,
plus the already budgeted two-expert DMA double buffers.
Both globally managed 0/2/4/5-entry LRU and per-layer fixed-0
pins (four persistent entries, optional one LRU entry) were
evaluated. Prefix/sessions reset dynamic caches every 256 proxy tokens;
fixed ROM-bank preload and explicit pinned resident initialization are
separately accounted.

The SD offload simulation varies cartridge-resident expert slots
8/16/32/64/128; unlike RDRAM direct hits, a cache hit in cart SDRAM
**still incurs PI transfer**. The full-bank 128-expert control is
marked preloaded and has no per-token SD misses. Startup bulk load
`38,043,648` bytes and explicit 4-pin PI preload `1,188,864` bytes
are **not silently hidden in a per-token average**. Actual boot
streaming source/rate remain unmeasured.

## Quantitative model for the current shared-two-KV-head / Top-2 baseline

One INT4 expert: **297,216 bytes** from the existing shape/packing
estimator; 24 expert selections per token
(4 physical layers × 3 recurrent loops × 2 routed experts).
Tied vocabulary output/input head: **2,113,536 bytes per token**.
Without resident expert hits, PI traffic is **9,246,720 bytes per
token** and the existing *primitive-measured* 11.98 MB/s physical
frontier yields a **771.85 ms/token PI-only floor**, or
**1.296 tok/s upper ceiling** with perfect overlap of all other work.

After the separate 256 KiB Engram Bloom + raw-sector cache charge,
the prior itemized ledger leaves **1,794,048 bytes** of analytical
RDRAM margin *beyond* its protected 512 KiB headroom reserve.
Five packed experts plus 256 bytes nominal bookkeeping each require
**1,487,360 bytes**, leaving **306,688 bytes** of analytical additional
margin. This is not a native high-water result; lifetime/aliasing,
quantization pack headers and firmware buffers remain open.

### Held-out FineWeb trace, five RDRAM cache entries, full cart pool

| Synthetic route | Global LRU hit rate | One fixed pin per layer: hit rate | Pinned mean PI-only floor | Pinned p99 PI-only floor |
|---|---:|---:|---:|---:|
| Uniform | 0% | 3.15% | 753.1 ms | 771.8 ms |
| Four-hot-expert skew | 0% | 21.63% | 643.1 ms | 722.2 ms |
| Sticky selection across tokens | 0% | 2.65% | 756.1 ms | 771.8 ms |
| Token-ngrams-to-expert proxy | 0% | 3.17% | 752.9 ms | 771.8 ms |
| Per-layer-locked across passes | 0% | 2.92% | 754.5 ms | 771.8 ms |

All figures are **simulated routing**, **analytical packed payloads**
and **PI-only lower bounds**, not N64 sustained generation timing.
Some scenario figures are identical across datasets because the
synthetic router deliberately ignores domain token values.
Do not interpret this as measured cross-domain generalization.

At **1.5 tok/s**, 666.7 ms/token budget needs at least
`ceil((9,246,720 - 11,980,000 / 1.5) / 297,216) = 5`
resident expert hits out of 24 for **every token** to meet the
*PI-only* threshold. The favorable skewed scenario averages
~5.19 hits, but **p99 still misses 22/24 experts**, giving a
722.2-ms PI-only floor. That fails the 1.5 tok/s p99 gate even
*before* considering CPU, RSP and SD arbitration. Meaningful
full-token 1.5 tok/s requires more than this four-hot pin strategy.

### SD expert tier: 32 cart-resident expert slots, five-entry global LRU

| Synthetic route | SD expert misses / token | p99 SD expert misses | Transfer-time hypothesis at 20 MB/s |
|---|---:|---:|---:|
| Uniform | 18.52 | 23 | 275 ms/token (mean only) |
| Four-hot-expert skew | 2.92 | 9 | 43 ms/token (mean only) |
| Sticky across tokens | 3.72 | 9 | 55 ms/token (mean only) |
| Token-hash proxy | 18.57 | 23 | 276 ms/token (mean only) |
| Per-layer-locked | 6.18 | 8 | 92 ms/token (mean only) |

**20 MB/s is illustrative, unmeasured and an optimistic bulk-rate
assumption for random ~297 KiB expert reads.** It ignores SD command
latency, filesystem layout, flash-translation tails, SRAM staging,
serial dependencies, and bus contention. The JSON also includes
5/10/30 MB/s illustrative rates and p99 SD byte counts.
The independent PI-only and SD-only lower bounds must **not** simply
be added to claim latency without proving serialization/overlap.

### Gates and next iteration

1. **Actual trained routers:** obtain or train a matched MoE checkpoint
   without interrupting existing jobs. Instrument route IDs in the
   genuine token-by-token decode path, not batched teacher-forcing
   assumptions. Report per-layer intertoken re-use, loop re-use,
   route concentration and near-tie instability.
2. **Policy comparison:** exact math unchanged for global LRU,
   layer-isolated LRU, fixed hot pins chosen on *training* traces,
   and predictive prefetch with demand-fetch correction. Pinned
   candidates must be selected without held-out leakage and must
   charge initial preload and permanent RDRAM ownership.
3. **Actual N64 4+1 physical cache:** verify lifetime ownership,
   canaries, full ROM link/SD mapping, no alias with the two
   already charged expert DMA double buffers and protected
   512 KiB reserve.
4. **SD only as cold knowledge extension:** first measure
   direct cartridge loads and SD read p50/p95/p99 on approved
   scratch media; compare cartridge resident specialist assets
   versus SD files, packing overhead and prefetch windows.
5. **Quality gate:** matched NLL, retro factual accuracy, long
   prompts, syntax/repetition, and persona behaviors across
   Top-1, Top-2, per-layer-locked and dense control. No silent
   architecture switches based solely on traffic.
6. **Pareto rerun:** update a 1.0, 1.5, 2.0 tok/s frontier
   only when route traces are truly trained and CPU/RSP/PI and
   SD contention/tails are physically measured.

**Operational safety:** Only read-only private validation memmaps and
CPU-side simulations were used. No N64/SC64 card operation,
no training launch/stop/restart, no LTO-9 operation, and no writes
to another agent's files.
