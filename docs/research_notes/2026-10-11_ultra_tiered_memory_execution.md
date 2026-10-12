# Ultra architecture and memory execution: canonical revision

**2026-10-11 | lanes ML Architecture / Memory / N64 co-design | main only**

This note **supersedes the resident-context and throughput interpretations** in
`2026-10-11_ultra_owner_architecture_decisions.md`, but preserves that document
as historical evidence. The previous minimum *512-token conversation history*
must not be read as *512 resident KV tokens*: the owner now authorizes **256 fast
resident tokens plus memory beyond them**, with summarization/retrieval.

## Binding product requirements

- Real N64 with Expansion Pak (8 MiB total RDRAM), SummerCart64 and **64 MiB
  ROM-image model cap**, not a 512 MiB bank-switched ROM claim.
- Primary **1.0–1.5 generated tokens/second**, stretch 2.0. Difficult turns
  may incur multi-second deliberate thinking before or between generated tokens.
- Female Ultra persona: retro-console culture, cute/playful/charming, occasionally
  flirtatious in appropriate settings, still factual, balanced, instruction
  following and useful; not restricted to knowledge before 2002.
- **Hot 256-token KV in RDRAM**. Optional warm cartridge-addressable context
  and cold microSD history, engrams, indexes, summaries or experts. Test
  effective histories **512/1024/2048/4096**, not automatically full attention
  for every decode step. Do not block the hot path on cold SD by default.
- No blanket 2 MiB runtime reserve. Itemize known allocations and hold
  **512 KiB provisional unallocated safety headroom** until hardware canaries,
  guard, heap-break and stack-high-water establish a stricter safe budget.
- Favor initially **SD Engram/factual retrieval**, then SD experts (Top-1/Top-2,
  routed locality, cache and tail stalls), then hybrid cached expert + retrieval.
  Maintain dense 5-layer, hybrid 3-loop as preserved reference checkpoints.

## Evidence classification and non-comparability

| Claim | Status | Evidence / limitation |
|---|---|---|
| ~11.98 MB/s physical PI frontier | Existing physical primitive measurement | Not complete-model throughput |
| Q1 headless unused cache ~4.306 MiB outside stream slabs | **Ares measured**, see arena follow-on | Does not verify T64-CS layout or real console |
| Q1 new decoder physical acceptance | **Open** | Prior capture was stale, ROM association unverified |
| Hybrid v dense text/instruction NLL | Historical training evaluations | Verify common tokenizer/data/eval before attributing differences |
| SD random-read 0.25–0.65 ms | **Unverified forecast** in earlier leading-theory note | No current physical latency distribution accepted |
| 256-token hybrid INT8 KV sizing | **Analytical** | Geometry is T64-CS default; no encoded-store framing/scales |
| Host tiered attention | **Numerically tested host reference** | No SD, RSP, fixed point, N64 execution or real latency |

## Increment 1: pinned runtime accounting assumptions

Code: `experiments/t64_quality/tiered_memory_policy.py`. Use INT8 K and
INT8 V with current T64-CS default geometry: 1 group, 4 physical layers,
3 recurrence loops, 2 KV heads, 64-dimensional heads. For 256 hot tokens:

| KV architecture | Bytes per token | Hot RDRAM KV | Entire 4096-token KV |
|---|---:|---:|---:|
| Unshared across 3 loops, 2 KV heads | 3,072 B | 768 KiB | 12 MiB |
| Shared across loops, 2 KV heads | 1,024 B | 256 KiB | 4 MiB |
| Shared across loops, MQA (1 KV head) | 512 B | 128 KiB | 2 MiB |

These figures exclude scales, cache metadata, transfer buffers, alignment,
positional encoding, weights, activations, native allocator fragmentation and
the safety margin. At 4096 effective tokens with shared 2-head KV, 256 are
hot, 512 warm (provisional), and 3328 cold. A warm tier is **conditional**:
cart SDRAM writeability and spare space after model assets must be confirmed.

Earlier proxy ledger: static ELF 202 KiB, runtime stack 128 KiB, one
framebuffer 150 KiB, scratch 123 KiB, tokenizer index 16 KiB and safety
512 KiB, total **1131 KiB**. These numbers are **not an additive verified
T64-CS live inventory**; measure actual overlap and which allocations are
already included in the linker footprint. New Q1 arena/map notes supersede
old Q1 figures but must not be extrapolated to T64-CS.

## Increment 2: audited SummerCart64 read path

Existing code: `benchmarks/n64/sd_engram_probe.c`. It uses libcart
`cart_init`, `cart_card_init`, synchronous `cart_card_rd_dram` and
`cart_card_rd_cart`, physical CP0 count timestamps, raw read-only LBAs,
a 4 KiB RDRAM buffer, and cartridge staging at offset `0x02000000`.
It tests 512B, 1/2/4KiB random reads, sequential 512B, two scattered
reads, and contention with 64KiB PI DMA. Source:
`docs/research_notes/2026-10-10_sc64_512mb_hardware_banking.md`.

**Audit blockers before running or trusting results:**

1. Current probe logs p90 and p99 but **no p95**, takes only 100 trials
   (50 for Top-2), uses an inconsistent median convention, and logs only
   every tenth raw sample. Rebuild instrumentation with enough samples for
   stable p95/p99 and preserve a complete raw trace externally.
2. Failed `cart_card_rd_dram`/`rd_cart` reads are currently included
   in latency samples; some paths ignore return values entirely. Fail
   closed, report failure rates by test, and never call a test PASS with
   any failed read. Distinguish command completion from valid payload.
3. Random raw LBA interval 8192–524288 assumes the SD has that address
   range. Use an explicitly verified, read-only test image/media partition
   and capacity guard; **never write user data** to prepare a benchmark.
4. Staging at 32 MiB *cart SDRAM offset* may overlap a running 64 MiB
   model. Confirm model footprint and designate protected staging before
   running. Do not run the probe on a production Ultra ROM.
5. Both library read APIs shown are synchronous. An asynchronous SD
   command/interrupt path remains **unimplemented/unvalidated** in this
   benchmark. Do not advertise prefetch overlap until measured.
6. SC64 arbiter can suppress SD DMA when PI uses cart SDRAM. Avoid
   claiming that SD and PI can overlap merely because their engines differ.
   Restore PI timings after contention tests or run in isolated boot mode.
7. There is no attributable, accepted SD latency capture located in
   `benchmarks/n64/results` or the searched research notes. Treat
   prior SD speed estimates (including 20.5–23.2 MB/s) as predictions.

**Required physical matrix** (separate card, temperature/run IDs, firmware,
ROM-ID and test-profile provenance, no GUI or USB polling inside timed
windows):

- Random and sequential 1, 2, 4, 8, 16, 32, 128, 256-sector reads;
  minimum 1,000 successful samples per mode for p99 and repeat runs.
- Repeat-LBA vs uniform random vs contiguous batches vs replayed real
  bi/tri-gram and routed-expert locality traces. Log cache warm/cold.
- End-to-end `SD -> cart staging -> PI -> RDRAM`, separate each
  stage and then test under realistic model-bus pressure.
- p50/p95/p99/worst, bandwidth, stalls, error count, byte integrity,
  CP0 calibration, and energy only if instrumented. Explicitly reserve
  / validate staging addresses. Do not claim physical performance from
  SD wire rate or the emulator.

## Increment 3: tiled causal-attention host reference

`experiments/t64_quality/tiered_attention_reference.py` implements
materialized full attention as an independent oracle and online-softmax
tiled attention across contiguous, absolute-position-addressed hot/warm/cold
KV segments. GQA heads reuse a tile across their associated query-head
group; this makes its logical transfer tally less wasteful than a separate
fetch for each query head. Float64 online reductions keep the test about
storage tiling, not INT8 rounding. Coverage is explicitly checked and
causality uses token positions, not arbitrary window-local coordinates.

`test_tiered_attention_reference.py` exercises 256/512/1024/2048/4096
keys, 2-KV-head GQA and 1-KV-head MQA, 1- and 3-loop shared/unshared
synthetic configurations, non-divisor tiles, a hot-only fast path, invalid
coverage, and 1000-scale logits. The host arrays **simulate tier
placement**, and cold/warm bytes count logical tile loads, not SD
transactions. A fast hot-only query is exact *with respect to its
256-token window*, **not equivalent to full 4096-token attention**.

IO cost warning: FlashAttention-style online softmax reduces scratch
and repeated score materialization, **not mandatory full-history bytes**.
Single-query 4096-token exact attention still visits all active KV;
full-context mode must earn its latency via matched quality gains or
selective retrieval/summarization, which changes the semantics.

## Execution status / next bounded increments

- **I1: implemented** policy source + tests and this override note.
- **I2: audit completed; physical experiment NOT run**. Next harden
  native probe (p95, sample capture, failure accounting, guard,
  artifact provenance), inspect SD/card bounds, and capture only during
  an owner-safe hardware window.
- **I3: host reference implemented**. Next add INT8 scales/packing,
  numerical error thresholds and simulated SD block cache/traffic.
- **I4 next:** produce a new T64-CS-specific linker/runtime allocation
  ledger for actual compiled artifacts; stack/heap high-water and SD
  staging safety require real N64 execution.
- **I5:** create deterministic n-gram store and replay evaluation with
  a no-SD fast-path fallback.
- **I6:** model/measure expert routing cache, p99 misses, and rejection
  threshold against 1–1.5 tok/s.
- **I7:** run matched quality pilots only after inspecting current WRX80
  and Mac training queues and preserving all active checkpoints.
- **I8:** rebuild Pareto frontier using attributed physical performance,
  real allocations, quality and tail latency, not source-code estimates.

No hardware reboot, SD mutation, model training start, running job
interruption or tape interaction is authorized by this documentation.

## Increment 6 update: cart-first experts, SD as a cold tier (2026-10-11)

[Host routing/cache study](2026-10-11_expert_cache_sd_feasibility.md)
and [machine-readable scenario sweep](2026-10-11_expert_routing_cache_frontier_final.json)
are now available. The 4×3 Top-2 T64-CS candidate's estimated complete
128-expert bank is 38.04 MB, with modeled cart allocations 43.75 MB,
both below a 64 MiB capacity budget. Global five-slot expert LRU got
zero hits in synthetic 12-step routing scenarios due to cross-layer
evictions. Layer-pinned cache achieved up to ~21.6% under an explicitly
synthetic four-hot-expert skew, but even that simulation exceeded
667 ms/token at p99 for PI-only bytes. SD paging was more costly than
full cartridge residency under the examined control scenarios.

**I6 implementation is host-verified, NOT a trained-router or physical
N64/SD result.** A genuine model checkpoint with trained MoE routers,
native memory ownership proof, and full physical token timing remain
required before accepting a cache architecture. No changes to
active training or production tape were made.

## Increment 7 physical continuation: verified SD and PI (2026-10-11)

The owner power-cycled the physical N64. Subsequent **build-ID-verified**
read-only SummerCart64 SD schema-23 telemetry measured random 512 B
median 0.792 ms, p99 0.838 ms; back-to-back two-read median 1.596 ms,
p99 1.676 ms (1000 successful trials/profile, 0 failures). The
distinct cooperating AUX hot-relaunched PI-large ROM produced **24/24**
signature/guard-verified transfers, ~5.258 MB/s at 256 KiB. That is a
*segmented* primitive and distinct from the historical ~11.98 MB/s
optimized physical PI frontier. This does not prove actual decode tokens/s.

Full evidence and host replay projections:
[2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md](2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md).
The earlier PI-large guest was subsequently replaced in the next
hardware increment by a **matched, verified optimized PI profile**
guest. See
[2026-10-11_matched_pi_profiles_and_trained_router_capture.md](2026-10-11_matched_pi_profiles_and_trained_router_capture.md):
fixed matched source payload, alignment, and checksums reproduced
5.258 MB/s at 64/18/7/3 versus 11.949 MB/s at 5/7/15/1 on physical
256 KiB DMA (**2.273x**). This isolates the register-profile cause
of the original discrepancy; it does NOT establish native token/s.
The last guest has cooperative AUX relaunch; no further power cycle,
SD write, training change or tape operation was needed.

## Host test record (2026-10-11)

Command: `/opt/anaconda3/bin/python3 -m unittest
experiments.t64_quality.test_architecture_pareto
experiments.t64_quality.test_rdram_ledger
experiments.t64_quality.test_tiered_attention_reference
experiments.t64_quality.test_tiered_memory_policy -v`.

Observed: **15 tests / 15 PASS**, ~2 seconds of host compute. This
includes eight pre-existing Pareto and RDRAM-ledger regressions plus seven
new tiered-memory/attention regressions. Tests use CPU NumPy; they neither
mount nor access microSD, SC64 hardware, WRX80 GPUs or tape. Re-run after
any changes to the files above.

## Increment 5 addendum: measured host Engram replay (2026-10-11)

See [Engram presence/cache replay](2026-10-11_engram_presence_cache_replay.md)
and its [machine-readable trace evidence](2026-10-11_engram_presence_one_read_replay.json).

Versioned 512-byte external sectors, deterministic two-/three-gram hashing
compatible with T64-CS, CRC and fingerprint protection, bounded sector LRU,
optional 32/64/128 KiB resident Bloom and strict one-read/token alternative
are now implemented as **host-only prototypes**. 30 combined Python
regressions pass and a second full replay was byte-identical.

On distinct validation token streams, a 128 KiB Bloom plus 128 KiB sector
cache reduces simulated cold reads to 0.376/0.793/0.455 sectors/token for
FineWeb/TinyStories/instructions. A one-sector-per-token cap cuts p99
logical sector loads from 2 to 1, retaining 88.9%/80.5%/86.1% of
otherwise retrievable key matches. Quality impact is **not measured**.

The records contain deterministic **dummy** 256-byte payloads, not
learned INT8 Engrams; presence filtering this sparse factual store must
not be assumed safe for a co-trained dense hashed Engram layer. No
SD access, N64 run, model training, or physical latency measurement occurred.

**Next:** train/score a small retrieval adapter using frozen identical
data and matched quality metrics, or implement a safe N64 SD read-only
pilot with a validated scratch-card LBA map and attributable build ID.
Do not disturb active training or production tape.
