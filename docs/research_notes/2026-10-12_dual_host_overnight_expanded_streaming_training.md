# Tensor64 / Ultra: two-host overnight training and aggressive RDRAM utilization

**Date:** 2026-10-12, user-requested continuing training. Private experimental research only. This handoff records **verified execution state** rather than promising that future unexecuted jobs have completed.

## Owner-directed objective

Train more ambitious 2- or 3-pass recurrent architectures with **multiple different streamed core groups** rather than only 5/6 repeat loops of one four-layer resident core. Spend more of the spare 8 MiB RDRAM, while retaining an honest 256-token hot-KV, the 64 MiB cartridge/SC64 storage distinction, and the 1.0–1.5 native token/sec objective. Longer optional thinking loops remain research, not a mandatory per-token cost.

## Windows / WRX80: first sequential six-arm sweep, **actually running**

**Machine:** native Windows, RTX 4090. Executable first-series script `T:\z-scratch\t64q1\run_streamed_night_20261012.py`, versioned equivalent `experiments/t64_quality/run_streamed_groups_windows_overnight.py`. Private create-only output and journal:

`T:\z-scratch\t64q1\runs\overnight_streamed_20261012_v1\series_events.jsonl`

- **G1** 3 groups × 2 physical layers × 2 passes, width512, FFN1408
- **G2** 3×2×2, width512, **FFN1792**
- **G3** 2×2×3, width512, **FFN2304**
- **G4** 3×2×2, **width640** / 10 heads × 64, FFN1536
- **G5** 2×2×2, width512, **FFN2304**
- **G6** 3×2×2, width512, **FFN2304**

For each arm: 48-step QAT canary, then a **20,000-step / 163,840,000-token** controlled study with batch 16 × grad accumulation 2 × sequence 256 (width640 batch 8 × accumulation 4), identical optimizer, 1996 seed, source mixture, final-quarter QAT, and legacy persona kept frozen from the WRX80 reference binary. This first six-study allocation is **983,040,000 scheduled training tokens**, not a completion claim.

**Verified at capture:** G1 canary completed exit 0 and QAT, G1 20k study already reached **6,000/20,000 steps**, **122,964 training tokens/sec**, **~2.3 GiB CUDA peak allocation** at that point; NVIDIA driver reported 10,845 MiB GPU memory free and 67% utilization. No inference server was terminated. Distinct private checkpoints/receipts and a running remote process were verified. Any failed admission or training exits the queue without overwriting prior outputs.

## WRX80: second longer queued series, **waiting, not started training**

`T:\z-scratch\t64q1\run_streamed_longnight_20261012.py`, versioned equivalent `experiments/t64_quality/run_streamed_groups_windows_longnight.py`; separate create-only root:

`T:\z-scratch\t64q1\runs\overnight_streamed_long_20261012_v1\events.jsonl`

Verified event `WAITING_FOR_SHORT_SERIES`. Starts **only after** the first journal has terminal `SERIES_COMPLETE`. Sequential 80,000-step / 655,360,000-token studies of **G3, G1, G2**, in that order. Aggregate **1,966,080,000 additional scheduled training tokens**, across new from-scratch runs. Historical 20k checkpoints remain immutable. Together the two WRX80 allocations contain **2,949,120,000 scheduled training tokens** before their short canaries. The programs guard current CUDA availability, inference VRAM headroom, private input hashes, training process exclusivity, disk free space, fail-stop behavior and create-only paths.

**The WRX80 legacy retro-persona snapshot differs from Mac's old frozen snapshot.** Each Windows study repeats one *identical Windows* persona binary across its own arms, but Mac and Windows training results cannot automatically be claimed exact sample-for-sample matched. Do not confuse same seed and same source mix with exact RNG/binary equality across machines.

## Mac Pro: existing training left intact, **follow-on process waiting**

Original MPS sequential series:
`/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_v1_20261011/series_20261011_v1.jsonl`

All nine 48-step canaries passed. A1 unshared, A2 shared, R5 five-pass, R6 six-pass, and E1 Engram-only 1,000-step matched pilots each completed exit 0 by last capture; **M3 Top-2 route-tied MoE was in progress**. No concurrent second MPS trainer was started.

Follow-on queued, persistent, remote process:
`experiments/t64_quality/run_ultra_mac_followon_overnight.py`

`/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_followon_v1_20261012/mac_night_20261012_series.jsonl`

Verified state `QUEUED_WAITING_FOR_ORIGINAL`. It explicitly waits for original `SERIES_COMPLETED`, then individually verifies source authorization, memory headroom, unique run dir and no active trainer before each step:
1. **F5** elastic 3–6 recurrence without reinjection;
2. **F6** elastic 3–6 recurrence with a learned embedding reinjection gate;
3. **F1** Engram + Top-1 MoE per-layer, train expert capacity 1.5;
4. **F2** same hybrid with train expert capacity **3.0**.

Each receives a 48-step QAT canary, then a **12,000-step / 98,304,000-token** study, total **393,216,000 scheduled study tokens**, with separate immutable receipts/checkpoints. No Mac follow-on model had started training when the queued state was verified. Pilot metric quality remains provisional because heldouts are not certified independent.

## Projected N64 memory/performance frontier, **not measured console results**

Each grouped candidate uses `core_resident=false` and `kv_share_loops=true`. The cost model includes 256 hot KV tokens and modeled INT4 weights/streaming buffers, **but not all stack, code, scratch, DMA or runtime reserves**. These are only candidate-size constraints:

| Configuration | RDRAM headroom before runtime | Estimated generated tok/s current kernels |
| --- | ---: | ---: |
| Current 1×4×3 resident, FFN1408 | 2.31 MiB | 1.28 |
| G1 3×2×2 FFN1408 | 3.53 MiB | 1.10 |
| G2 3×2×2 FFN1792 | **2.68 MiB** | 0.94 |
| G3 2×2×3 FFN2304 | **1.68 MiB** | 1.10 |
| G4 3×2×2 width640 FFN1536 | **1.91 MiB** | 0.81 |
| G5 2×2×2 FFN2304 | **1.68 MiB** | 1.11 |
| G6 3×2×2 FFN2304 | **1.54 MiB** | 0.79 |

Owner's instruction to spend excess headroom is reflected in widened FFNs and hidden sizes. **Do not assume 0.98 MiB or less headroom is safe:** the physical N64 engine and DMA buffers must fit in the remaining RDRAM. Avoid overranking larger FFNs when streamed bytes per token and modeled decode rate worsen.

## Research interpretation and preservation

- All training remains **personal/private** under owner authorization in `docs/research_notes/2026-10-11_owner_private_training_authorization_v1.json`. Neither weights, licenses, original copyrighted text nor gold evaluation items are distributed.
- Frozen 120 style and 40 embodied Ultra eval fixtures are never used for training; original Ultra SFT human approval remains distinct from architecture training. Ultra is the **physical Nintendo 64 herself**.
- TinyStories and Alpaca legacy validation splits have documented training contamination. Every resulting val NLL is labeled exploratory, not clean independent generalization; FineWeb source-level disjointness not independently proven.
- The Mac Pro and WRX80 continue to run their unrelated inference and agent services. Do not stop or restart the physical N64, tape, model servers or agents.
- If the remote session disappears, **first inspect each series journal, live process list, exit receipt, checkpoint hashes, source file hashes and current Git main** before any resumption. A partial run is an evidence artifact, not an opportunity to overwrite that directory.
- **Next autonomous step:** audit both journals and actual finished checkpoints; compare long-run loss and training throughput normalized for architecture compute and host; measure Engram-on/off on mature saved checkpoints; screen architecture candidates using physical 256-token RDRAM/ROM+SC64 PI+SD traffic; plan a clean independent source-disjoint heldout; prepare a stricter matched compute-budget comparison and deployment-facing N64 code if warranted.
