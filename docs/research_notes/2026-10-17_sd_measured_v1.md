# Physical Nintendo 64 MicroSD Engram Telemetry & Overlap Benchmark

**Date:** 2026-10-17  
**Classification:** `MEASURED-PHYS`  
**Console:** Nintendo 64 (NTSC-U, CPU 93.75 MHz, RCP 62.50 MHz, Count timer 46.875 MHz)  
**Cartridge:** SummerCart64 v2 (FPGA bitstream, MicroSD over 50 MHz 4-bit SD bus)  
**Memory:** 8 MiB RDRAM (Expansion Pak verified)  
**ROM SHA256:** `f68ae909617f3b0236589f13c6ce5b903b4f7b4a90449ec16ecc5b365ea76594`  
**Execution Command:** `python3 scripts/run_sd_measured_physical.py --repeats 3 --timeout 300`  
**Hardware Receipts Path:** `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sd_engram_probe_20261017_022544/`  
**Consolidated Acceptance:** `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sd_engram_probe_20261017_022544/consolidated_acceptance.json`  
**Schema Verification:** Schema 23 (`META,schema=23,kind=sd_engram_probe`), verified via `extract_hardware_telemetry.py` across 3 repeat physical console runs.  

---

## 1. Executive Summary & Key Architectural Findings

1. **Real MicroSD Read Latency is 793 µs (p50) / 799 µs (avg) for 512 B:**
   - Real console hardware is **more than 2.3x faster** than the historical 1.83 ms uncontended analytic model.
   - Sequential 512 B reads achieve **712 µs p50 (713 µs avg)**.
   - Dual Top-2 Engram retrieval (two separate random 512 B sectors) takes **1,598 µs p50 (1,599 µs avg)**.

2. **The "5.26 ms Contention Worst-Case" was Unmeasured and Does Not Exist:**
   - Under heavy PI DMA saturation (immediately following 64 KiB cartridge transfers at PWD=5), random 512 B SD reads take **799 µs p50 (800 µs avg)**.
   - The observed contention penalty is only **+7 µs (<1%)**, completely disproving the 5.26 ms worst-case assumption previously assumed in engram capacity planning memos.

3. **Realized Overlap with Streaming FFN PI DMA is ~0% Due to Single PI DMA Engine:**
   - The N64 RCP possesses exactly one PI DMA controller. Cartridge-to-RDRAM PI DMA and MicroSD-to-RDRAM DMA cannot transfer across the physical PI bus concurrently.
   - When interleaved chunk-by-chunk between streaming FFN weights (at PWD=5), execution is purely serial: $T_{\text{step}} \approx T_{\text{ffn}} + T_{\text{sd}}$.
   - Realized overlap is slightly negative ($-10\%$ to $-25\%$ of SD time, ~150–200 µs), representing PI bus register turnaround and cache writeback overhead.

4. **Sector-Aligned Batching Yields a 51x Latency Reduction for Engram Lookups:**
   - When retrieving 34 B INT4 expert rows, performing unbatched random reads across $H$ heads causes latency to scale linearly with $H$ ($\sim 800\text{ \mu s} \times H$), adding **81.1 ms/token** for $H=101$.
   - By packing rows into contiguous sector-aligned batches:
     - $H = 8$ (1 sector, 512 B): **0.97 ms/token** added (7.2x faster)
     - $H = 32$ (3 sectors, 1536 B, holds 45 rows): **1.20 ms/token** added (21.7x faster)
     - $H = 37$ (3 sectors, 1536 B, holds 45 rows): **1.17 ms/token** added (25.6x faster)
     - $H = 101$ (7 sectors, 3584 B, holds 105 rows): **1.58 ms/token** added (51.3x faster)
   - Contiguous sector batching makes large Engram lookups ($H=101$) completely viable at **<1.6 ms/token** overhead (<0.35% of a 500 ms/token budget).

---

## 2. MicroSD Single-Read and Batch Profile (`MEASURED-PHYS`)

Each profile was measured on physical hardware over **1,000 trials** per run across **3 independent console boots** (3,000 total trials per test). All 1,000 trials succeeded in every run (0 failures).

| Test Name | Sectors | Bytes | Run 1 p50 | Run 2 p50 | Run 3 p50 | Avg p50 (µs) | Avg Mean (µs) | p95 (µs) | p99 (µs) | Spread (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RDRAM_RND_512B` | 1 | 512 | 793 | 793 | 793 | **793** | 799 | 837 | 840 | ±0 |
| `RDRAM_RND_1KB` | 2 | 1,024 | 930 | 930 | 930 | **930** | 939 | 1,057 | 1,160 | ±0 |
| `RDRAM_RND_2KB` | 4 | 2,048 | 1,091 | 1,090 | 1,092 | **1,091** | 1,120 | 1,273 | 1,399 | ±1 |
| `RDRAM_RND_4KB` | 8 | 4,096 | 1,491 | 1,492 | 1,492 | **1,492** | 1,517 | 1,688 | 1,783 | ±1 |
| `RDRAM_SEQ_512B` | 1 | 512 | 712 | 712 | 712 | **712** | 713 | 724 | 725 | ±0 |
| `TOP2_ENGRAM_SIM_512B` | 2 | 1,024 | 1,598 | 1,597 | 1,596 | **1,597** | 1,599 | 1,654 | 1,677 | ±1 |
| `RDRAM_RND_3SECT` | 3 | 1,536 | 1,057 | 1,057 | 1,057 | **1,057** | 1,075 | 1,216 | 1,388 | ±0 |
| `RDRAM_RND_7SECT` | 7 | 3,584 | 1,358 | 1,358 | 1,358 | **1,358** | 1,392 | 1,581 | 1,668 | ±0 |
| `RDRAM_RND_16KB` | 32 | 16,384 | 4,477 | 4,472 | 4,477 | **4,475** | 4,530 | 4,863 | 4,937 | ±3 |

> [!NOTE]
> Physical timing reproducibility is exceptional: across all 3 independent boots and 27,000 total profile reads, median timings replicated within **±0 to ±3 microseconds**.

---

## 3. PI DMA Contention Analysis (`MEASURED-PHYS`)

Measured immediately after 64 KiB PI DMA transfers saturating the PI bus at PWD=5 (1,000 trials each, 3 repeats):

| Profile | Uncontended p50 | Contended p50 (Run 1) | Contended p50 (Run 2) | Contended p50 (Run 3) | Contended Mean | Delta vs Uncontended |
|---|---:|---:|---:|---:|---:|---:|
| **512 B Read (1 sect)** | 793 µs | 799 µs | 799 µs | 797 µs | **800 µs** | **+7 µs (+0.9%)** |
| **1 KiB Read (2 sect)** | 930 µs | 928 µs | 928 µs | 928 µs | **942 µs** | **-2 µs (-0.2%)** |
| **4 KiB Read (8 sect)** | 1,492 µs | 1,490 µs | 1,489 µs | 1,488 µs | **1,522 µs** | **-3 µs (-0.2%)** |

**Conclusion on Contention:**
Hardware PI DMA contention has virtually zero impact on SD read latency. Because PI DMA transfers release the bus cleanly between DMA completion and subsequent command issue, the SD read controller initiates the physical SD bus transaction with negligible queueing delay.

---

## 4. Token-Step Streamed-FFN Overlap Benchmark (`MEASURED-PHYS`)

Evaluated with 25 full token steps per configuration across 3 runs, comparing:
1. Baseline streamed FFN PI DMA alone (at PWD=5).
2. Random unbatched SD reads ($H$ individual 512 B reads) interleaved between 64 KiB FFN slabs.
3. Sector-aligned batched SD reads ($S$ contiguous sectors covering $H$ 34 B rows) interleaved between FFN slabs.

### Case A: Small FFN Transfer (1,585,152 Bytes / 1.51 MiB, ~512→2048→512 SwiGLU)
- **Baseline FFN Alone:** 107.98 ms (107,978 µs) $\to$ **14.00 MB/s** throughput.

| Heads ($H$) | Batch Sectors ($S$) | Random Unbatched Added ms/tok | Batched Added ms/tok | Latency Reduction | Realized Overlap % |
|---:|---:|---:|---:|---:|---:|
| **$H = 8$** | 1 (512 B) | 6.93 ms (±0.06) | **0.98 ms** (±0.01) | **7.1x** | -21% (±2%) |
| **$H = 32$** | 3 (1,536 B) | 26.01 ms (±0.02) | **1.20 ms** (±0.02) | **21.7x** | -20% (±2%) |
| **$H = 37$** | 3 (1,536 B) | 29.95 ms (±0.07) | **1.17 ms** (±0.01) | **25.6x** | -16% (±1%) |
| **$H = 101$** | 7 (3,584 B) | 81.11 ms (±0.07) | **1.58 ms** (±0.01) | **51.3x** | -11% (±1%) |

### Case B: Large FFN Transfer (3,170,304 Bytes / 3.02 MiB, ~512→4096→512 SwiGLU)
- **Baseline FFN Alone:** 215.96 ms (215,956 µs) $\to$ **14.00 MB/s** throughput.

| Heads ($H$) | Batch Sectors ($S$) | Random Unbatched Added ms/tok | Batched Added ms/tok | Latency Reduction | Realized Overlap % |
|---:|---:|---:|---:|---:|---:|
| **$H = 8$** | 1 (512 B) | 8.23 ms (±0.01) | **0.99 ms** (±0.01) | **8.3x** | -23% (±1%) |
| **$H = 32$** | 3 (1,536 B) | 26.60 ms (±0.10) | **1.20 ms** (±0.01) | **22.2x** | -21% (±1%) |
| **$H = 37$** | 3 (1,536 B) | 30.54 ms (±0.10) | **1.19 ms** (±0.01) | **25.7x** | -17% (±2%) |
| **$H = 101$** | 7 (3,584 B) | 81.38 ms (±0.20) | **1.58 ms** (±0.02) | **51.5x** | -12% (±1%) |

---

## 5. Architectural Answers to Core Handoff Questions

### (a) Does real SD read latency match the 1.83 ms uncontended / 5.26 ms contended assumptions?
**No. Real hardware is vastly superior:**
- Uncontended 512 B reads take **793 µs** (not 1.83 ms).
- Heavy PI DMA contention at PWD=5 increases this to only **800 µs** (+0.9%).
- The prior 5.26 ms contention figure was a theoretical worst-case assumption that never manifests on physical hardware.

### (b) What is the realized overlap % when interleaving PI DMA at PWD=5 with SD reads?
**Realized overlap is ~0% (strictly speaking, slightly negative at $-11\%$ to $-25\%$):**
- The N64 RCP only has a single PI DMA channel. Both Cartridge SDRAM reads and MicroSD card reads share this single engine.
- As a result, streaming FFN weights and reading SD card sectors are serialized: total step time is additive ($T_{\text{ffn}} + T_{\text{sd}}$).
- The negative overlap reflects the small driver turnaround cost (~150 µs) to reconfigure PI timing and flush cache lines between switching directions.

### (c) How much added latency per token step does SD introduce for H = 8, 32, 37, 101?
- **Unbatched:** SD overhead scales linearly with $H$ at $\approx 0.8\text{ ms} \times H$, resulting in **7.0 ms** ($H=8$), **26.0 ms** ($H=32$), **30.0 ms** ($H=37$), and **81.1 ms** ($H=101$).
- **Batched:** Contiguous sector reads add only **0.98 ms** ($H=8$), **1.20 ms** ($H=32$), **1.17 ms** ($H=37$), and **1.58 ms** ($H=101$).

### (d) Does sector-aligned batching reduce per-row SD overhead?
**Yes, profoundly:**
- For $H=101$, unbatched reads introduce an unsustainable 81.1 ms penalty.
- Reading 7 sectors in a single multi-block request transfers all 105 rows in **1.36 ms**, adding only **1.58 ms/token** total to the step.
- This represents an **over 51-fold speedup**, proving that large-capacity Engram expert models can be served from MicroSD without stalling the 2.0 tok/s target.
