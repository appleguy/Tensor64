# Codebase Audit: N64 RDRAM Budget & Memory Optimization Blueprint

**Date:** 2026-10-10  
**Author:** Senior HIL Co-Design Architect  
**Lane:** Lane M (Model Architecture) & Lane H (Hardware Execution)  
**Target Codebase:** `Tensor64/benchmarks/n64` (`t64_q1_decoder.c`, `falcon_decoder.c`, `bench.c`)  
**Hardware Baseline:** Nintendo 64 Expansion Pak (8 MiB RDRAM = 8,388,608 bytes)  

---

## 1. Executive Summary

To support **1.0 to 2.0 tokens/sec streaming** from the 64 MiB SummerCart64 cartridge, RDRAM must provide maximum headroom for:
1. **Large Streaming Ping-Pong DMA Slabs:** Buffering entire transformer layers (up to 1.4 MiB each) or multiple MoE expert matrices in flight.
2. **Resident Hot-Cache & Pipeline Buffers:** Holding factorized embedding projections, layer normalization weights, router gating networks, and frequently activated experts.

This audit analyzes the memory footprint of `t64_q1.elf` and the runtime heap in `benchmarks/n64/`. We identify **seven actionable optimization levers** that recover up to **$4.65\text{ MiB}$ of RDRAM**, expanding the streaming arena from $0.73\text{ MiB}$ to **$\ge 2.80\text{ MiB}$** while leaving **$\ge 4.0\text{ MiB}$** for resident caches and activations.

---

## 2. Current RDRAM Allocation Breakdown (`t64_q1.elf` Baseline)

In the current Q1 deployment (`t64_q1.elf`), RDRAM is allocated across static segments and dynamic heap structures as follows:

### 2.1 Static ELF Image (`t64_q1.map`)
| Section | Start Address | Size (Bytes) | Size (KiB) | Description |
| :--- | :---: | :---: | :---: | :--- |
| `.text` | `0x80000400` | 134,896 B | 131.7 KiB | CPU executable code, Libdragon, CRT startup |
| `.rodata` | `0x800212F8` | 24,416 B | 23.8 KiB | Read-only constants, string tables, lookup LUTs |
| `.data` | `0x80027288` | 10,448 B | 10.2 KiB | Initialized global/static variables |
| `.bss` | `0x80029F50` | 36,792 B | 35.9 KiB | Zero-initialized globals, telemetry buffers |
| **Total Static ELF** | `0x80000400` | **206,552 B** | **201.7 KiB** | **Static image occupies only 2.4% of RDRAM!** |

*Note:* Heap begins at `_end = 0x80032F08`. Unallocated RDRAM above the binary: **$8,182,056\text{ bytes} \approx 7.80\text{ MiB}$**.

---

### 2.2 Dynamic Heap Allocation in `t64_q1_decoder.c`
In the Q1 runtime, dynamic memory is consumed by:

| Buffer / Structure | Allocated In | Size (Bytes) | Size (MiB) | Analysis / Issue |
| :--- | :---: | :---: | :---: | :--- |
| `e->resident_buf` | Cached RDRAM | **4,990,000 B** | **4.76 MiB** | Pinned Embedding (2.13 MB) + Layers 0 & 1 (2.86 MB). Major bottleneck. |
| `e->mat_buf[0, 1]` | Cached RDRAM | **732,160 B** | **0.70 MiB** | Double buffer for largest matrix (`down_proj` 366 KB $\times$ 2). |
| `console_init()` Framebuffers | Cached RDRAM | **307,200 B** | **0.29 MiB** | Double-buffered 16bpp 320x240 display buffers. |
| KV Cache (`kv_k, kv_v, scales`) | Cached RDRAM | **172,032 B** | **0.16 MiB** | INT8 KV cache for 10 layers $\times$ 64 ctx $\times$ 2 heads. |
| Tokenizer Asset (`tok.offsets, pool`) | Cached RDRAM | **138,240 B** | **0.13 MiB** | 8192-vocab offset tables and raw string pool. |
| Activations (`x, normed, hidden, dots`) | Cached RDRAM | **122,880 B** | **0.12 MiB** | Working activation buffers for RSP GEMV. |
| Libdragon Heap / Malloc Overhead | Various | **65,536 B** | **0.06 MiB** | Chunk headers, alignment padding, fragmentation. |
| **Total Heap Consumed** | | **6,528,048 B** | **6.23 MiB** | |
| **Unused / Fragmented Headroom** | | **1,654,008 B** | **1.58 MiB** | Trapped between heap break and stack. |

---

## 3. Seven Levers to Free Up RDRAM

### Lever 1: Eliminate Pinned Resident Layers
- **Current State:** Layers 0 and 1 are statically pinned in `resident_buf` ($2 \times 1,431,040 = 2,862,080\text{ bytes}$).
- **Optimization:** Transition to pure streaming across all layers using the double-buffering arena.
- **Recovered RDRAM:** **$+\mathbf{2,862,080\text{ bytes}} \ (\mathbf{2.73\text{ MiB}})$.**

### Lever 2: On-Demand Embedding Vector DMA (or Factorized Projections)
- **Current State:** Full $8192 \times 512$ INT4 embedding table is resident ($2,097,152\text{ bytes} \approx 2.0\text{ MiB}$).
- **Optimization Options:**
  - *Option A (Single-Vector DMA on Demand):* In an autoregressive step, only ONE token ID is processed. Reading 1 vector ($256\text{ bytes}$) directly from Cartridge ROM at `cart_base + emb_offset + token_id * 256` takes **$24.5\ \mu\text{s}$** over the PI bus (0.002% of a 1-second step!).
  - *Option B (Factorized Embedding $d=128$):* Resident size is reduced to $524\text{ KB}$.
- **Recovered RDRAM:** **$+\mathbf{2,096,896\text{ bytes}} \ (\mathbf{2.00\text{ MiB}})$.**

### Lever 3: Decoupled & Tiled LM Head Argmax
- **Current State:** In Q1, the LM head was weight-tied to `e->emb_codes`, requiring the 2.13 MB table to stay resident for matrix multiplication.
- **Optimization:** Decouple the LM head. Evaluate the LM head in 4 or 8 streaming slabs using the existing streaming double buffer.
- **Recovered RDRAM:** Reuses the existing streaming slabs; **$0\text{ bytes}$ extra resident storage needed.**

### Lever 4: Direct ROM Indexing for Tokenizer Decoding
- **Current State:** `e->tok.offsets` (32 KB), `e->tok.lengths` (16 KB), and `e->tok.pool` (~90 KB) are `malloc`'d into RDRAM.
- **Optimization:** Keep the string pool in Cartridge ROM. During autoregressive generation, only ONE token is emitted per step. Look up the offset and length from a compact 16 KB binary index table and issue an 8-byte DMA to fetch the token's UTF-8 characters.
- **Recovered RDRAM:** **$+\mathbf{122,000\text{ bytes}} \ (\mathbf{0.12\text{ MiB}})$.**

### Lever 5: Display Buffer Optimization (Single-Buffer or Low-BPP Text Mode)
- **Current State:** `console_init()` allocates two 16bpp 320x240 framebuffers ($307.2\text{ KiB}$).
- **Optimization:** 
  - For headless benchmark runs: Disable console framebuffer entirely ($+307.2\text{ KiB}$).
  - For interactive assistant UI: Use a single 16bpp framebuffer ($+153.6\text{ KiB}$ savings) or a hardware tilemap console ($+300\text{ KiB}$ savings).
- **Recovered RDRAM:** **$+\mathbf{153,600\text{ to }307,200\text{ bytes}} \ (\mathbf{0.15\text{ to }0.29\text{ MiB}})$.**

### Lever 6: Unified Static Arena Allocator (Eliminate Heap Overhead)
- **Current State:** 14 separate calls to `memalign()` and `malloc()` create fragmentation and heap padding.
- **Optimization:** Replace dynamic `malloc` with a contiguous, cache-line-aligned arena `uint8_t t64_arena[ARENA_SIZE]` with fixed sub-slice pointers.
- **Recovered RDRAM:** **$+\mathbf{65,536\text{ bytes}} \ (\mathbf{0.06\text{ MiB}})$.**

### Lever 7: Rambus Device 1 Physical Bank Isolation
- **Architecture:** The N64 Expansion Pak adds Rambus Device 1 (`0x80400000` to `0x807FFFFF`).
- **Optimization:** Map the streaming double buffers (`mat_buf[0, 1]`) strictly inside Device 1. This prevents concurrent PI DMAs from colliding with CPU/RSP execution cache lines in Device 0, eliminating memory controller stalls and row-buffer precharge delays.

---

## 4. Post-Optimization RDRAM Balance Sheet

Applying Levers 1 through 6 yields the following target memory layout:

| Category | Size (KiB) | Size (MiB) | % of 8 MiB RDRAM |
| :--- | :---: | :---: | :---: |
| **Static ELF Binary** (`.text`, `.rodata`, `.data`, `.bss`) | 202 KiB | 0.20 MiB | 2.5% |
| **Libdragon Runtime & Interrupt Stacks** | 128 KiB | 0.12 MiB | 1.6% |
| **Display Framebuffer** (Single 16bpp 320x240) | 154 KiB | 0.15 MiB | 1.9% |
| **KV Cache & Activations** ($L=10, C=64$) | 295 KiB | 0.29 MiB | 3.6% |
| **Streaming Double-Buffer Arena** ($2 \times 1.4\text{ MB}$ slabs) | 2,862 KiB | 2.80 MiB | 34.9% |
| **Resident Hot Cache / Expert Arena / Router** | 4,200 KiB | 4.10 MiB | 51.3% |
| **Safety Headroom & Alignment Margin** | 347 KiB | 0.34 MiB | 4.2% |
| **Total N64 RDRAM** | **8,192 KiB** | **8.00 MiB** | **100.0%** |

**Outcome:** The streaming double-buffer arena is expanded by **$4\times$** (from $0.73\text{ MiB} \to 2.80\text{ MiB}$), allowing an entire layer to stream in a single continuous DMA burst, while providing **$4.10\text{ MiB}$** of dedicated resident space for caching frequently routed MoE experts!
