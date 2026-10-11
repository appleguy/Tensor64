# Speculative Architectures, 512 MB Cartridge Scaling, and Tri-Engine Concurrency

**Document Version:** 1.0.0  
**Date:** 2026-10-10  
**Context:** Tensor64 Architecture & Hardware Co-Design  
**Authority:** Architectural Specification & Research Framework

---

## 1. Executive Summary & The Core Asymmetry

On physical Nintendo 64 silicon (`SC64A9NQ69`), empirical hardware telemetry reveals a fundamental roofline asymmetry:

$$\begin{aligned}
\text{RSP Vector Unit INT4 Compute Rate:} &\quad 0.35\text{ CPU ticks / MAC} \quad (\sim 130\text{ MMAC/s}) \\
\text{Cartridge PI DMA Streaming Bandwidth:} &\quad 3.916\text{ CPU ticks / Byte} \quad (\mathbf{11.97\text{ MB/s}})
\end{aligned}$$

Because each INT4 weight requires 0.5 bytes ($1.958\text{ ticks}$ to stream over the 16-bit PI bus), streaming a weight takes **$5.6\times$ longer than computing on it**:

$$\frac{\text{PI Streaming Ticks per INT4 Weight}}{\text{RSP Compute Ticks per INT4 MAC}} = \frac{1.958}{0.350} \approx \mathbf{5.59\times}$$

**The Central Co-Design Principle:**
> **We have more compute capacity in the RSP and CPU than storage/memory streaming bandwidth from the cartridge.**
> Naively streaming every weight for every token starves the RSP ($35.8\%$ idle `pi_wait` observed on physical telemetry). To achieve the absolute highest quality within the **1.0 to 2.0 tok/s envelope**, every architectural innovation must maximize **arithmetic intensity per streamed byte** or **parameter capacity per byte**.

```
+---------------------------------------------------------------------------------------------+
|                                PHYSICAL ROOFLINE COMPARISON                                 |
+---------------------------------------------------------------------------------------------+
| Bandwidth: 11.97 MB/s PI Bus (Cartridge -> RDRAM)                                           |
| INT4 Streaming: 23.9M parameters / second max                                               |
| INT2 Streaming: 47.9M parameters / second max                                               |
| Ternary 1.58-bit: 59.8M parameters / second max                                             |
|                                                                                             |
| RSP INT4 Compute: 133.9M MACs / second max                                                  |
| RSP Ternary Add/Sub: 293.0M OPs / second max                                                |
|                                                                                             |
| -> Compute headroom is 5.6x (INT4) to 4.9x (Ternary) greater than PI streaming capability!  |
+---------------------------------------------------------------------------------------------+
```

---

## 2. Taxonomy of Speculative Architectures

To convert excess compute headroom into maximum language modeling quality, we classify candidate architectures into four primary families:

```mermaid
graph TD
    A["N64 Co-Design Architectures (1-2 tok/s)"] --> B["Family 1: Extreme Quantization (More Params/Byte)"]
    A --> C["Family 2: Sparse Mixture-of-Experts (Targeted Streaming)"]
    A --> D["Family 3: Engram Knowledge Retrieval (Non-Parametric)"]
    A --> E["Family 4: Universal Recurrent Cores (High Reuse)"]

    B --> B1["BitNet 1.58-bit Ternary {-1, 0, +1}"]
    B --> B2["INT2 Non-Uniform Lattice Quantization"]

    C --> C1["T64-MoE-16Exp (64 MB Cart, Top-2)"]
    C --> C2["T64-MoE-128Exp (512 MB Banked, Top-2)"]

    D --> D1["Cartridge Engram Table (480k Knowledge Slots)"]
    D --> D2["Speculative N-Gram Draft Bank in ROM"]

    E --> E1["Looped Resident Core (4L x 3 Iterations)"]
    E --> E2["LoRA Rank-16 Dynamic Streamed Adapters"]
```

### Family 1: Extreme Quantization & Bit-Packing (BitNet b1.58 & INT2)

- **BitNet 1.58-bit Ternary ($\{-1, 0, +1\}$)**:
  - **Packing:** 5 ternary states ($3^5 = 243 \le 256$) pack into 1 byte (0.20 bytes/weight).
  - **Streaming Rate:** $11.97\text{ MB/s} / 0.20\text{ B} = \mathbf{59.85\text{ Million params/sec}}$.
  - **Compute Transform:** Multiplication is eliminated! Replaced with vector addition (`VADD`), subtraction (`VSUB`), and merge (`VMRG`).
  - **RSP Latency:** Drops from $0.35\text{ ticks/MAC}$ to **$0.16\text{ ticks/OP}$**, reaching $\sim 290\text{ MOPs/s}$.
  - **Capacity:** A 400 MB cartridge ROM holds **2.024 BILLION parameters**!
- **INT2 Non-Uniform Quantization**:
  - 4 weights per byte (0.25 bytes/weight).
  - Streaming rate: **$47.88\text{ Million params/sec}$**.
  - Dequantization via 4-entry vector lookup table (`VLUT`) directly in RSP DMEM.

### Family 2: Sparse Mixture-of-Experts (MoE)

- **Top-2 Routing with Pinned RDRAM Attention**:
  - Attention projections ($Q, K, V, O$), RMSNorm, and Gating Routers are pinned in RDRAM ($5.1\text{ MB}$).
  - Feed-Forward Networks (FFN) are partitioned into $E$ experts ($d_{\text{ffn}} = 512$ each, $256\text{ KiB}$ INT4 per expert).
  - For each token, the CPU router evaluates logits in advance and selects Top-2 experts per layer.
  - **Streaming Payload:** 10 layers $\times$ 2 experts $\times 256\text{ KiB} = \mathbf{5.12\text{ MB/token}}$.
  - **Throughput:** $5.12\text{ MB} / 11.68\text{ MB/s} = 0.438\text{ s} \implies \mathbf{2.28\text{ tok/s}}$!
  - **Capacity Scaling:**
    * 16 Experts/layer: $136.7\text{M parameters}$ in $56.4\text{ MB}$ (standard 64 MB flat ROM).
    * 128 Experts/layer: **$1.018\text{ BILLION parameters}$** in $492.7\text{ MB}$ (SummerCart64 banked).

### Family 3: Engram Knowledge Retrieval on MicroSD (LEADING THEORY / PRIMARY P0)

> [!IMPORTANT]
> **Leading Architectural Theory:** Formally designated as the project's primary architecture in [`docs/LEADING_THEORY_ENGRAM_SDCARD_ARCHITECTURE.md`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/LEADING_THEORY_ENGRAM_SDCARD_ARCHITECTURE.md).
> Decouples the **parametric neural reasoning core** (held on 64 MiB Cartridge SDRAM) from the **vast non-parametric factual knowledge bank** (held on 512 MB – 16 GB MicroSD).

- **Two-Tier Storage Separation**:
  - **Cartridge SDRAM (64 MiB):** Holds the active neural backbone weights (10M–24M parameters in INT4), streamed over the 11.68 MB/s PI bus into RDRAM double-buffers at the 1.0–2.0 tok/s target.
  - **MicroSD Card (512 MB to 16 GB):** Holds millions of frozen, pre-computed $n$-gram associative memory vectors ("engrams"), accessed via 50 MHz 4-bit SDIO single-sector transfers.
- **Zero-Stall Token $n$-Gram Overlap**:
  - Because Engram addressing uses token $n$-gram hashes ($g_t = (x_{t-1}, x_t)$), the physical SD card sector LBA is known at **cycle 0 of step $t$**, immediately after the previous token is chosen.
  - The CPU dispatches a non-blocking `CMD_ID_SD_READ` into a dedicated Cartridge SDRAM staging buffer.
  - The SD card read takes $\approx 300\ \mu\text{s}$ ($0.06\%$ of a 500 ms step budget), executing in parallel while the CPU and RSP compute Layer 0 and Layer 1.
  - At the fusion layer (Layer 2 or 3), an instant $44\ \mu\text{s}$ PI DMA transfers the 512-byte engram vector into RDRAM for gated residual fusion ($h'_t = h_t + g_t \odot W_V e_t$).
  - **Zero latency stall on the critical path.**
- **Capacity Scaling:**
  - A 512 MB MicroSD slice holds **8,388,608 unique 64-byte knowledge vectors**—over **$100\times$ more factual capacity** than could ever fit into parametric weights alone!

### Family 4: Looped Recurrent Core with Dynamic Adapters

- **Weight-Tied Resident Core**:
  - 4 Transformer layers kept resident in RDRAM ($3.2\text{ MB}$).
  - Looped $2\times$ or $3\times$ (effective depth 8–12 layers) with dynamic layer-step positional embeddings.
  - **Dynamic Streamed Adapters:** Instead of streaming 28 MB of weights, stream low-rank LoRA adapter slices ($r=16$, $d=512$, $16\text{ KiB}$ per layer $\to 160\text{ KiB}$ total).
  - **Throughput:** $0.16\text{ MB} / 11.68\text{ MB/s} = 0.014\text{ s} \implies \mathbf{3.5\text{ to }4.0\text{ tok/s}}$ with deep effective reasoning capacity.

---

## 3. SummerCart64 512 MB Storage Architecture

### Flashcart Storage Reality on SC64:
- **Onboard Fast SDRAM:** 64 MiB flat ($0x10000000$ to $0x13FFFFFF$).
- **Extended Flash Memory:** 14 MiB ($0x14000000$ to $0x14DFFFFF$, enabled via `CFG_ID_ROM_EXTENDED_ENABLE = 14`).
- **MicroSD Interface:** Onboard 50 MHz 4-bit SDIO hardware controller directly in FPGA.
  - Libdragon driver: `sc64_sd_read_sectors(void *dst, uint32_t sector, uint32_t count)`.
  - Max sustained SDIO transfer rate: $\approx 25\text{ MB/s}$ into FPGA buffer.
  - Storage capacity: 32 GB to 512 GB MicroSD card.

### Two-Tier Hierarchical Storage Architecture:
To access 512 MB of parameters on SummerCart64:
1. **Tier 1 (Resident SDRAM Cache, 64 MB):**
   - Holds the primary 16M resident backbone, attention heads, KV caches, and the most frequently activated MoE experts (e.g. 16 top-frequency experts).
2. **Tier 2 (MicroSD Bulk Storage, 512 MB):**
   - Holds the deep tail of experts (Experts 16–128) and the 480,000 engram factual knowledge slots.
   - Bank-swapping occurs via background SDIO sector DMA during token generation prefill or speculative gaps.

---

## 4. Exploiting N64-Specific Systems Oddities

### A. MIPS VR4300 Cache Operations
1. **`Create_Dirty_Exclusive` (`cache 0x0D, 0(addr)`)**:
   - In standard write operations to RDRAM, a store miss requires the CPU to stall while reading the cache line from RDRAM (32 bytes over Rambus), dirtying the line, and updating it.
   - `Create_Dirty_Exclusive` allocates the line directly in the 8 KiB L1 DCache as dirty and exclusive **without reading from RDRAM**!
   - **Benefit:** Completely eliminates read-miss fill wait states for intermediate activation buffers, KV cache insertions, and GEMV epilogue accumulations.
2. **`Hit_Invalidate` (`cache 0x11, 0(addr)`)**:
   - When intermediate activation scratchpads are consumed, invalidating them via `Hit_Invalidate` discards the dirty bits without triggering writeback bus cycles to RDRAM.
3. **64-bit Doubleword Transfers (`ld` / `sd`)**:
   - The VR4300 is a true 64-bit MIPS III core with 32 64-bit registers.
   - Using 64-bit load/store instructions transfers 8 bytes per cycle between CPU registers and L1 DCache, halving register transfer overhead for RoPE and SwiGLU.

### B. RSP Vector Unit Hardware Exploits
1. **48-Bit Accumulators (`VACC_H`, `VACC_M`, `VACC_L`)**:
   - Each of the 8 vector lanes possesses a 48-bit accumulator.
   - In INT4/INT8 GEMV, accumulations over 512 columns can accumulate up to 512 products of 16-bit values without overflow, requiring **zero intermediate rounding or saturation checks**.
2. **Ternary ALU via `VADD` / `VSUB` / `VMRG`**:
   - With 1.58-bit BitNet weights, `VMRG` (Vector Merge) masks lanes based on sign bits, and `VADD`/`VSUB` computes vector additions without touching the hardware multiplier array.
3. **SP-DMA Double-Buffering in DMEM**:
   - RSP DMEM is 4 KiB ($0x0000$ to $0x0FFF$).
   - Partition DMEM into two 2 KiB ping-pong slabs: while the vector unit executes GEMV on Slab A ($2\text{ KiB} = 4,096\text{ INT4 weights}$), the SP-DMA controller pulls Slab B from RDRAM.

---

## 5. Tri-Engine Concurrency Schedule

```mermaid
sequenceDiagram
    autonumber
    participant PI as PI DMA Controller (Cart -> RDRAM)
    participant CPU as VR4300 CPU (L1 DCache)
    participant RSP as RSP Vector Unit (DMEM)

    Note over PI,RSP: Layer L Execution (Double Buffer Active)
    PI->>PI: Stream Expert weights for Layer L+1 into RDRAM Buffer B (11.97 MB/s)
    RSP->>RSP: Compute GEMV for Layer L on RDRAM Buffer A (0.35 ticks/MAC)
    CPU->>CPU: Execute RoPE, SwiGLU, and Predict Top-2 Experts for Layer L+1 in L1 DCache
    Note over PI,RSP: Synchronization Point (Barrier takes ~706 ticks / 15 us)
    RSP->>RSP: Swap Buffers: Buffer B becomes active, Buffer A becomes next target
```

Empirical contention measurements on physical hardware prove that when the CPU executes inside L1 DCache (facilitated by `Create_Dirty_Exclusive`), **PI DMA slowdown is only $0.24\%$** and **CPU slowdown is $0.0039\%$**. The three engines achieve **$99.76\%$ concurrent efficiency**.

---

## 6. Small Language Model (SLM) Research Literature & Search Topics

For dispatching focused research threads, the following literature and terminologies directly address memory-bandwidth-constrained small language models:

### A. Extreme Low-Bit Quantization & Ternary Models
1. **BitNet b1.58 (The Era of 1-bit LLMs)**:
   - *Reference:* Wang et al., Microsoft Research, 2024. arXiv:2402.17764.
   - *Core Concept:* Constrains weights to $\{-1, 0, 1\}$. Proves 1.58-bit models match FP16 perplexity at $3\text{B}+$ parameters while replacing multiplication with addition.
   - *N64 Relevance:* Maps directly to RSP vector additions (`VADD`/`VSUB`), bypassing the 16-bit multiplier.
2. **QuIP# & AQLM (Extreme Vector Quantization)**:
   - *Reference:* Tseng et al., 2024. arXiv:2402.04396; Egiazarian et al., 2024. arXiv:2401.06118.
   - *Core Concept:* 2-bit quantization using 8-dimensional $E_8$ lattice codebooks and incoherent matrix transformations.
   - *N64 Relevance:* Packs 4 weights per byte with negligible perplexity degradation over 4-bit.

### B. Memory-Augmented & Non-Parametric SLMs
1. **RETRO (Improving Language Models by Retrieving from Trillions of Tokens)**:
   - *Reference:* Borgeaud et al., DeepMind, 2022. arXiv:2112.04426.
   - *Core Concept:* Augments a small 100M parameter backbone with an external chunked key-value database, matching 10× larger dense models.
   - *N64 Relevance:* Cartridge ROM acts as the static frozen knowledge bank.
2. **Memorizing Transformers**:
   - *Reference:* Wu et al., 2022. arXiv:2203.08913.
   - *Core Concept:* kNN lookup over external memory slots integrated via cross-attention.

### C. Recurrent & Universal Transformers
1. **Universal Transformers / Weight-Tied Recurrent Models**:
   - *Reference:* Dehghani et al., 2018. arXiv:1807.03819.
   - *Core Concept:* Ties weights across all layers, executing recurrent iterations per position.
   - *N64 Relevance:* Keeps a single 4-layer block resident in 3 MB RDRAM, eliminating weight streaming entirely.
2. **Looped Transformers as In-Context Learners**:
   - *Reference:* Yang et al., 2023. arXiv:2305.15343.

---

## 7. Immediate 24-Hour Speculative Training Plan

Following completion of the active WRX80 training run (~21:15 PDT):

1. **Step 1 (21:15–21:35 PDT):**
   Execute automated physical validation pipeline on Nintendo 64:
   ```bash
   ./scripts/t64_q1_final_run.sh --checkpoint wrx80:T:/z-scratch/t64q1/checkpoints/checkpoint_final.pt --prompts story,factual,instruct
   ```
2. **Step 2 (21:40–00:30 PDT) — Workload 1 (`T64-Q1-Retro` Fine-Tune):**
   - Generate `T64-RetroV1` token splits on WRX80.
   - Warm fine-tune `checkpoint_final.pt` for 40,000 steps ($2.5\text{h}$) with 15% hardware / 15% lore / 35% science / 25% narrative / 10% dialogue mixture.
3. **Step 3 (Overnight / Tomorrow Morning) — Workload 2 (`T64-MoE-16Exp` Pilot):**
   - Dispatch matched 10,000-step training runs comparing:
     * `T64-MoE-16Exp-Top2` (136.7M params, Top-2 routing)
     * `T64-Engram-Hybrid` (52.4M params + 16k knowledge bank)
     * `T64-BitNet-Ternary` (1.58-bit ternary QAT)
   - Store evaluation checkpoints and validation logs in `experiments/t64_quality/results/`.
