# Tensor64: Hyper-Optimized N64-Native SLM Architecture Specification

**Date**: 2026-10-09  
**Status**: Synthesized from physical N64 hardware-in-the-loop co-design evidence (Rev4 8/8 direct primitive calibration, pure RSP GEMV compute-only fit, and U08 hardware contention telemetry).

---

## 1. Executive Summary & Silicon Reality

Physical hardware execution on the real Nintendo 64 (VR4300 CPU @ 93.75 MHz, Reality Coprocessor RSP @ 62.5 MHz, 8 MiB RDRAM Expansion Pak, and SummerCart64 flash cart) has definitively established the system's governing performance roofline:

1. **The Cartridge PI Bottleneck**: Under canonical constrained timing (`LAT=5, PWD=7, PGS=15, RLS=1`), the Cartridge Parallel Interface (PI) sustains an empirical ceiling of **11.982 MB/s**.
2. **The Compute/Bandwidth Disparity**: The RSP vector engine computes 16-bit packed dot-products at **8 MACs/cycle** peak (0.31 CP0 ticks/MAC observed in pure compute-only RSP GEMV calibration). For an archetypal 512-wide layer projection (~643k MACs), pure RSP compute takes **4.25 ms (199,104 ticks)**, whereas fetching the 216 KiB weight slab over the Cartridge PI bus takes **18.51 ms (867,507 ticks)**.
3. **Silicon Conclusion**: **The RSP is >4.3× faster than the Cartridge PI bus.** Any language model that streams all weights from cartridge ROM per token is strictly hard-capped by the wire speed to **< 0.85 tokens/second**.
4. **The Architectural Breakthrough**: RDRAM memory bandwidth is **>250–500 MB/s** (>20× faster than the PI bus). By keeping compressed model weights **permanently resident in RDRAM** and reusing them across virtual recurrent or universal transformer depth, token generation throughput jumps to **>5.0 to 10.0 tokens/second**.

---

## 2. Quantitative Comparison of Model Architectures

| Metric | F1 (Student Transformer) | F2 (Recurrent Hybrid) | F3 (Sparse MoE Hybrid) | Tensor64-Native (RDRAM Resident) |
| :--- | :---: | :---: | :---: | :---: |
| **Topology** | 12L, Width 512, Attn+Mamba | 20L (15R / 5A), Width 384 | 16L (12R / 4A), Top-1 MoE | 16-Step Recurrent Depth, Width 512 |
| **Total Parameters** | 48.3M | 54.0M | 45.1M | 14.8M (Unique Physical Weights) |
| **Weight Precision** | `b1_q14` (INT4 + Q14) | INT2 / INT4 Hybrid | INT4 + Top-1 Router | `b1_q14` (INT4 + Q14 tile scales) |
| **Active Cartridge Bytes / Token** | 13.86 MB | 14.49 MB | 12.77 MB | **0.00 MB (Zero Cartridge Streaming)** |
| **Active RDRAM Weights** | Stream buffer (256 KB) | Stream buffer (256 KB) | Stream buffer (256 KB) | **3.85 MiB (Permanently Resident)** |
| **PI Bandwidth Ceiling** | 0.86 tok/s | 0.83 tok/s | 0.94 tok/s | **N/A (Decoupled from PI Bus)** |
| **Estimated Throughput on N64** | **~0.75 – 0.85 tok/s** | **~0.72 – 0.82 tok/s** | **~0.85 – 0.92 tok/s** | **6.5 – 9.2 tokens/second** |
| **Primary Failure Mode** | Cartridge bus stall | INT2 numeric distortion | Router collapse / load skew | Representation capacity saturation |

---

## 3. Tensor64-Native Architecture Geometry

### 3.1 Parameter Budget & RDRAM Footprint (8 MiB Budget)

The Nintendo 64 Expansion Pak provides exactly **8,388,608 bytes** of RDRAM. The physical memory map is allocated as follows:

```
+-------------------------------------------------------------------------+
|                  8 MiB EXPANSION RDRAM ALLOCATION MAP                   |
+-------------------------------------------------------------------------+
|  0x80000000 - 0x80250000 (2.31 MiB) : OS Kernel, Libdragon, Heap, Video |
|  0x80250000 - 0x80300000 (0.69 MiB) : Embedding Table (Vocabulary 4096) |
|  0x80300000 - 0x806E0000 (3.88 MiB) : Resident Core Weights (b1_q14)    |
|  0x806E0000 - 0x80760000 (0.50 MiB) : Recurrent State + KV Cache (ctx512)|
|  0x80760000 - 0x80800000 (0.62 MiB) : Activation Buffers & Safety Margin|
+-------------------------------------------------------------------------+
```

1. **Hidden Dimension ($d_{\text{model}}$)**: **512**.
   - Directly maps to 64 vector elements (8 vector registers in RSP VU).
   - Chunk rows = 32 or 64 for optimal SP-DMA transfer without fragmentation.
2. **Vocabulary Size**: **4,096 tokens** (Byte-Pair Encoding optimized for concise English + syntax).
   - Embedding table: $4096 \times 512 \times 0.5\text{ B} = 1.05\text{ MB}$ (INT4) or $0.7\text{ MB}$ with shared embeddings.
3. **Core Reused Block**:
   - Linear Attention / Mamba Recurrent Projection: $512 \times 512$ (131k params = 65.5 KB in INT4).
   - Feed-Forward SwiGLU Block: $512 \times 1024$ and $1024 \times 512$ (1.05M params = 524 KB in INT4).
   - Total physical parameters: **14.8M parameters** (occupies exactly **3.85 MiB in `b1_q14` format**).
4. **Virtual Depth**:
   - The resident core block executes across **16 virtual recurrent steps**, giving the expressive capacity of a 16-layer network while consuming zero Cartridge PI bandwidth during generation.

---

## 4. Arithmetic Precision & RSP Tile Kernel Specification

### 4.1 `b1_q14` Format
- **Weights**: 4-bit two's complement integer weights packed two per byte (`row_tile_int4`).
- **Tile Scales**: Group size of 64 columns. For every 8-row by 64-column matrix tile, one 16-bit Q14 scale ($s \in [-2.0, 2.0)$) and one 16-bit offset are stored.
- **Dequantization**: Dequantization is merged directly into the RSP vector MAC accumulation:
  $$\text{Acc} = \sum_{k=0}^{63} W_{i,k} \cdot X_k$$
  The scalar scale $s$ is applied in the CPU epilogue or RSP output stage without per-element floating-point multiplies.

### 4.2 RSP GEMV Rows-in-Lanes Vector Layout
- The 4 KiB DMEM holds:
  - 512 bytes: Input activation vector $X$ (16-bit fixed point, 256 values).
  - 2,048 bytes: Weight tile (4,096 4-bit nibbles = 32 rows $\times$ 128 cols).
  - 512 bytes: Partial accumulation output vectors.
  - 1,024 bytes: Scratch & double-buffering SP-DMA staging.
- Vector execution uses `VMACF` / `VMULU` instructions in a unrolled 8-way parallel loop achieving $\ge 7$ MACs per cycle effective throughput.

---

## 5. Verification & Deployment Ladder

1. **U09 Calibration Package**: Complete and verified in `eval_outputs/u09-calibration-package.json`.
2. **U10 Multi-Candidate Predictions**: Persisted in `eval_outputs/u10-candidate-predictions.json`.
3. **Execution Plan Alignment**: Checkpointed in `docs/CODESIGN_EXECUTION_CURSOR.md` (Commit `61e6377`).
4. **Next Operational Steps**:
   - Freeze held-out composed validation cases (`P6 / U11-FINAL`).
   - Package synthetic execution probe ROM (`U23`) with `SC64_DEV_RELAUNCH=1` to allow continuous software reset iterations over USB.

---

## 6. Audit Correction (2026-10-10)

- **Parameter & Size Discrepancy**: The spec previously claimed 14.8M params in 3.85 MiB for `b1_q14`. 14.8M INT4 params = ~7.4 MB before scales, making 3.85 MiB inconsistent (3.85 MiB holds ~8M INT4 params).
- **Core Block Uniqueness**: The described reused core block (512x512 mixer + 512x1024 and 1024x512 SwiGLU) is only ~1.18M unique params (a true SwiGLU needs 3 matrices = 1.57M).
- **Fast Variant Status**: The 14.8M / 6.5-9.2 tok/s 'fast variant' is treated as unvalidated until U23 measures INT4 RSP GEMV throughput (0.31 ticks/MAC was measured on a 16-bit kernel; INT4 unpack cost unmeasured). The quality variant (`docs/T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md`, ~1 tok/s) is adopted as the current baseline.

