---
name: n64-rdram-floorplan-codesign
description: Use when budgeting, optimizing, simulating, or packing N64 RDRAM memory layouts, evaluating prospective model architectures against the 8 MiB Expansion Pak limit and 7.245 MiB (7,597,480 B) safety constraint, maximizing memory density, or generating C memory map headers.
---

# N64 RDRAM Floorplan & Co-Design Maximization

This skill guides architects, co-designers, and kernel engineers in budgeting, optimizing, and maximizing the physical 8 MiB RDRAM Expansion Pak on the Nintendo 64 for language model inference.

---

## 1. Physical Hardware Memory Hierarchy & Ceilings

The Nintendo 64 CPU (`MIPS VR4300`) with an Expansion Pak addresses **8,388,608 bytes (8.00 MiB)** of RDRAM.

### Memory Segments
- **KSEG0 (`0x80000000`–`0x807FFFFF`):** Direct-mapped, cached (32-byte cache line). All normal model weights, KV caches, and activations live here.
- **KSEG1 (`0xA0000000`–`0xA07FFFFF`):** Direct-mapped, uncached. Used for hardware memory canary checks (`UncachedAddr`) and hardware control registers.

### Hardware Ceilings & Floors
1. **Physical Ceiling (8.00 MiB / 8,388,608 B):** Hard hardware boundary. Exceeding this address triggers unrecoverable TLB misses or wraps around to 0.
2. **Safety High-Water Mark (7.245 MiB / 7,597,480 B / ~7.60 MB):** Authoritative high-water mark pinned by `video_stream_run3` and Libdragon OS heap invariants. **No architecture may exceed 7,597,480 bytes concurrently.**
3. **Reserved System Baseline (~338 KB):**
   - Boot vectors & exception handlers: `0x80000000`–`0x80000400` (1 KB)
   - Libultra / Libdragon kernel text, data, BSS, and heap: ~320 KB
   - Telemetry ring buffer & crash log capsule (`g_telemetry_ring`): 10,168 B
4. **Video Framebuffer (Optional, 122,880 B):** 256x240 @ 16bpp (5/5/5/1 RGB). Omitted in headless inference benchmarks.

---

## 2. Density Calculus: Maximizing RDRAM Utilization

To pack the largest possible neural network into 8 MiB, follow these density rules:

### A. Weight Matrix Compression (INT4 vs INT3 vs INT2)
- Weights are blocked into **8x64 tiles** with Q15 or FP32 scale factors:
  $$\text{Bytes} = \frac{\text{rows} \times \text{cols} \times \text{bits}}{8} + \left(\frac{\text{rows}}{8} \times \frac{\text{cols}}{64} \times 4\right)$$
- At INT4, 1,000,000 parameters require **508 KB** (effective 0.508 B/param).
- At INT3, 1,000,000 parameters require **383 KB** (effective 0.383 B/param).
- At INT2, 1,000,000 parameters require **258 KB** (effective 0.258 B/param).

### B. Vocabulary Head Tax & Factorization Rule
- **Full Tied INT4 Head (8192 x 512):** Requires **2,162,688 bytes (2.06 MiB)**.
  - *Warning:* Coexisting a 2.16 MB tied head with extensions (Engram v2 or Streamed FFN) exceeds 8 MiB and **crashes with OOM (8.41 MiB)**.
- **Factorized Low-Rank Head ($r=128$):**
  - $W_A$ (128 x 512 INT4) = 33,280 B
  - $W_B$ (8192 x 128 INT4) = 541,184 B
  - Total = **574,464 bytes (0.55 MiB)**.
  - *Net Savings:* **1.59 MB reclaimed**, enabling Engram v2 to fit comfortably with 362 KB headroom to 7.60 MB!

### C. KV Cache Scaling
- KV cache stores INT8 codes and FP32 group scales:
  $$\text{KV Bytes} = (\text{Layers} \times \text{KV Heads} \times \text{Context Len} \times \text{Head Dim} \times 2) + (\text{Layers} \times \text{KV Heads} \times \text{Context Len} \times 4 \times 2)$$
- At 3 layers, 2 heads, 64 dim:
  - 128 context: **104,448 B (102 KiB)**
  - 256 context: **208,896 B (204 KiB)**
  - 512 context: **417,792 B (408 KiB)**
  - 1024 context: **835,584 B (816 KiB)** (leaves +1.81 MB headroom in Config B!)

### D. Phased Arena Overlays (Knowledge FFN Squeeze)
- **Problem:** A 4096-dim streaming FFN slab requires **3,170,304 B (3.02 MiB)**. Pinning it concurrently with the vocabulary head (0.55 MB) reaches **7.79 MiB**, violating the 7.245 MiB (7,597,480 B) constraint.
- **Solution:** Phased overlaying. The FFN streaming buffer is only needed during layer computation (`P2C_EXT`). The vocabulary head is only needed during token projection (`P3_NORM_HEAD`, `P4_SAMPLE`). Overlaying them in the same physical arena brings the peak down to **7,106,488 B (6.78 MiB)**, safely below the 7.245 MiB (7,597,480 B) constraint!

---

## 3. Tool-Assisted Co-Design Workflows

Use [`codesign/tools/rdram_floorplan_visualizer.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/codesign/tools/rdram_floorplan_visualizer.py) to simulate and optimize layouts:

### Inspect Lead Architectures
```bash
# Print visual ASCII memory maps for all three candidate architectures
python3 codesign/tools/rdram_floorplan_visualizer.py --config all
```

### Explore Custom Prospective Models
Test any prospective architecture parameterization:
```bash
python3 codesign/tools/rdram_floorplan_visualizer.py --custom \
  --d-model 512 \
  --layers 3 \
  --loops 4 \
  --ffn 1536 \
  --context-len 256 \
  --head factorized_r128 \
  --engram
```
The tool reports exact byte allocations, headroom, and calibrated simulated latency (ms/token and tok/s).

### Solve Maximum Capacity Parameters
Find the exact hardware limits before violating 7.245 MiB (7,597,480 B):
```bash
# What is the maximum context length that fits?
python3 codesign/tools/rdram_floorplan_visualizer.py --solve max-context
# -> Solves to 1024 tokens (816 KB KV cache, 5.52 MB peak, +1.81 MB headroom)

# What is the maximum dense FFN dimension for resident core?
python3 codesign/tools/rdram_floorplan_visualizer.py --solve max-ffn
# -> Solves to 2048 dims (6.62 MB peak, 1.41 tok/s, +655 KB headroom)

# What is the maximum streaming FFN slab?
python3 codesign/tools/rdram_floorplan_visualizer.py --solve max-streaming-slab
# -> Solves to 4096 dims (3.05 MB slab, 6.78 MB peak, +491 KB headroom)
```

### Emit Production C Headers
Generate bit-exact C headers with static assertions for Libdragon builds:
```bash
python3 codesign/tools/rdram_floorplan_visualizer.py --config B --emit-c-header build/include/rdram_memory_map.h
```

---

## 4. Hardware Alignment Rules & Memory Invariants

Every buffer in RDRAM must adhere to strict hardware alignment rules:

| Interface | Alignment | Reason & Failure Mode |
|---|---|---|
| **CPU D-Cache** | **64 bytes** | VR4300 D-cache lines are 32 bytes. 64-byte alignment prevents false-sharing and DMA cache-line invalidation corruption. |
| **RSP SP DMA** | **16 bytes** | RSP Vector Unit (VU) instructions (`LLV`, `SLV`, `VMUDH`) load 128-bit aligned vector registers. Unaligned DMA raises RSP DMA alignment faults. |
| **PI DMA (Cart)**| **8 bytes** | SummerCart64 / N64 Peripheral Interface registers enforce 64-bit word alignment. |
| **Memory Canaries**| **64 bytes** | The RSP dot product result buffer (`DOT_BYTES` = 65,536 B) must be surrounded by 64 bytes of `0xA5` canaries on both sides. Checked in uncached space (`UncachedAddr`) after every GEMV. |

---

## 5. Architectural Decision Playbook

| Objective | Recommended Co-Design Choice | Memory Impact | Latency Impact |
|---|---|---|---|
| **Fit Engram v2 in RDRAM** | Factorized Head ($W_A, W_B$, $r=128$) | Saves **1.59 MB** (prevents 8.41 MiB OOM) | Neutral (+6.5 ms vs tied) |
| **Fit 4096-dim Streaming FFN** | Phased Arena Overlay | Saves **552 KB** concurrent footprint | 98.2% overlap (+115 ms compute) |
| **Double Context (128 -> 256)** | Safe under Config B | Adds **102 KB** to KV cache | +1.2 ms attention |
| **Quadruple Context (128 -> 512)** | Safe under Config B | Adds **306 KB** to KV cache | +4.8 ms attention |
| **Scale Dense FFN (1024 -> 1536)**| Safe under Config B / A | Adds **1.14 MB** weights | -0.27 tok/s (1.88 -> 1.61) |
| **Scale Dense FFN (1024 -> 2048)**| Maximum limit for Resident | Adds **2.28 MB** weights | -0.47 tok/s (1.88 -> 1.41) |
| **Scale Dense FFN (> 2048)** | **REJECTED** | Exceeds 7.245 MiB (7,597,480 B) constraint | OOM |
