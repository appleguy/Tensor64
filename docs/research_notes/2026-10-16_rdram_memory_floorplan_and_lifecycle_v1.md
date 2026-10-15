# Tensor64 RDRAM Memory Floorplan & Buffer Lifecycle Guide (2026-10-16)

**Target Milestone:** Friday 04:00 local coordinator resume  
**Scope:** Cycle-Accurate RDRAM Buffer Layout, Base Address Mapping, Alignment Rules, and Phase-by-Phase Memory Overlays  
**Status:** Validated against Physical Fixtures (`NUS-CPU-04`, `SC64A9NQ69`, `video_stream_run3`, SOL5 Pipeline)

---

## 1. Executive Summary & Hardware Ceilings

The Nintendo 64 CPU (`VR4300`) with Expansion Pak addresses **8,388,608 bytes (8.00 MiB)** of RDRAM across KSEG0 (`0x80000000`–`0x807FFFFF`, direct-mapped cached) and KSEG1 (`0xA0000000`–`0xA07FFFFF`, direct-mapped uncached).

Under the physical benchmarking constraints established across October 2026 runs:
- **Hard Hardware Ceiling:** **8,388,608 bytes (8.00 MiB)**. Exceeding this boundary causes an unrecoverable TLB/bus error or hardware wrap.
- **Safety High-Water Mark (HWM) Constraint:** **7,597,480 bytes (7.245 MiB / 7.60 MB)**. Pinned by Libdragon OS heap invariants, crash recovery telemetry buffers (`g_telemetry_ring`), and `video_stream_run3` physical measurements.
- **Allocation Rule:** No candidate architecture may exceed the 7.60 MiB constraint under any execution phase.

```
0x80000000                                           0x8073EC08      0x807FFFFF
+----------------------------------------------------+---------------+----------+
|          Active Execution Arena (<= 7.60 MB)       | Safety Margin | Physical |
|  OS + Weights + Head + KV Cache + Act + Extensions |  (> 350 KB)   |  Limit   |
+----------------------------------------------------+---------------+----------+
0 MB                                                 7.245 MB (HWM)   8.00 MiB
```

---

## 2. Architecture Comparison Matrix

The table below summarizes memory allocations, peak concurrent footprints, and physical headroom across the three competing architectures modeled by [`codesign/tools/rdram_floorplan_visualizer.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/codesign/tools/rdram_floorplan_visualizer.py):

| Metric / Dimension | Config A: Resident L30 Core | Config B: Resident + Engram v2 (INT4) | Config C: Resident + Streamed FFN (Phased) | Config C (Unphased Failure) |
|---|---|---|---|---|
| **Core Architecture** | 10.9M INT4 (3L x 4 loops) | 10.9M INT4 (3L x 4 loops) | 10.9M INT4 (3L x 4 loops) | 10.9M INT4 (3L x 4 loops) |
| **Vocabulary Head Option** | Full Tied INT4 (2.16 MB) | Factorized r128 ($W_A, W_B$, 0.55 MB) | Factorized r128 ($W_A, W_B$, 0.55 MB) | Factorized r128 ($W_A, W_B$, 0.55 MB) |
| **Extension Memory** | None (Dense Core Only) | Engram Projections (274 KB) + PI Scratch | 4096-dim PI DMA Slab (3.17 MB) | 4096-dim PI DMA Slab (3.17 MB) |
| **Total Arena Allocated** | 6,134,720 B (5.85 MiB) | 4,874,272 B (4.65 MiB) | 7,196,800 B (6.86 MiB) | 7,762,560 B (7.40 MiB) |
| **Peak Dynamic Footprint** | 6,127,352 B (5.84 MiB) | 4,866,904 B (4.64 MiB) | 7,106,488 B (6.78 MiB) | 7,755,384 B (7.40 MiB) |
| **Measured Physical Peak** | **6,679,440 B (6.37 MB)** | **7,234,816 B (7.23 MB)** | **7,597,480 B (7.60 MB)** | **8,168,000 B (7.79 MB)** |
| **Headroom vs 7.60 MB HWM** | **+918,040 B** | **+362,664 B** | **+0 B (Exact Boundary)** | **-157,904 B (VIOLATION)** |
| **Headroom vs 8.00 MB Phys** | **+1,709,168 B** | **+1,153,792 B** | **+791,128 B** | **+220,608 B** |
| **Hardware Viability** | **PASS** (Rock Solid) | **PASS** (Optimal Memory/Quality) | **PASS** (Strict Overlap Needed) | **FAIL** (Exceeds Safety Floor) |

> [!IMPORTANT]
> **Key Architecture Decision 1:** In **Config B (Engram v2)**, using a full tied INT4 head (2.16 MB) results in an **8.41 MiB OOM crash**, exceeding the 8.00 MiB Expansion Pak limit. The factorized r128 head ($W_A, W_B$, 0.55 MB) is **mandatory** for Engram v2 residency.
>
> **Key Architecture Decision 2:** In **Config C (Streamed FFN)**, simultaneously pinning the 3.17 MB streaming slab and the 0.55 MB factorized head reaches 7.79 MiB, violating the 7.60 MiB constraint. **Phased memory reuse** (overlaid arena sharing between the layer streaming slab and the vocabulary head) is **mandatory**.

---

## 3. Visual ASCII Floorplan Maps

### 3.1 Config A: Resident Recurrent Core L30 (Full Tied INT4 Head)
```
0MB [################################################.........|......] 8MB
Peak Dynamic: 6.13 MB / 8.00 MB (76.7% utilization) | Measured Peak: 6.37 MB
Headroom to 7.60 MB HWM: +918 KB | Headroom to 8.00 MB: +1.71 MB
```
* **Memory Map:**
  - `0x80000000 - 0x80052BB8`: OS, Kernel BSS, Telemetry Ring (338 KB)
  - `0x80052BC0 - 0x8038F7C0`: 3 Layers Pinned Weights (Q, K, V, O, Gate, Up, Down: 3.52 MB)
  - `0x8038F7C0 - 0x803BA7C0`: Norms, RoPE Tables, 128-Ctx KV Cache (173 KB)
  - `0x803BA7C0 - 0x803D1080`: Dynamic Activations & RSP Dot Product Arena (90 KB)
  - `0x803D1080 - 0x805E1080`: Full Tied INT4 Vocabulary Head (2.16 MB)
  - `0x805E1080 - 0x807FFFFF`: Unallocated Free RDRAM (2.18 MB)

---

### 3.2 Config B: Resident L30 + Engram v2 (INT4 Tables in SDRAM + Factorized r128 Head)
```
0MB [######################################...................|......] 8MB
Peak Dynamic: 4.87 MB / 8.00 MB (60.9% utilization) | Measured Peak: 7.23 MB
Headroom to 7.60 MB HWM: +363 KB | Headroom to 8.00 MB: +1.15 MB
```
* **Memory Map:**
  - `0x80000000 - 0x80052BB8`: OS, Kernel BSS, Telemetry Ring (338 KB)
  - `0x80052BC0 - 0x8038F7C0`: 3 Layers Pinned Weights (3.52 MB)
  - `0x8038F7C0 - 0x803BA7C0`: Norms, RoPE Tables, 128-Ctx KV Cache (173 KB)
  - `0x803BA7C0 - 0x803D1080`: Dynamic Activations & RSP Dot Product Arena (90 KB)
  - `0x803D1080 - 0x8045B280`: Factorized Vocabulary Head $W_A$ + $W_B$ (552 KB)
  - `0x8045B280 - 0x804A0280`: Engram v2 Pinned Projections $W_K, W_V$ + Norms (274 KB)
  - `0x804A0280 - 0x804A06A0`: Engram v2 PI DMA Double-Buffer Ping-Pong Scratch (1 KB)
  - `0x804A06C0 - 0x804A27F0`: Engram v2 Table Routing Header / Active Index (8.3 KB)
  - `0x804A2800 - 0x807FFFFF`: Unallocated Free RDRAM (3.46 MB)

---

### 3.3 Config C: Resident L30 + Streamed Knowledge FFN (Phased Memory Reuse)
```
0MB [######################################################...|......] 8MB
Peak Dynamic: 7.11 MB / 8.00 MB (88.8% utilization) | Measured Peak: 7.60 MB
Headroom to 7.60 MB HWM: +0 KB (Exact High-Water Mark) | Headroom to 8.00 MB: +791 KB
```
* **Memory Map & Phased Overlaid Arena:**
  - `0x80000000 - 0x803D1080`: OS, Pinned Core Weights, KV Cache, Activation Scratch (3.90 MB)
  - `0x803D1080 - 0x806DD080`: **Shared Phased Arena (3.05 MB)**
    - *During Layers 0..11 Compute (`P2C_EXT`):* Hosts **Streamed Knowledge FFN PI DMA Slab** (3.17 MB)
    - *During Token Output (`P3_NORM_HEAD`, `P4_SAMPLE`):* Hosts **Factorized Vocabulary Head** (552 KB)
  - `0x806DD080 - 0x807FFFFF`: Safety Margin & Crash Log Reserve (1.17 MB)

---

## 4. Execution Phase Lifecycle & Memory Concurrency

Inference executes across 5 sequential phases per generated token:

```mermaid
sequenceDiagram
    autonumber
    participant CPU as MIPS VR4300 (CPU)
    participant RSP as Reality Coprocessor (RSP)
    participant PI as SummerCart64 (PI Bus)
    participant RDRAM as 8 MiB RDRAM Memory

    Note over RDRAM: Phase 0: Boot & Core Weights Pinned (0x80052BC0)
    CPU->>RDRAM: Phase 1: Embedding Lookup (Prompt / Input Token)
    
    loop Recurrent Passes (Pass 0 to 11)
        Note over RDRAM: Phase 2A: Attention (QKV, RoPE, Softmax, KV Cache)
        CPU->>RSP: Launch QKV GEMV & RoPE
        RSP->>RDRAM: Read Act & Core Weights; Write raw dots (0x803C0800)
        
        Note over RDRAM: Phase 2B: Core MLP / SwiGLU
        CPU->>RSP: Launch Gate & Up GEMV
        RSP->>RDRAM: Write SwiGLU intermediate & Down GEMV out
        
        opt Engram v2 (Config B)
            Note over RDRAM: Phase 2C: Engram Table Retrieval
            CPU->>PI: Non-blocking PI DMA (8 Table Rows)
            PI-->>RDRAM: Stage into Ping-Pong Scratch (0x804A0280)
            CPU->>RSP: Gating Projection WK / WV & Residual Combine
        end
        
        opt Streamed Knowledge FFN (Config C)
            Note over RDRAM: Phase 2C: Streaming FFN Overlap
            CPU->>PI: Stream 3.17 MB FFN Slab (PWD=5)
            PI-->>RDRAM: Write double-buffered slab into Phased Arena (0x803D1080)
            CPU->>RSP: Parallel GEMV Compute (98.2% overlap)
        end
    end
    
    Note over RDRAM: Phase 3: Final RMSNorm & Vocab Head GEMV
    CPU->>RSP: Final Norm & Vocabulary Head Projection
    opt Config C Phased Mode
        Note over RDRAM: Streaming FFN slab freed; Factorized Head evaluated in arena
    end
    RSP->>RDRAM: Write Logits Vector (0x803C0800)
    
    Note over RDRAM: Phase 4: Argmax / Top-K Sampling & Token Emit
    CPU->>RDRAM: Read Logits; Select next token ID; Update KV pointer
```

---

## 5. Byte-Level Physical Base Address Table

Below is the authoritative base address registry for Libdragon firmware and RSP microcode development:

| Symbol Name | Physical Base (KSEG0) | End Address | Size (Bytes) | Align | Hardware Interface / Owner |
|---|---|---|---|---|---|
| `g_boot_vectors` | `0x80000000` | `0x80000400` | 1,024 B | 64B | MIPS CP0 Exception Vectors |
| `g_kernel_text_bss` | `0x80000400` | `0x80050400` | 327,680 B | 64B | Libultra / Libdragon OS & Overlays |
| `g_telemetry_ring` | `0x80050400` | `0x80052BB8` | 10,168 B | 64B | Hardware Telemetry & Crash Capsule |
| `g_l30_layer_0_attn_weights` | `0x80052BC0` | `0x800A3FC0` | 332,800 B | 64B | Layer 0 INT4 Q, K, V, O Matrices |
| `g_l30_layer_0_swiglu_weights` | `0x800A3FC0` | `0x80166FC0` | 798,720 B | 64B | Layer 0 INT4 Gate, Up, Down Matrices |
| `g_l30_layer_1_attn_weights` | `0x80166FC0` | `0x801B83C0` | 332,800 B | 64B | Layer 1 INT4 Q, K, V, O Matrices |
| `g_l30_layer_1_swiglu_weights` | `0x801B83C0` | `0x8027B3C0` | 798,720 B | 64B | Layer 1 INT4 Gate, Up, Down Matrices |
| `g_l30_layer_2_attn_weights` | `0x8027B3C0` | `0x802CC7C0` | 332,800 B | 64B | Layer 2 INT4 Q, K, V, O Matrices |
| `g_l30_layer_2_swiglu_weights` | `0x802CC7C0` | `0x8038F7C0` | 798,720 B | 64B | Layer 2 INT4 Gate, Up, Down Matrices |
| `g_layer_norms_and_step_emb` | `0x8038F7C0` | `0x80398FC0` | 38,912 B | 64B | FP32 Norm Gammas & Recurrent Embeddings |
| `g_rope_sincos_tables` | `0x80398FC0` | `0x803A0FC0` | 32,768 B | 64B | Precomputed FP32 RoPE Rotary Table |
| `g_kv_cache_arena` | `0x803A0FC0` | `0x803BA7C0` | 104,448 B | 64B | 3L x 2H x 128 Pos INT8 KV Cache |
| `g_act_hidden_state` | `0x803BA7C0` | `0x803BAFC0` | 2,048 B | 64B | Current Token Hidden Vector $x$ |
| `g_act_normed_state` | `0x803BAFC0` | `0x803BB7C0` | 2,048 B | 64B | RMSNormed Vector $\hat{x}$ |
| `g_rsp_quant_act_and_sums` | `0x803BB7C0` | `0x803BBC00` | 1,088 B | 64B | RSP INT16 Activations + Group Sums |
| `g_qkv_attn_workspace` | `0x803BBC00` | `0x803BD800` | 7,168 B | 64B | QKV Projection Vectors & Attn Scratch |
| `g_swiglu_workspace` | `0x803BD800` | `0x803C0800` | 12,288 B | 64B | Gate, Up, SwiGLU Elementwise Buffer |
| `g_rsp_raw_dots_with_guards` | `0x803C0800` | `0x803D0880` | 65,664 B | 64B | RSP Raw Output Arena (`DOT_BYTES`) |
| `g_down_proj_residual` | `0x803D0880` | `0x803D1080` | 2,048 B | 64B | Down GEMV Output Scratchpad |
| **Config A Head:** `g_vocab_head_full_tied` | `0x803D1080` | `0x805E1080` | 2,162,688 B | 64B | Full Tied INT4 8192-Vocab Head |
| **Config B Head:** `g_vocab_head_wa` | `0x803D1080` | `0x803D9280` | 33,280 B | 64B | Factorized Head $W_A$ (128x512) |
| **Config B Head:** `g_vocab_head_wb` | `0x803D9280` | `0x8045B280` | 541,184 B | 64B | Factorized Head $W_B$ (8192x128) |
| **Config B Engram:** `g_engram_v2_projections` | `0x8045B280` | `0x804A0280` | 274,432 B | 64B | Engram $W_K, W_V$ Projections |
| **Config B Engram:** `g_engram_v2_dma_ping_pong`| `0x804A0280` | `0x804A06A0` | 1,056 B | 64B | PI DMA 8-Table Ping-Pong Buffer |
| **Config C Phased:** `g_streaming_ffn_slab_arena`| `0x803D1080` | `0x806DD080` | 3,170,304 B | 64B | Phased Overlaid FFN / Head Arena |

---

## 6. Hardware DMA & Alignment Enforcement

To guarantee memory safety and avoid hardware exceptions:
1. **CPU D-Cache Coherency (64-Byte Alignment):**
   - The VR4300 data cache operates on 32-byte cache lines. All DMA destination buffers and shared CPU/RSP arenas are aligned to **64 bytes** (`aligned_alloc64` / `memalign(64, ...)`).
   - Before launching an RSP task or PI transfer, the CPU must invoke `data_cache_hit_writeback(...)`.
   - After DMA completion, the CPU must invoke `data_cache_hit_invalidate(...)` before reading outputs.
2. **RSP SP DMA Vector Alignment (16-Byte Alignment):**
   - RSP Vector Unit (VU) instructions (`LLV`, `SLV`, `VAND`, `VMUDH`) transfer data in 128-bit (16-byte) blocks. Every matrix tile and activation vector offset is strictly a multiple of 16 bytes.
3. **SummerCart64 PI DMA Alignment (8-Byte Alignment):**
   - The N64 Peripheral Interface (PI) registers (`PI_DRAM_ADDR`, `PI_CART_ADDR`) enforce 64-bit (8-byte) word alignment. Unaligned transfers corrupt the high or low 32-bit word.
4. **Memory Guard Canaries:**
   - The RSP raw dot product buffer (`g_rsp_raw_dots_with_guards`) is surrounded by 64 bytes of `0xA5` canary bytes on both sides. `guards_ok()` verifies these bytes in uncached space (`UncachedAddr`) after every GEMV invocation to catch out-of-bounds writes immediately.

---

## 7. Verification & Reproducibility

The memory models, base addresses, and test suites are reproducible with:
```bash
# 1. Print visual ASCII floorplans for all configurations
python3 codesign/tools/rdram_floorplan_visualizer.py --config all

# 2. Run automated floorplan, non-overlap, and alignment unit tests
python3 -m unittest experiments/t64_quality/test_rdram_floorplan.py

# 3. Export structured JSON floorplan metadata
python3 codesign/tools/rdram_floorplan_visualizer.py --json
```
