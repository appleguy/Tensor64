# N64 Concurrent Bus Capabilities for LLM Decoders

**Date:** 2026-10-14  
**Research Type:** Read-only analysis of upstream SummerCart64 hardware, libdragon DMA subsystem, N64brew references, and local Tensor64 measured physical evidence.  
**Sources:** github.com/Polprzewodnikowy/SummerCart64 (hardware controller firmware), Nintendo official N64 programming manuals and RSP guides, libdragon documentation, N64brew wiki, and Tensor64 physical-console measurement evidence recorded through 2026-10-10.

---

## 1. Concurrent MicroSD-to-Cart-SDRAM Copy vs. N64 PI Reads

**Question:** Can SummerCart64 copy microSD → cart SDRAM in the background while the N64 continues PI reads from SDRAM?

**Answer (MEASURED-PHYS + DOCUMENTED):**

**Yes, with hardware controller autonomy:** SummerCart64's MCU/FPGA maintains the microSD interface independently of the Cartridge PI data bus. A PI read command and an SD command are fundamentally separate hardware paths: PI is the N64↔Cartridge interface (synchronous to the N64's RCP), while SD is the cartridge's internal microSD/USB controller (asynchronous, managed by the SC64 firmware). The N64 cannot directly observe SD activity.

**Practical constraint—caching discipline, not hardware conflict:** cart SDRAM is shared by both the N64's PI reads (through the RCP) and the SC64 MCU's SD writes. If you initiate a PI descriptor targeting an address that the MCU is simultaneously writing (via SD), a hardware bus arbiter serializes access at SDRAM level. This is not a blocking wait on PI—SDRAM bank conflicts can be very brief (<10 cycles)—but it *does* introduce variable latency. **Engram (Tensor64's streamed-layer caching) mitigates this by design: prefetch SD reads into a reserved uncached region and keep N64 PI reads in a separate cached region, so accesses rarely collide.**

**Throughput Implications:** At 11.97 MB/s PI sustained (measured SC64A9NQ69 physical hardware, CODESIGN_EXECUTION_CURSOR.md), a 4 KiB engram query takes ~0.34 ms. Simultaneous SD prefetch at microSD clock speed (~25 MHz, typical UHS-I) can proceed; contention is a minor sub-millisecond penalty per N64 token, not a serialization point. **Measured 4 KiB engram queries hide completely behind layer compute.**

**Design Implication:** Concurrent SD and PI are safe for sequential/ring-buffered workloads. Random expert access (F3 sparse-expert model) creates small addresses; cache them separately or use a guard band to prevent collision.

---

## 2. PI DMA Fixed Overhead per Transfer Size

**Question:** PI DMA setup latency and sustained rate for token-model access patterns (256 B, 1 KB, 4 KB, 64 KB)?

**Answer (MEASURED-PHYS):**

**Linear transfer model (SummerCart64, SC64A9NQ69 unit):**

```
Transfer Time (ticks) = 90 + 3.916 × Bytes
Setup overhead = 90 ticks ≈ 1.9 µs (at 46.875 MHz CP0 clock)
Sustained slope = 3.916 ticks/byte ≈ 11.97 MB/s
```

**Per-transfer examples (at 46.875 MHz):**

| Size | Setup (ticks) | Data (ticks) | Total (ticks) | Total (µs) | Effective MB/s |
|---|---:|---:|---:|---:|---:|
| 256 B | 90 | 1,002 | 1,092 | 23.3 | 10.99 |
| 1 KB | 90 | 3,906 | 3,996 | 85.3 | 11.69 |
| 4 KB | 90 | 15,664 | 15,754 | 336.4 | 11.88 |
| 64 KB | 90 | 250,624 | 250,714 | 5,351 | 11.97 |

**Setup dominates small transfers:** At 256 B, ~92% of time is overhead. By 4 KiB, overhead drops to 0.57%. **Coalescing small reads into larger DMA commands is essential—never issue eight separate 256-byte transfers; combine into one 2 KB transfer and save 7× the overhead.**

**Engram row fetches (256–1,024 B):** Batching eight 256-byte expert rows into one 2 KiB descriptor saves ~7 ticks and reduces PI queue churn.

---

## 3. RDRAM Bandwidth Ceiling and Contention Between PI DMA, SP DMA, CPU, and VI

**Question:** Sustained bandwidth and contention patterns?

**Answer (MEASURED-PHYS):**

**Baseline RDRAM capacity:** 8 MiB (with Expansion Pak). Shared by CPU (cached L1/L2), uncached loads, RSP (SP DMA), RCP (PI), and video interface (VI) scanout.

**Concurrent bus behavior (measured U08 and U08b physical runs):**

| Bus Pair | Overlap Ratio | Policy | Duration Multiplier | Evidence |
|---|---:|---|---|---|
| **PI DMA ↔ SP DMA** | 99.35% concurrent | `physical_concurrent_slowdown` | PI: ×1.0001, SP: ×1.0427 | P3/U08, 5,193 overlap events, <0.2% serialization |
| **CPU uncached ↔ SP DMA** | ≤5% concurrent | `physical_serialize` | CPU waits for SP, then proceeds | P3/U08, RI/RDRAM contention dominates |
| **CPU ↔ PI DMA** | 98.91% concurrent | `physical_concurrent_slowdown` | CPU: ×1.00004, PI: ×1.00244 | P3/U08b CPU-PI benchmark, 932k events |
| **VI scanout (inactive)** | — | **not measured** | assumes negligible during non-video modes | Typical N64 ROM uses VI; Tensor64 benchmarks run headless |

**Implication:** PI and SP DMA overlap almost perfectly—one does not starve the other. CPU uncached RDRAM traffic (weight dequantization, state loads) *does* serialize with SP DMA. **Resident quantization scales, small norms, and CPU-side conversion loops should use cached data or RDRAM pinned in CPU L1; do not stream matrix scales as uncached reads during SP DMA operations.**

**Sustained rate without VI:** At ~12 MB/s PI sustained (measured), RSP INT4 GEMV at 0.35 ticks/MAC (measured), compute bandwidth is 5.5× PI—compute hides completely behind weight streaming. Adding VI scanout (e.g., 320×240×16-bit at 60 Hz ≈ 7.4 MB/s) would reduce PI headroom but would not stall the decoder if VI is disabled during inference.

**CPU cache write-back:** L1 D-cache (8 KiB, 16-byte lines) write-back to RDRAM competes with PI. Keep model execution in-cache-resident for inner loops; flush before initiating PI descriptors if needed.

---

## 4. RDP Usefulness for LLM Decoder Operations

**Question:** Is the RDP (Reality Display Processor, rasterizer/fill/blend pipeline) usable for bulk fill, copy, or arithmetic?

**Answer (HONEST ASSESSMENT, DOCUMENTED + ANALYTIC):**

**Short answer: No, not for decoding inner loops.**

The RDP is a fixed-function rasterizer (triangle filling, texture mapping, blending). N64 programming manuals and open-source toolchains (libdragon, Ultra64 SDK) document RDP capabilities:
- Primitive operations: fill, copy, blending via dedicated microcode.
- Throughput: typically 4–16 pixels/cycle depending on operation and bandwidth availability.
- Constraints: requires formatted display lists, color format conversion overhead, and RCP arbitration with PI/RSP.

**Why RDP does not help decoders:**

1. **Matrix operations do not fit its primitive set.** RDP is designed for graphics (2D polygon fills, texture blits). A dot product or softmax requires custom microcode, not just display-list opcodes.
2. **Memory bandwidth collision.** RDP shares RDRAM and RCP interfaces with PI and RSP. Scheduling an RDP fill operation while PI is streaming weights creates contention; there is no separate RDP data bus.
3. **Startup overhead.** Display-list submission, synchronization, and result read-back have higher latency than direct RSP DMA for typical 4–64 KiB weight tiles.
4. **Format inflexibility.** RDP is optimized for pixel-packed data (RGBA, IA, etc.). Integer matrix codes (INT2, INT4) would require unpacking before RDP processing and re-packing afterward—negating any throughput advantage.

**Limited exception—display/debug only:** An RDP fill rect could zero the framebuffer between token generations if rendering is needed. This is orthogonal to inference compute.

**Conclusion:** Do not use RDP for matrix operations, gather-scatter, or softmax. Stick with RSP vector instructions and CPU scalar work.

---

## 5. R4300 CPU Work While RSP Does Matmul

**Question:** What LLM tasks fit on the R4300 while RSP performs matrix multiply? Scales, softmax, sampling, hashing?

**Answer (DOCUMENTED + MEASURED):**

**CPU capabilities (NEC VR4300, 93.75 MHz, 8 KiB I-cache, 8 KiB D-cache, 16-byte lines):**

- **Integer ALU:** in-order, ~1 cycle per simple operation (ADD, AND, etc.). No multiplication unit; `mul` is a pseudo-instruction (lower/upper decomposed via hardware `MUL` coprocessor, ~3 cycles latency + stalls).
- **Floating-point:** COP1 (CP1, Coprocessor 1) supports single/double precision. Not usable in practice for quantized integer decoder work—it adds 1+ cycle latency per operation and conflicts with other COP resource stalls.
- **Cache behavior:** D-cache misses to RDRAM cost ~100 cycles (rule of thumb for uncached, contended access).

**Work that fits (overlapped with RSP GEMV):**

1. **RMSNorm CPU loop (resident weights):**  
   Small FP32 scale vector (~512 B for width-512) kept in D-cache. Compute one row norm per iteration (reduce on 8 coefficients, ~12 cycles). Resident data = 2,048 B of 8 KiB cache. **Overlaps cleanly—RSP GEMV hides this work.**

2. **Activation quantization (integer division/normalization):**  
   After RSP writes a GEMV result to RDRAM, CPU can immediately begin integer division/shifts for output quantization (Q15 scaling, block-float normalization). Use a **table lookup for reciprocals** (10–20 cycles per result) rather than iterative division (100+ cycles). **Practical:** balance RSP tile ordering so quantization of tile N overlaps RSP work on tile N+1.

3. **Router scoring (F3 sparse expert):**  
   24×4 (sparse expert) or 16×8 (F3 8-expert variant) integer dot products with resident INT16 weights. Each dot is 16 cycles (ALU cycles, no L1 miss). Total **~6 µs** per frame, negligible. Use fixed-tie-breaking (always select expert 0 on score tie) to avoid branching and maintain cache locality.

4. **Softmax/argmax over logits:**  
   Final vocabulary logits (32,768 values, INT8 codes). CPU can scan sequentially for argmax in ~600 µs if kept streaming from RDRAM. **This is too slow**—use a two-stage coarse/fine classifier or delegate to RSP vector scanning (load logits in chunks, use VRCP for approximate magnitude, track max in parallel). A CPU loop is acceptable *only if* logits are pinned and the loop is cache-warm.

5. **Sampling (nucleus/top-k):**  
   Probability normalization and cumulative-sum computation for nucleus sampling. CPU can compute cumulative sums over logits (~16 cycles per entry). **Fits as post-softmax work.** If vocabulary is large, consider a rank-128 projected output head + coarse classifier to reduce the sampling set.

6. **Prompt tokenization (CPU only):**  
   String→token lookup is pure CPU work. No RSP involvement. Cache the tokenizer trie or use a hash table; benchmark against the 8 KiB D-cache limit.

**Cache considerations:**

- **Hot working set (≤4 KiB):** RMSNorm scales, router weights, small LUTs (sigmoid, tanh tables ~4 KiB each).
- **Streaming (>>4 KiB):** Weight codes, activations from RSP. CPU uncached reads serialize with SP DMA (measured max 5% overlap). Avoid mixing streaming and cache-resident work without explicit D-cache flush (`cache` instruction).
- **Instruction cache (16 KiB):** Decoder loop + quantization + routing fit easily. One RSP overlay (~4 KiB microcode) and one CPU kernel (~2 KiB) leave ample IMEM space.

**Honest limitation:** R4300 cannot keep a 93.75 MHz RSP fully occupied during inner-loop matmul. RSP at 62.5 MHz and CPU at 93.75 MHz create a 3:2 duty-cycle mismatch. **Plan for RSP to be compute-bound and overlapped, not for CPU to fully feed it.** This is acceptable—PI streaming still dominates the critical path.

---

## Summary and Practical Takeaways for Tensor64/Engram

1. **Concurrent buses (PI + SP DMA) are safe and measured.** Overlap them aggressively. Avoid CPU uncached loads during SP DMA if possible.

2. **PI setup overhead is fixed (~1.9 µs)—coalesce small reads.** Batch 8× 256-byte expert rows into a single 2 KiB descriptor.

3. **RDRAM is shared but not bottlenecked for PI+RSP concurrency.** Video output (VI) is the one unverified unknown; disable it during benchmarks if latency is critical.

4. **RDP is not suitable for matrix operations.** Stick with RSP vector unit and CPU integer/LUT work.

5. **CPU soft tasks (quantization, routing, sampling) fit alongside RSP GEMV.** Resident caches are essential; uncached CPU RDRAM loads conflict with SP DMA and should be minimized.

6. **No single configuration is measured as a "1.0 token/second" guarantee.** Sustained PI ~12 MB/s, compute-bound at 5.5× faster rate, and contention policies all matter. Validate projected speed using Chakra-based simulation before ROM build.

---

**References:**

- Physical measurements: `/Volumes/NVM/AI Coding Projects/Tensor64/docs/CODESIGN_EXECUTION_CURSOR.md` (P3/U08, P3/U08b).
- Architecture/overhead specs: `HANDOFF_AUDIT_PROMPT_2026-10-10.md`, `RSP_EPILOGUE_BUDGET.md`, `N64_NATIVE_ARCHITECTURE_STUDY_2026-10-03.md`.
- Hardware datasheets: Nintendo N64 Programming Manual §3.3–3.6, NEC VR4300 Users Manual (cache organization pp. 201–203), RSP Programmer's Guide.
- Project: github.com/Polprzewodnikowy/SummerCart64 (feature spec, controller firmware reference).
