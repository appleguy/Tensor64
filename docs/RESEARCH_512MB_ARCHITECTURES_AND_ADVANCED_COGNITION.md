# Research: 512 MB Cartridge Architectures, Pre-Training Quality Proxies, Tri-Engine Concurrency, and Esoteric Hardware Controls

**Date:** 2026-10-10  
**Status:** ACTIVE RESEARCH & CO-DESIGN BLUEPRINT  
**Authority:** Derived from physical N64 silicon characterization (`SC64A9NQ69`), SummerCart64 hardware, and MIPS VR4300 / RSP architectural analysis.

---

## Executive Summary

This investigation explores the limits of language modeling on the Nintendo 64 within the **1.0 to 2.0 tok/s high-quality envelope** by:
1. Formulating **pre-training quality estimation techniques** (Zero-Cost Proxies, NTK condition numbers, and micro-budget scaling) to compare prospective architectures without full training runs.
2. Scaling cartridge capacity up to the **512 MB physical ceiling** of SummerCart64 SDRAM, achieving **500M to 2.0 Billion parameter** models running at 1.28 to 1.87 tok/s.
3. Defining the **Tri-Engine Concurrency Pipeline** (simultaneous PI DMA streaming at 100% bus capacity, RSP INT4 vector matrix multiplication, and CPU VR4300 RoPE / SwiGLU / Router execution).
4. Leveraging **esoteric CPU cache control opcodes** (MIPS `Create_Dirty_Exclusive`, `Hit_Invalidate`, 64-bit `ld`/`sd`) to eliminate Rambus bus contention.
5. Evaluating **advanced quantization & bitpacking** (INT2, 1.58-bit BitNet ternary with additive RSP microcode, and non-uniform codebooks).

---

## 1. Comparing Architecture Quality Potential Prior to Full Training

Training a 195,000-step checkpoint takes ~12–14 hours of GPU compute. To evaluate dozens of candidate topologies before committing training compute, we employ three complementary techniques:

### A. Zero-Cost Proxies (ZCP) at Initialization ($\theta_0$)
Evaluated immediately at initialization using a single forward/backward pass on a single batch:
1. **Neural Tangent Kernel (NTK) Condition Number ($\kappa_{\text{NTK}}$)**:
   $$\kappa = \frac{\sigma_{\max}(J)}{\sigma_{\min}(J)}, \quad \text{where } J = \frac{\partial f(x; \theta)}{\partial x}$$
   Measures signal propagation depth and isometric isometry. Architectures with $\kappa \approx 1$ maintain stable gradient dynamics; ill-conditioned architectures suffer representation collapse (such as the majority-token collapse observed in naive transfer pilots).
2. **Synaptic Saliency Flow (SynFlow)**:
   $$\mathcal{R}_{\text{SynFlow}} = \sum_{l=1}^L \mathbf{1}^T \left| \frac{\partial \mathcal{R}}{\partial \theta_l} \odot \theta_l \right| \mathbf{1}$$
   Evaluated with all ones as input, SynFlow measures gradient flow across layers without data, identifying topologies prone to vanishing gradients or dead expert routing.
3. **Zen-NAS Linear Region Count**:
   Measures the number of distinct linear regions formed by the piecewise activations (SwiGLU / ReLU) in the input space, bounding the expressive capacity of the model.

### B. Micro-Budget Matched Sweeps (128 to 1,024 Tokens)
- Train each candidate for only **4 to 32 optimizer steps** on a fixed validation target slice (identical seed, context, and learning rate).
- We already proved this methodology in `codesign/tests/test_training_experiment.py` and `eval_outputs/n64-native-training/f2/candidate-exact-128t-summary.json`.
- Key discriminator metrics:
  * **Initial loss descent rate** $\Delta \mathcal{L} / \Delta t$.
  * **Validation prediction entropy**: Count of unique predicted tokens across holdout targets (rejecting models that collapse to uniform or high-frequency tokens).
  * **Pairwise prompt cosine similarity**: Ensures hidden states preserve prompt distinctness.

### C. MoE Routing Health & Information Bottleneck
For sparse expert models:
- **Router Entropy**: $H(p_{\text{route}}) = -\sum_{i=1}^E p_i \log p_i$. Healthy top-2 routing maintains $H \approx \log_2 E$; early collapse produces $H \approx 0$.
- **Load Balancing Coefficient of Variation ($CV$)**: Standard deviation of expert assignment divided by mean assignment. Topologies with $CV > 1.5$ indicate expert starvation.

---

## 2. 512 MB Cartridge Architecture Exploration

SummerCart64 provides up to 512 MB of onboard SDRAM accessible through the N64 Parallel Interface via bank registers. Using our physics-calibrated simulator (`codesign/simulate_512mb_architectures.py`), we evaluated four ~512 MB designs:

### Simulation Results Table

| Architecture Candidate | Concept ID | Total Params | Active Params | Cart ROM | RDRAM Headroom | Stream/tok | Tok/s | PI Bus Util | Bottleneck |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **T64-MoE-512M-Mega (96 Exp, Top-2)** | `moe_512m_96exp_top2` | **918.0M** | 30.9M | **444.6 MB** | +418 KiB | 9.14 MB | **1.28** | **100.0%** | `PI_BUS_BOUND` |
| **T64-MoE-512M-Ultra (128 Exp, Top-2)** | `moe_512m_128exp_top2` | **1017.4M** | 26.5M | **492.7 MB** | +1196 KiB | 7.62 MB | **1.53** | **100.0%** | `PI_BUS_BOUND` |
| **T64-Engram-512M-Omni (480k Slots)** | `engram_512m_omni` | **514.1M** | 22.6M | **479.7 MB** | +159 KiB | 7.12 MB | **1.64** | **100.0%** | `PI_BUS_BOUND` |
| **T64-BitNet-512M-Ternary (1.58-bit)** | `bitnet_512m_ternary` | **2024.0M** | 42.2M | **404.2 MB** | +1477 KiB | 6.23 MB | **1.87** | **100.0%** | `PI_BUS_BOUND` |

### Architectural Highlights

1. **T64-MoE-512M-Ultra (1.02 Billion Parameters)**:
   - 10 layers, 128 experts per layer (total 1,280 experts in ROM!).
   - INT4 weights in b1_q14 format = 492.7 MB cartridge ROM.
   - Pinned RDRAM: Attention heads, RMSNorm, routers, and KV cache take only 5.33 MB, leaving **1.20 MB safe headroom** in the 8 MB Expansion Pak.
   - Active stream: Top-2 experts per layer = 7.62 MB/token.
   - Speed: **1.53 tok/s**! The PI bus streams constantly at 11.68 MB/s (100% bus utilization).

2. **T64-Engram-512M-Omni (480,000 Knowledge Slots)**:
   - 10 layers (2 resident in RDRAM, 8 streamed from ROM).
   - 480,000 factual knowledge slots (512-dim INT8 vectors) = 480 MB ROM.
   - Acts as an encyclopedic retrieval-augmented SLM. Non-blocking PI DMA fetches Top-8 engram vectors (~8 KiB) hidden behind compute.
   - Speed: **1.64 tok/s**.

3. **T64-BitNet-512M-Ternary (2.02 Billion Parameters)**:
   - 1.58-bit ternary weights $\{-1, 0, +1\}$ packed 5 weights per byte (1.6 bits/weight).
   - Storing over 2 Billion parameters in 404.2 MB ROM.
   - Speed: **1.87 tok/s**.

---

## 3. Tri-Engine Concurrency Model (PI Bus + RSP Compute + CPU)

Rather than executing sequentially, the Nintendo 64 operates as a pipelined multiprocessor where all three execution engines run concurrently:

```
Token Cycle Timeline (Pipelined Overlap):
Time ---->
Engine 1 (PI DMA):  [Stream Layer L+1 Expert (Double Buffer B)] [Stream Layer L+2 Expert (Double Buffer A)] ...
Engine 2 (RSP VU):  [Compute Layer L GEMV (Double Buffer A)]     [Compute Layer L+1 GEMV (Double Buffer B)] ...
Engine 3 (CPU):     [RoPE / SwiGLU / Router Top-2 for L+1]       [RoPE / SwiGLU / Router Top-2 for L+2]     ...
```

1. **PI DMA Engine (Cartridge $\to$ RDRAM)**:
   - Sustained transfer rate: $11.68\text{ MB/s}$ ($3.83\text{ ticks/byte}$).
   - Double-buffered staging scratchpad in cached RDRAM. While the RSP computes from Buffer A, PI DMA fills Buffer B.
   - Pipelining keeps the PI bus **100% busy throughout the token generation cycle**.

2. **RSP Vector Unit (RDRAM $\to$ DMEM $\to$ Accumulators)**:
   - High-throughput INT4 GEMV microcode (`rsp_gemv_i4v.S`) executing at **0.35 ticks/MAC** (~130 MMAC/s).
   - For a 30M-active parameter model, RSP compute takes ~170–200 ms per token, running entirely in parallel with the 600–780 ms PI streaming transfer.

3. **CPU VR4300 (Concurrent Intermediate Operations)**:
   - While the RSP executes matrix multiplications, the CPU handles non-linear operations in L1 Data Cache:
     * **Rotary Position Embeddings (RoPE)**: Vectorized rotation applied to Q and K tokens (~4,000 ticks/layer).
     * **SwiGLU Activation**: Lookup table multiply ($x \cdot \sigma(x)$) on intermediate MLP activations (~6,000 ticks/layer).
     * **Predictive Router Execution**: Softmax over 96/128 expert logits and Top-2 selection for layer $L+1$ (~2,500 ticks/layer), allowing the CPU to fire the PI DMA for layer $L+1$ *before* layer $L$ finishes computing!
     * **LM Head Shortlist / Argmax**: Reduction over vocabulary slabs (~35,000 ticks).
   - CPU workload takes only ~3.7–4.3 ms per token, easily fitting into the pipeline stage without becoming a bottleneck.

---

## 4. Esoteric CPU Cache Controls & Special Opcodes

The NEC VR4300 processor possesses specialized MIPS III instructions and cache attributes that can be used to eliminate memory bus stalls:

### A. `Create_Dirty_Exclusive` (MIPS `cache 0x0D, offset(base)`)
- **The Problem**: On standard cached memory writes, a write-miss forces the CPU to issue an external Rambus read cycle to load the 16-byte cache line from RDRAM before overwriting it. When creating large intermediate activation buffers or output matrices, this generates unnecessary read traffic on the shared RDRAM bus.
- **The Optimization**: The `Create_Dirty_Exclusive` cache instruction allocates the line directly in the L1 Data Cache in the `Dirty_Exclusive` state **without reading from RDRAM**. 
- **Application**: Before writing into activation scratchpads, temporary KV cache slots, or GEMV dot product buffers, executing `cache 0x0D` completely eliminates write-allocate memory stalls.

### B. `Hit_Invalidate` (MIPS `cache 0x11, offset(base)`)
- For discardable working buffers (e.g., intermediate attention score matrices or temporary DMA headers), invalidating lines using `Hit_Invalidate` bypasses the writeback phase entirely, avoiding Rambus write cycles.

### C. 64-Bit Doubleword Operations (`ld`, `sd`, `dadd`, `dsll`)
- The VR4300 is an authentic 64-bit microprocessor.
- Using 64-bit `ld` and `sd` instructions moves **8 bytes per cycle** between registers and L1 DCache (e.g. four 16-bit activations simultaneously), doubling data movement throughput during activation normalization and argmax reductions.

### D. RSP Special Vector Opcodes
- `VMACF`: Fractional 16-bit multiply-accumulate into 48-bit accumulators (`ACC_HI`, `ACC_MD`, `ACC_LO`).
- `VMUDL`: Multiply low word for multi-precision INT4 expansion.
- `VMRG`: Vector merge using condition codes (`VCC`), allowing zero-branch conditional selection for dynamic activation clamping.
- `VSAR`: Shift vector accumulator to extract dynamically scaled INT16 activations.

---

## 5. Advanced Quantization & Bitpacking Techniques

To push parameter density further into the 512 MB cartridge envelope:

1. **INT2 Uniform Quantization (2 bits/weight = 0.25 bytes/weight)**:
   - Packs 4 weights per byte.
   - A 512-dim FFN expert takes only **128 KiB**.
   - Enables over **2 Billion parameters** in 512 MB ROM!
   - Streaming Top-2 experts across 10 layers requires only $2.56\text{ MB/token} \to \mathbf{4.5\text{ tok/s}}$!

2. **1.58-Bit Ternary Weights (BitNet b1.58)**:
   - Weights are restricted to $\{-1, 0, +1\}$.
   - Packed using base-3 arithmetic: $3^5 = 243 < 256$, allowing **5 ternary weights packed in a single byte** (1.60 bits/weight).
   - **RSP ALU Breakthrough**: Dot products require **ZERO MULTIPLICATIONS**! The vector unit performs only additions and subtractions (`VADD`, `VSUB`, `VMRG`).
   - RSP compute throughput increases from 0.35 ticks/MAC to **0.16 ticks/OP**, doubling RSP execution speed and reducing thermal/power dissipation.

3. **Non-Uniform Codebooks / NF4 / 2-bit RVQ (Residual Vector Quantization)**:
   - Weights are encoded via a 4-entry (2-bit) or 8-entry (3-bit) non-uniform codebook fit via Lloyd-Max k-means on pre-trained distributions.
   - Codebook lookup on RSP: A 16-entry codebook vector is loaded into an RSP vector register (`v_codebook`), and elements are expanded via single-cycle byte permute / vector merge.

4. **Hierarchical Mixed Precision**:
   - Attention Projections ($Q, K, V, O$): Kept at **INT4 / INT8** in RDRAM to preserve precise attention routing and syntax integrity.
   - FFN Experts: Quantized to **INT2 or 1.58-bit Ternary** in cartridge ROM, maximizing world knowledge capacity while fitting 1,000+ experts into the 512 MB memory window.
