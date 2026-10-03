# Strategic Direction & Guidance Notes: Next Optimization Phase

> **Status**: Working document preserving strategic guidance from project lead (2026-10-03).  
> **Target**: Falcon-H1-Tiny-90M-Instruct decode latency on Nintendo 64 + SummerCart64 toward 1.0 s/token.

---

## 1. Updated Hardware Ground Truth (Empirically Measured in Ares)

On 2026-10-03, direct Ares benchmark passes were executed with active SummerCart64 fast-PI bus register settings (`PI_BSD_DOM1_PWD/RLS`), correcting the earlier unaccelerated IPL3 Mask ROM assumptions:

| Platform / Bus Regime | PWD / RLS Settings | Effective PI Rate | Measured DMA Wait | Measured Step Time | Machine State |
|---|---|---|---|---|---|
| **IPL3 Baseline (Old)** | `PWD=-1` (18 cycles) | 5.23 MB/s | **6.14 s** (287.6M ticks) | **9.52 s/token** | Heavily Bus-Bound (64.5% DMA) |
| **SC64 Conservative** | `PWD=5, RLS=2` | **24.26 MB/s** | **2.05 s** (96.17M ticks) | **5.43 s/token** | **Compute-Bound** (62.2% compute) |
| **SC64 Aggressive** | `PWD=3, RLS=1` | **36.19 MB/s** | **1.38 s** (64.46M ticks) | **4.76 s/token** | **Compute-Bound** (71.1% compute) |

### Key Takeaway for Strategy
* Under real SummerCart64 hardware, streaming 49.8 MB of weights takes **1.38 to 2.05 seconds**.
* Non-DMA compute is **~3.38 s/token** (RSP 1.07s + CPU Epilogue 1.14s + Attn/Mamba 0.99s + Norm/Quant 0.16s).
* **The system is strictly compute-bound.** To reach **1.0 s/token**, optimizing bus transfers alone is physically insufficient. We must achieve a **>= 70% reduction in compute** while simultaneously skipping DMA transfers.

---

## 2. Core Strategic Pillars for Senior Auditor Handoff

The upcoming rewrite of the Senior Auditor Handoff Prompt must be organized around the following foundational principles:

### A. Primary Focus: Aggressive Lossy Co-Design Optimizations
* **Shift from Bit-Exact to Coherent Lossy**:
  * Instead of strictly demanding identical `logit_milli` floating-point matching with FP32, prioritize **high-value lossy co-design optimizations** where the model remains linguistically fluent, coherent, and accurate.
* **Native Simulation First Protocol**:
  * Any lossy semantic or numeric changes must **first be validated for coherence in a native simulation harness** on host before committing engineering time to N64 assembly and C implementation.
* **High-ROI Lossy Candidates**:
  1. **Contextual FFN Group Gating / Activation Pruning**:
     - Evaluate SwiGLU gate energy across the 12 groups of 64 ($d_{\text{ffn}} = 768$).
     - Dynamically skip UP and DOWN projection GEMVs (and skip their cartridge PI DMAs) for dormant/low-energy groups. Skipping 50% of FFN groups eliminates ~7.5 MB of DMA and ~400 ms of RSP/CPU compute.
  2. **Aggressive Clustered Vocab Shortlisting**:
     - With balanced k-means clustering, aggressively prune unpinned candidate slabs down to $K=4..8$, evaluating 80%+ of token mass from RDRAM with zero DMA and minimal compute.
  3. **Multi-Token Prediction / Speculative Drafting**:
     - Emit multiple tokens per weight-streaming pass using an ultra-lightweight draft mechanism resident in RDRAM (e.g. 1-2 layer Mamba or n-gram cache), verified in batched $B>1$ passes.
  4. **Layer Pruning / Dynamic Layer Skipping**:
     - Evaluate early exit or selective layer skipping on less critical middle layers during generation.

### B. Full Utilization of Custom RSP Microcode
* **Heavily Emphasize Custom RSP Microcode**:
  * The RSP Vector Unit (VU) operates at 62.5 MHz with 8 parallel 16-bit lanes (theoretical peak: **500 MMAC/s**).
  * Custom microcode (`rsp_gemv_i4v.S`, `rsp_mamba_scan.S`) must be pushed to its absolute limits:
    - Eliminate all load-use and branch delay stalls in the VU pipeline.
    - Interleave Scalar Unit (SU) address calculation/memory operations with VU vector multiply-accumulate operations (dual-issue execution).
    - Fused in-flight affine dequantization / epilogue directly in vector accumulators before writeback to RDRAM.
* **Theoretical Roofline & Modeling**:
  * The senior auditor must develop theoretical roofline and performance estimation models based on peak RSP vector capabilities vs. VR4300 CPU throughput.

### C. Balanced Compute & Memory Utilization
* The general approach must fully and completely utilize the compute of the machine in balance with its memory speed.
* Use any spare compute capacity for sophisticated dequantization (e.g. higher-accuracy reconstruction, outlier channel compensation) or multi-token prediction.
* Strictly prioritize the best cost-benefit from a performance gain versus implementation difficulty standpoint.
