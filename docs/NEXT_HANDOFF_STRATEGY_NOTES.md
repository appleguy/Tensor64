# Strategic Direction & Guidance Notes: Next Optimization Phase

> **Status**: Working document preserving strategic guidance from project lead (2026-10-03).  
> **Target**: Falcon-H1-Tiny-90M-Instruct decode latency on Nintendo 64 + SummerCart64 toward 1.0 s/token.

---

## 1. Ares Guest-Model Timing Observations (No Physical Calibration)

The figures below are Ares guest-counter observations, converted to modeled seconds at the logged 46.875 MHz Count rate. They are not SummerCart64 hardware measurements. See the [Ares timing and hardware-correlation guide](ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md).

| Ares run / setting | Recorded observation | Interpretation |
|---|---|---|
| IPL3 baseline (`PWD=-1`; `ares-mac-falcon-full-gravity-2026-10-03.log`) | Full-gravity run, step n=1: 446,040,694 ticks (9.516 Ares guest s); `dma_ticks` 282,944,118 (6.036 s exposed wait). | Ares guest-model observation. `dma_ticks` is exposed slab-acquisition wait, not total PI service time. |
| Conservative register scenario (`PWD=5, RLS=2`; `ares-mac-falcon-sc64-conservative-2026-10-03.log`) | Truncated quick run, step n=1: 254,589,466 ticks (5.431 Ares guest s); `dma_ticks` 96,165,786 (2.052 s exposed wait). | The historical 24.26 MB/s label is `issued bytes / exposed dma_ticks`; it is invalid as total PI throughput. Retain PWD/RLS only as Ares settings. |
| Aggressive register scenario (`PWD=3, RLS=1`; `ares-mac-falcon-sc64-aggressive-2026-10-03.log`) | Truncated quick run, step n=1: 222,883,967 ticks (4.754 Ares guest s); `dma_ticks` 64,460,287 (1.375 s exposed wait). | The historical 36.19 MB/s label is the same invalid quotient. This is not a physical throughput measurement. |
| K=21 `qroofline_full24`, step n=10 (`ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log`) | 138,810,628 ticks (2.961 Ares guest s); 47,999,008 issued bytes; `FINE_PI,dma_raw` 121,675,210 ticks. | Derived Ares issue-to-interrupt estimate: ~18.49 decimal MB/s. It is not physical. The raw log does not embed complete build flags or ROM/pack hashes. |
| Physical N64 + SummerCart64 | No physical timing capture is recorded. | Physical PI rate, decode latency, and bottleneck remain unknown. |

The 24.26/36.19 MB/s values may be retained as historical Ares register-scenario labels only; do not use them as transfer-rate inputs. A future `bytes / issue-to-interrupt duration` calculation must identify completed bytes and the exact capture window. `dma_ticks` cannot provide that denominator.

Do not call the decoder compute-bound on a physical console from these runs. Component timers overlap and have metric-specific meanings. At a hypothetical measured service rate R, `issued_bytes / R` would be a transfer-only lower bound; the actual R and end-to-end critical path require physical captures.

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
