# Strategic Architecture Audit & Ideation Handoff

> **Target Platform**: Nintendo 64 (VR4300 CPU @ 93.75 MHz, Reality Coprocessor RSP @ 62.5 MHz, 8 MiB Expansion Pak RDRAM) + SummerCart64 Cartridge (~24.5 MB/s tuned PI DMA).  
> **Model Target**: Falcon-H1-Tiny-90M-Instruct (hybrid 18 Mamba2 SSM + 6 GQA Attention layers, $d_{\text{model}} = 512$, $d_{\text{ffn}} = 768$, 32,768-token tied INT4 embedding/LM head).  
> **Mission**: Drive greedy token decode latency from **9.52 s/token (Ares) / ~3.20 s/token (SummerCart64)** toward **1.0 s/token**, while preserving 100% bit-exact output on the golden prompt (`"What is gravity?"` -> 24 tokens).

---

## 1. Canonical Checkout & Environment

The repository branches have been fully reconciled. All work is centralized on `main`:
* **Canonical Repository**: `/Volumes/NVM/AI Coding Projects/Tensor64` (mirror worktree at `/Volumes/NVM/AI Coding Projects/Tensor64-work`).
* **Active Branch**: `main` (commit `0995059` or later, fully up to date with `origin/main`).
* **Toolchain Location**: Native arm64 macOS MIPS toolchain installed at `~/.local/share/n64-toolchain` (`N64_INST=$HOME/.local/share/n64-toolchain`).
* **Weight Pack**: `data/falcon-h1-tiny-90m-g64.t64f` (52,104,960 bytes, tied INT4 group-64 format).

---

## 2. Role Mandate: Strategic Audit & Ideation Only (NO TESTING)

You have full machine access to read files, examine git history, inspect telemetry logs, and analyze microcode. 

> [!IMPORTANT]
> **DO NOT RUN ANY BENCHMARKS, EMULATOR RUNS, OR CODE TESTS.**  
> Your task is strictly cognitive:
> 1. Audit the physical architecture model, mathematical proofs, and current optimization strategy.
> 2. Inspect the telemetry logs and codebase for unexploited hardware balance opportunities.
> 3. Provide high-conviction, innovative, and aggressive optimization proposals to break the 1.0 s/token barrier.
> 4. Produce a detailed returning handoff prompt for the implementation agent (Gemini 3.8 Flash / Antigravity) to execute and benchmark.

---

## 3. Hardware Ground Truth & The Dual-Roofline Dilemma

Our measurements reveal a critical machine-balance asymmetry between the Ares emulator and physical SummerCart64 hardware:

$$\text{Ares Measured Total Step: } 446.04\text{M ticks (9.516 s/token)} \quad\longleftrightarrow\quad \text{Physical SC64 Step: } \sim 3.20\text{--}3.46\text{ s/token}$$

### Measured Profile Breakdown (24-Token Golden Decode)
*Log reference: `benchmarks/n64/results/ares-mac-falcon-full-gravity-2026-10-03.log`*

| Stage / Component | Ares Measured Ticks | Ares Wall Clock (@ 46.875 MHz) | Physical SC64 Floor (@ 24.5 MB/s PI) | Physical Bottleneck & Characteristics |
| :--- | :--- | :--- | :--- | :--- |
| **PI DMA Transfer** | 282,944,118 | **6.04 s** (63.4%) | **~2.03 s** (39.0%) | Ares simulates standard unaccelerated PI (~5.23 MB/s); SC64 achieves ~24.5 MB/s via read-pulse tuning ($49.8\text{ MB} / 24.5\text{ MB/s} = 2.03\text{ s}$) |
| **RSP INT4 GEMV** | 50,190,243 | **1.07 s** (11.3%) | **1.07 s** (32.8%) | Vectorized SIMD microcode (`rsp_gemv_i4v.S`) in RSP DMEM/IMEM (62.5 MHz) |
| **VR4300 FP32 Epilogue** | 53,072,048 | **1.13 s** (11.9%) | **1.13 s** (34.7%) | CPU FP32 affine dequantization: $y = S \cdot (\text{dot} - B \cdot \sum a)$ |
| **Attention + Mamba SSM**| 51,372,228 | **1.10 s** (11.5%) | **1.10 s** (33.8%) | RoPE, GQA softmax, causal conv, Mamba2 selective scan |
| **Norm & Quant** | 7,306,461 | **0.16 s** (1.6%) | **0.16 s** (4.9%) | Activation RMSNorm, int16/int8 quantization |
| **Total Non-DMA Compute**| **163,096,576** | **~3.48 s** | **~3.20–3.46 s** | **Ares is Bus-Bound (63.4% DMA); Physical SC64 is Compute-Bound (61.5% Compute)** |

### The Core Architectural Bottleneck
1. **The PI Floor**: Even with infinite compute, streaming 49.8 MB of weights over SC64 takes **2.03 s**. To reach **1.0 s/token**, we **MUST eliminate at least 50% of the byte traffic across the PI bus**.
2. **The Compute Floor**: Even with infinite PI bandwidth, non-DMA compute is **~3.2 s**. To reach **1.0 s/token**, we **MUST slash non-DMA compute by at least 68%**.
3. **The Conclusion**: Bandwidth-only or compute-only optimizations cannot reach the goal. Only **joint Zero-DMA/Zero-Compute skipping techniques** (skipping weight transfers AND skipping GEMVs) combined with radical microcode/pipelining efficiency can achieve 1.0 s/token.

---

## 4. Current State: Verified Optimizations & Negative Results

All optimizations are strictly gated behind compile-time flags in `benchmarks/n64/falcon_decoder.c`:

### Verified Wins (Pass 24/24 Bit-Exact Golden Decode)
1. **CPU/RSP Decoupled Lookahead (`-DT64_FALCON_LOOKAHEAD=1`)**:
   * Asynchronously launches the next head slab's RSP GEMV while the VR4300 CPU processes the current slab's FP32 epilogue.
   * *Safety Guard*: Restricts lookahead to RDRAM-pinned slabs (`s->pin`, slabs 0..6) to eliminate ring buffer DMA overwrite hazards.
   * *Gain*: Shaves **-7.20M ticks (-14.3% RSP wait time)**.
2. **CPU FP32 Epilogue Register Tiling (`-DT64_FALCON_EPI_OPT=1`)**:
   * 8-row accumulation tiling in floating-point registers `$f8..$f15`, precomputed `gsum_f32`, and loop unrolling.
   * *Gain*: Shaves **-4.97M ticks (-9.37% epilogue time / ~106 ms)**.
3. **Synergy Combination (`LOOKAHEAD=1` + `EPI_OPT=1`)**:
   * Bit-exact across all 24 tokens. Non-DMA compute reduced from ~3.48 s to **~2.94 s/token**.
4. **Attention Loop Unrolling (`-DT64_FALCON_ATTN_OPT=1`)**:
   * RoPE half-loop unrolled $\times 4$; Key dot-product unrolled $\times 4$ (strict sequential reduction tree); V accumulation unrolled $\times 8$. Preserves bit-exact `logit_milli`.
5. **Clustered Vocab Pack Permuter (`scripts/apply_vocab_permutation.py`)**:
   * Balanced k-means ($k=32, S=1024$) permuter that reorders tensor 0 slabs. RDRAM resident slabs retain **80.98% frequency mass** (0 DMA). Candidate shortlist of $K=13$ unpinned slabs achieves 100% token exactness on golden prompt, cutting LM head DMA by **3.83 MB/token**.

### Negative Results Ledger (Do NOT Re-implement As-Is)
* **In-Flight RSP SIMD Fixed-Point Epilogue (`-DT64_FALCON_RSP_EPILOGUE=1`)**:
  * Rounding error across 24 layers $\times$ 9 GEMVs causes token 15 to drift from `" Humphrelle"` to `" Humphrelon"`. Kept default-OFF.
* **Naive Unpermuted Vocab Shortlist (`-DT64_FALCON_VOCAB_SHORTLIST=1`)**:
  * Default pack slabs lack semantic clustering; requires $K \ge 25$ for greedy accuracy (zero DMA savings).
* **Unrestricted Streamed Head Lookahead**:
  * Asynchronous lookahead over unpinned streamed slabs causes ring buffer wrap-around collisions with active RSP DMAs.

---

## 5. Strategic Areas for Senior Auditor Exploration

Please scrutinize the codebase, documentation, and telemetry with particular focus on the following high-leverage domains:

### A. Contextual FFN Gating Sparsity (Zero-DMA + Zero-Compute)
* In Falcon-H1-Tiny, FFN expansion is $d_{\text{ffn}} = 768$ (12 groups of 64). SwiGLU computes: $\text{down}(\text{silu}(\text{gate}(x)) \odot \text{up}(x))$.
* Can we evaluate the gate projection first, measure group energy/magnitude across the 12 groups, and dynamically skip UP and DOWN projection GEMVs (and their PI DMAs) for low-energy groups?
* What is the activation sparsity threshold that preserves bit-exact or near-lossless output on the golden prompt?

### B. Inter-Layer Weight Streaming Pipelining
* Currently, layer execution is sequential: DMA weights $\to$ Compute GEMV $\to$ Epilogue $\to$ Next.
* The SummerCart64 allows asynchronous cartridge-to-RDRAM PI DMA while the CPU and RSP compute.
* Can we double-buffer layer weights in RDRAM Device 1 (`0x80400000..0x807FFFFF`), streaming layer $L+1$ weights over PI DMA *concurrently* while the RSP and CPU compute layer $L$?
* How does this interact with the 8 MiB Expansion Pak memory budget (~7.72–8.00 MiB resident)?

### C. RSP Microcode Optimization & Headroom
* Review `benchmarks/n64/rsp/rsp_gemv_i4v.S` and `benchmarks/n64/rsp/rsp_mamba_scan.S`.
* Are there pipeline stalls, load-use delays, or inefficient loop structures in the dual-issue VU/SU execution?
* Can we perform higher-precision fixed-point scaling (e.g. Q1.15 with error diffusion or dual-pass) to salvage the RSP epilogue without token 15 drift?

### D. Speculative Decoding & Alternative Paradigms
* Could an ultra-tiny draft model (e.g. 1-2 layer Mamba or linear n-gram predictor resident in RDRAM) propose 2-3 tokens, verified in a single batched $B>1$ pass of Falcon-H1?
* How would verification batching ($B=2,3$) map to the existing `sd_gemv_submit_batch2` harness?

---

## 6. Required Output

Please synthesize your analysis into a structured response that includes:
1. **Architectural Assessment**: Your evaluation of the current machine balance, bottlenecks, and the feasibility of 1.0 s/token.
2. **Prioritized Optimization Roadmap**: 3–5 concrete, high-ROI architectural interventions ranked by expected tick/DMA savings and risk.
3. **Specific Code & Mathematical Hypotheses**: Detailed technical formulation of each proposal (which functions to alter, register allocations, memory layouts).
4. **Returning Handoff Prompt**: A self-contained, actionable prompt designed for the implementation and benchmarking agent (Gemini 3.8 Flash / Antigravity) to begin coding and testing the highest-priority optimization immediately.
