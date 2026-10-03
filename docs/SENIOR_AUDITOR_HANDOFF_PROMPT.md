# Strategic Architecture Audit & Ideation Handoff

> **Target Platform**: Nintendo 64 (NEC VR4300 64-bit CPU @ 93.75 MHz, Reality Coprocessor RSP @ 62.5 MHz, 8 MiB Expansion Pak RDRAM) + SummerCart64 Cartridge (~24–50 MB/s tuned fast-PI DMA).  
> **Model Target**: Falcon-H1-Tiny-90M-Instruct (hybrid 18 Mamba2 SSM + 6 GQA Attention layers, $d_{\text{model}} = 512$, $d_{\text{ffn}} = 768$, 32,768-token tied INT4 embedding/LM head).  
> **Mission Objective**: Drive greedy token decode latency from **4.15 s/token (SummerCart64 measured)** toward **1.0 s/token**, primarily by attacking the **3.52 s/token non-DMA compute floor** via aggressive lossy co-design, deep custom RSP microcode, and exploiting esoteric VR4300 CPU architectural features.

---

## 1. Canonical Checkout & Environment

All development has been reconciled onto `main`:
* **Canonical Repository**: `/Volumes/NVM/AI Coding Projects/Tensor64` (mirror worktree at `/Volumes/NVM/AI Coding Projects/Tensor64-work`).
* **Active Branch**: `main` (clean, fully synchronized with `origin/main` at commit `a893458` or later).
* **Toolchain Location**: Native arm64 macOS MIPS toolchain at `~/.local/share/n64-toolchain` (`N64_INST=$HOME/.local/share/n64-toolchain`).
* **Headless Ares Runner**: `benchmarks/n64/tools/run_ares_mac.sh <rom.z64> <run_name> [timeout_s]`.
* **Model Pack**: `data/falcon-h1-tiny-90m-g64.t64f` (52,104,960 bytes, tied INT4 group-64 format).

---

## 2. STRICT OPERATING DIRECTIVE: NO BENCHMARKS OR TESTS

You have full machine access to read files, examine git history, inspect telemetry logs, and analyze microcode. 

> [!IMPORTANT]
> **DO NOT RUN ANY BENCHMARKS, EMULATOR SESSIONS, OR CODE TESTS.**  
> Your task is strictly cognitive, mathematical, and strategic:
> 1. Conduct an architectural audit of the machine balance, mathematical formulations, and current optimization strategy.
> 2. Develop theoretical roofline and performance estimation models based on peak RSP vector capabilities (500 MMAC/s) vs. VR4300 CPU throughput.
> 3. Formulate aggressive **lossy co-design** proposals where semantic coherence is preserved.
> 4. Devise esoteric VR4300 CPU exploits (64-bit SWAR, cache opcodes, branch likely, fast transcendentals) to push CPU compute to physical limits.
> 5. Output a detailed returning handoff prompt for the implementation agent (Gemini 3.8 Flash / Antigravity) to execute in the native simulation harness and on N64.

---

## 3. Empirical Ground Truth: The System is 86.4% Compute-Bound

On 2026-10-03, full 24-token benchmarks were directly executed in Ares with SummerCart64 fast-PI registers active (`PI_BSD_DOM1_PWD/RLS`), correcting earlier unaccelerated 1996 IPL3 Mask ROM assumptions:

$$\text{SummerCart64 Aggressive Step: } \mathbf{4.15\text{ s/token}} \quad\longleftrightarrow\quad \mathbf{86.4\%\text{ Non-DMA Compute (3.52 s)}}$$

| Component / Stage | Old IPL3 Baseline (5.23 MB/s) | SC64 Conservative (`PWD=5`, 50.4 MB/s) | SC64 Aggressive (`PWD=3`, 89.7 MB/s) | Physical Nature & Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill (14 tokens)** | 43.2 s (2,024M ticks) | **43.5 s** (2,038M ticks) | **43.4 s** (2,036M ticks) | 98%+ compute-bound (GEMV + Attention + Epilogue) |
| **Prefill LM Head** | 1.50 s (70.28M ticks) | **0.68 s** (31.68M ticks) | **0.50 s** (23.36M ticks) | 3.0x speedup with fast PI & Lookahead |
| **Decode Step ($n=1..24$)**| **9.52 s/token** | **4.60 s/token** | **4.15 s/token** | **2.30x overall decode speedup** |
| **PI DMA Wait per Token** | **6.14 s** (287.6M ticks) | **0.99 s** (46.3M ticks) | **0.55 s** (26.0M ticks) | Streaming 49.8 MB takes only **0.55 s** over fast PI |
| **RSP INT4 GEMV** | 1.07 s (50.19M ticks) | **0.92 s** (43.01M ticks) | **0.92 s** (43.01M ticks) | Overlapped with CPU via `T64_FALCON_LOOKAHEAD` |
| **VR4300 FP32 Epilogue** | 1.14 s (53.44M ticks) | **1.07 s** (49.81M ticks) | **1.07 s** (49.81M ticks) | Group affine dequantization; accelerated by `EPI_OPT` |
| **Attention + Mamba SSM**| 1.10 s (51.37M ticks) | **1.25 s** (58.50M ticks) | **1.23 s** (57.79M ticks) | RoPE, GQA softmax, causal conv, Mamba2 scan |
| **Norm & INT16 Quant** | 0.16 s (7.31M ticks) | **0.16 s** (7.26M ticks) | **0.16 s** (7.26M ticks) | Input/residual RMSNorm, activation quantization |
| **Total Non-DMA Compute**| **3.38–3.52 s** (165.1M ticks)| **3.52 s** (165.1M ticks) | **3.52 s** (165.1M ticks) | **COMPUTE FLOOR: Accounts for 86.4% of decode time** |
| **Generated Output** | `"Gravity is..."` | Exact match | Exact match | `"Gravity is a force of attraction between two bodies..."` |

### Core Architectural Bottleneck
1. **The Physical Compute Wall**: Because SummerCart64 drops PI DMA transfer of the entire 49.8 MB weight pack to **0.55 s**, memory bandwidth is no longer the primary limiter. Even with a zero-cycle instantaneous bus, decode latency is pinned at **3.52 s/token**.
2. **The 1.0 s/token Mandate**: Reaching 1.0 s/token strictly requires **eliminating >= 72% of the compute** ($3.52\text{ s} \to \sim 0.65\text{ s}$) while maintaining DMA under 0.35 s.
3. **The Strategic Realization**: Incremental micro-optimizations (saving 5–10% compute) cannot bridge the gap from 3.52 s to 1.0 s. Reaching 1.0 s/token demands **aggressive lossy co-design** (structural skipping that eliminates compute and DMA simultaneously) paired with **pushing custom RSP microcode and VR4300 esoteric features to their absolute physical limits**.

---

## 4. Strategic Focus Areas for Your Audit

Please focus your audit on the following four high-leverage domains:

### A. Primary Initial Focus: Aggressive Lossy Co-Design
* **Shift from Bit-Exact to Coherent Lossy**:
  * Strict bit-exact floating-point matching against FP32 reference models severely restricts optimization headroom. The primary target is **preserving semantic coherence, fluency, and reasoning accuracy** while unlocking radical structural shortcuts.
* **Native Simulation First Protocol**:
  * Any proposed lossy semantic or numeric changes must **first be validated for linguistic coherence in a native simulation harness on the host** before committing engineering time to N64 assembly and C implementation.
* **Key Lossy Candidates to Audit & Formulate**:
  1. **Contextual FFN Group Gating / Activation Pruning (Zero-DMA + Zero-Compute)**:
     - In Falcon-H1-Tiny, FFN expansion is $d_{\text{ffn}} = 768$ (12 groups of 64). SwiGLU: $\text{down}(\text{silu}(\text{gate}(x)) \odot \text{up}(x))$.
     - By evaluating the gate projection first, can we compute group activation energy and dynamically skip 40%–60% of dormant UP and DOWN projection groups?
     - Cartridge PI DMA is random-access at word granularity: skipping dormant groups eliminates both weight streaming (~7.5 MB/token) and RSP/CPU compute (~400 ms/token).
     - Formulate the mathematical thresholding rule, group sorting strategy, and predictor mechanism.
  2. **Aggressive Clustered Vocabulary Shortlisting**:
     - Using balanced k-means clustering ($k=32, S=1024$), RDRAM resident slabs (slabs 0..6) retain 81% of token frequency mass.
     - Can we aggressively prune candidate unpinned slabs to $K=4..8$ (evaluating >= 85% of mass with 0 DMA)? What is the perplexity/coherence tradeoff?
  3. **Multi-Token Prediction / Speculative Drafting**:
     - Since streaming weights over SC64 takes 0.55 s, emitting multiple tokens per weight-streaming pass amortizes the memory bus cost.
     - Can a tiny draft mechanism resident in RDRAM (e.g., a 1-2 layer Mamba or n-gram cache) propose 2–3 tokens, verified in a single batched $B>1$ pass of Falcon-H1 using the existing `sd_gemv_submit_batch2` harness?
  4. **Dynamic Layer Skipping / Early Exit**:
     - Can middle Mamba/Attention layers be selectively bypassed or evaluated with reduced state updates for simple decode tokens?

### B. Full Utilization of Custom RSP Microcode
* **Hardware Ceiling**:
  * The RSP Vector Unit (VU) runs at 62.5 MHz with 8 parallel 16-bit vector lanes $\to$ **500 MMAC/s peak theoretical throughput**.
  * Contrast with VR4300 CPU (93.75 MHz scalar MIPS III, single FP multiplier with latency hazards).
* **Microcode Audit Areas (`benchmarks/n64/rsp/`)**:
  * Review `rsp_gemv_i4v.S` (vectorized INT4 GEMV) and `rsp_mamba_scan.S` (Mamba2 SSM scan).
  * Identify pipeline bubbles: Are vector multiply-accumulate instructions (`VMACF`, `VMUDM`) stalling on vector register load-use delays?
  * **Dual-Issue Scheduling**: The RSP can dual-issue one Scalar Unit (SU) instruction (address computation, loads, branches) and one Vector Unit (VU) instruction in the same cycle. Is the inner loop achieving near 100% dual-issue efficiency?
  * **Fused Vector Epilogue**: Can group affine dequantization ($y = S \cdot (\text{dot} - B \cdot \sum a)$) be executed directly inside RSP DMEM/accumulators in fixed-point (e.g. Q1.15 with error diffusion) to completely eliminate the 1.07 s CPU epilogue?
* **Theoretical Modeling**:
  * Construct a formal roofline model: What is the absolute minimum cycle count achievable on the RSP for a 512-dimension INT4 GEMV?

### C. Esoteric & Deep Exploitation of VR4300 CPU Architecture
The NEC VR4300 (MIPS III 64-bit RISC @ 93.75 MHz) possesses unique silicon quirks and architectural mechanisms that are completely unexploited in standard C compilation. Explore aggressive, unconventional techniques:
1. **64-Bit MIPS III Doubleword Operations & SWAR (SIMD Within A Register)**:
   * The VR4300 has thirty-two full 64-bit general purpose registers (`$0..$31`). Even in 32-bit mode, 64-bit instructions (`ld`, `sd`, `daddu`, `dsll`, `dsra`, `dmult`) are fully operational.
   * Can we use 64-bit GPRs for SWAR integer processing: packing eight 8-bit activations or four 16-bit values into a single register to perform parallel additions, thresholding, and sign-masking in a single cycle without touching the FPU?
2. **Hardware Cache Opcode Manipulation (`cache` instruction)**:
   * The VR4300 features explicit Cop0 cache manipulation instructions (opcode 0x2F).
   * **Create Dirty Exclusive (`Create_Dirty_Exc_D`, code 0x1D)**: Allocates a line in the 8 KiB Data Cache *without reading from RDRAM*. When writing output buffers, scratchpads, or logits, can we use `Create Dirty Exclusive` to completely eliminate read-miss stall cycles on write allocation?
   * Software line prefetching via `Hit_Writeback_D` or manual line pre-touching to eliminate load latency.
3. **Branch Likely Instructions (`bnel`, `beql`, `bgezall`)**:
   * On the VR4300, a branch likely instruction nullifies (skips) the delay-slot instruction when the branch is not taken.
   * In unrolled loops (RoPE, RMSNorm, activation quantization), can Branch Likely eliminate pipeline bubbles and branch hazards?
4. **Integer Bit-Twiddling for Fast Transcendentals (No FPU Stalls)**:
   * `expf` (in softmax) and `silu` (in SwiGLU) currently induce substantial FPU latency stalls.
   * Can we exploit IEEE 754 float representation via integer bit-hacks (e.g. Schraudolph's algorithm or table-driven float exponentiation) in 64-bit GPRs to compute fast approximate exp and silu in 2–3 integer ALU cycles?
   * Fast inverse square root (`rsqrt`) bit-hack adapted for MIPS integer registers to replace slow hardware `sqrtf`/`div.s`.
5. **Coprocessor 1 (FPU) Paired Loads (`ldc1` / `sdc1`) & FR=1 Mode**:
   * Exploiting full 64-bit FPU registers (`$f0..$f31` in `Status.FR=1` mode) to load two 32-bit floats simultaneously in one cycle, cutting memory bandwidth instructions in half.

### D. Balanced Compute & Memory Speed
* Since SummerCart64 transfers weights at 50–90 MB/s, how can any spare compute capacity be utilized for sophisticated dequantization (e.g., non-linear scaling, outlier channel retention) or multi-token prediction?
* Provide a cost-benefit prioritization matrix: Rank proposals by **expected latency reduction vs. implementation complexity**.

---

## 5. Required Deliverables

Please synthesize your audit into a structured document containing:
1. **Architectural Evaluation & Theoretical Roofline Model**: Peak RSP vs. CPU throughput and the definitive mathematical limits on reaching 1.0 s/token.
2. **Prioritized Lossy Co-Design Roadmap**: Detailed formulation of the top 3–4 aggressive lossy optimizations (mathematical definitions, data layouts, expected compute/DMA savings).
3. **Custom RSP Microcode Optimization Plan**: Specific register allocations, dual-issue scheduling patterns, and fused epilogue strategies.
4. **Esoteric VR4300 Hardware Proposals**: Concrete assembly and C patterns for 64-bit SWAR, cache opcodes, fast integer transcendentals, and FPU pairing.
5. **Returning Handoff Prompt**: A self-contained, actionable prompt directed to the implementation agent (Gemini 3.8 Flash / Antigravity) detailing the exact native simulation experiments and N64 code changes to execute next.
