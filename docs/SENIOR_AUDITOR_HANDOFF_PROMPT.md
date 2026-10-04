# Strategic Architectural Review & Co-Design Handoff: Falcon-H1-Tiny-90M on N64

> Historical handoff prompt. Its branch, checkout, Ares-accuracy, and mandatory-subagent instructions are superseded. Follow docs/REPOSITORY_WORKFLOW.md and the current Ares/hardware correlation guide instead.


> **Target Platform**: Nintendo 64 (NEC VR4300 64-bit CPU @ 93.75 MHz, Reality Coprocessor RSP @ 62.5 MHz, 8 MiB Expansion Pak RDRAM) + SummerCart64 Cartridge (~24–36 MB/s measured fast-PI DMA in Ares).  
> **Model Target**: Falcon-H1-Tiny-90M-Instruct (hybrid 18 Mamba2 SSM + 6 GQA Attention layers, $d_{\text{model}} = 512$, $d_{\text{ffn}} = 768$, 12 groups of 64, 32,768-token tied INT4 embedding/LM head).  
> **Mission Objective**: Drive greedy token decode latency from **3.63 s/token (measured in Ares guest with retimed RSP + fast LUTs)** toward **1.0 s/token**, primarily by eliminating the newly exposed **2.17 s/token CPU compute bottleneck (FP32 Epilogue 1.123 s + Attention/Mamba 1.048 s)** via in-flight RSP SIMD epilogue fusion, esoteric VR4300 hardware features, and speculative state management under the strict 8 MiB RDRAM ceiling.

---

## 1. Operating Environment & Mandatory Work Rules

* **Current Repository Policy**: This historical prompt is superseded. The single checkout is `/Volumes/NVM/AI Coding Projects/Tensor64` on `main`; run the main-only preflight before every repository operation.
* **Strict Protection**: **NEVER** clean, reset, or modify the canonical checkout at `/Volumes/NVM/AI Coding Projects/Tensor64` (uncommitted work lives there).
* **Toolchain Location**: Native arm64 macOS MIPS toolchain at `~/.local/share/n64-toolchain`:
  ```zsh
  export N64_INST=$HOME/.local/share/n64-toolchain
  export PATH=$N64_INST/bin:$PATH
  ```
* **Mandatory Subagent Policy (Cost & Speed Optimization)**:
  - Main orchestrator operates on **Gemini 3.8 Flash** at High effort for final coordination, hard architectural choices, and verification.
  - **DEFAULT TO DELEGATING** all mechanical, parallelizable, profiling, table updating, script creation, and build/run tasks to **Flash-Lite** (`model: "flash_lite"`) subagents. Note: `invoke_subagent` selects model only; reasoning effort is not configurable via the tool schema.
  - Multiple Ares emulator sessions can run in parallel on this host without interference.
  - Never accept a subagent's "verified" claim without re-running the command yourself. Ensure disjoint file edits across concurrent subagents.
* **Mandatory Golden Check**: Must pass with default flags before **every** commit:
  ```zsh
  cd benchmarks/n64 && cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_MAX_NEW=24 -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1 -I. falcon_decoder.c host_smol/main_falcon.c -lm -o native_falcon && T64_PACK=../../data/falcon-h1-tiny-90m-g64.t64f ./native_falcon
  ```
  **Expected Text Exactly**: `Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17`
  All behavior-changing optimizations must sit behind default-OFF flags (`0`).

---

## 2. Accurate Hardware Accounting & Machine Balance Shift

Always strictly distinguish between:
1. **Ares Guest Emulator ticks** (46.875 MHz, COP0 count register).
2. **Native Host seconds** (Apple Silicon host execution).
3. **Physical Console seconds** (Estimated; **NO physical SummerCart64 hardware measurements exist yet**; all fast-PI timings use SummerCart64 registers `PI_BSD_DOM1_PWD/RLS` in Ares).

### Step 10 Telemetry Evolution (46.875 MHz Guest Ticks)

| Metric | IPL3 Baseline (`PWD=-1`) | SC64 Aggressive (`PWD=3, RLS=1`) | SC64 Retimed RSP + Fast LUTs (`PWD=3, RLS=1`) | Hardware Interpretation / Status |
| :--- | :--- | :--- | :--- | :--- |
| **Total Step Latency** | 446.05M (9.516 s) | 194.50M (4.149 s) | **169.96M (3.626 s)** | Decode step $n=10$ |
| **Exposed DMA Wait (`dma_ticks`)** | 287.63M (6.136 s) | 26.03M (0.555 s) | **28.38M (0.605 s)** | CPU idle wait; ~1.38 s total DMA masked behind compute |
| **CPU Epilogue (`epilogue_ticks`)** | 53.44M (1.140 s) | 49.76M (1.062 s) | **52.64M (1.123 s)** | **NOW THE #1 BOTTLENECK (31.0% of step)** |
| **Attention + Mamba (`attn_ticks`)** | 46.44M (0.991 s) | 60.95M (1.300 s) | **49.11M (1.048 s)** | **NOW THE #2 BOTTLENECK (28.9% of step)** |
| **RSP GEMV (`rsp_ticks`)** | 50.14M (1.070 s) | 43.71M (0.932 s) | **33.13M (0.707 s)** | Down by 34.2% via 4-`lqv` staging (`rsp_gemv_i4v.S`) |
| **Quantization (`quant_ticks`)** | 3.48M (0.074 s) | 3.51M (0.075 s) | **3.58M (0.076 s)** | FP32 -> INT16 + scale calculation |
| **Norm & Activation (`norm_act_ticks`)** | 3.83M (0.082 s) | 3.77M (0.080 s) | **1.94M (0.041 s)** | Slashed by 48.5% via Fast LUTs (`falcon_luts.h`) |
| **Prefill (`n=14`)** | ~2.03B ticks | 2.03B ticks (43.38 s) | **1.67B ticks (35.69 s)** | Slashed by 7.69 s (-360M ticks) |

### The New Bottleneck Hierarchy
With RSP GEMV reduced to 0.707 s, the system is no longer RSP-bound or PI-bound:
$$\mathbf{\text{VR4300 CPU Compute (Epilogue 1.123 s + Attention/Mamba 1.048 s) = 2.171 s (60.0\% of decode step)}}$$
Reaching **1.0 s/token** requires eliminating >= 70% of this CPU compute floor.

---

## 3. Phase 1 Coherent Lossy Evaluation Summary & Decision Gate

Full evaluation report logged at [`docs/PHASE1_COHERENT_LOSSY_EVALUATION_2026-10-03.md`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64-work/docs/PHASE1_COHERENT_LOSSY_EVALUATION_2026-10-03.md) across 8 task domains (>4,600 decode steps):

1. **Approved & Integrated**:
   - `softmax_exp_lut_128`: 98.96% token agreement, max abs err 0.00186, bit-exact on golden prompt.
   - `silu_lut_256`: 84.38% token agreement, max abs err 0.00268, bit-exact on golden prompt.
   - Clustered Vocab Shortlist (7 pinned slabs + $K=21$ slabs): 68.75% argmax recall, saves 1.18 MB streaming. (Note: Zipf prior 80.98% is NOT conditional next-token hit rate).
2. **Rejected & Documented Negative Results (Do NOT re-attempt without new theoretical basis)**:
   - *Piecewise Polynomial Approximations*: Catastrophic divergence (cosine similarity drops to 0.07–0.12). Recurrent Mamba SSM state compounds even $10^{-4}$ polynomial errors exponentially across 24 layers.
   - *Dynamic Deployable FFN Group Gating*: Token agreement drops to 14.5%–25.0%. Group norms vary dynamically; static gate-norm estimates fail to route correct UP/DOWN channels.
   - *Static Middle Layer Removal*: Agreement < 20%, resulting in immediate syntactic repetition loops.

---

## 4. Prioritized Architectural Targets for the Review Agent

### Vector A: Attack the #1 Bottleneck — CPU FP32 Epilogue (1.123 s / 52.6M ticks)

1. **In-Flight RSP SIMD Fixed-Point Epilogue Fusion**:
   - *Root Cause of Divergence in Commit `c488897`*: The previous attempt quantized outputs to `int16_t` with Q15 scale and Q11 zero. The loss of dynamic range caused a 0.075 logit flip at token 15.
   - *Solution*: Accumulate partial sums directly in 32-bit vector accumulators on the RSP (`vmadl`/`vmadm`/`vmadn`). Fuse group scales and biases before writing out block-floating-point vectors to RDRAM. Completely eliminates the 1.123 s CPU epilogue.
2. **Esoteric VR4300 Features (MIPS III Assembly & Cache Exploits)**:
   - *64-bit Integer Doubleword Loads (`ld`/`sd`)*: The VR4300 is a 64-bit core with 32 general-purpose 64-bit registers. GCC 32-bit mode emits pairs of 32-bit `lw`/`sw`. Rewrite inner epilogue loops in MIPS III assembly using `ld`/`sd` to load 4 halfword dots in a single cycle.
   - *Create Dirty Exclusive (`cache 0x0D`)*: When writing output buffers or scratchpads, issue `cache 0x0D` to allocate the direct-mapped 16-byte D-cache line without fetching stale data from RDRAM. Completely eliminates RDRAM read bus stalls on output buffers.
   - *Load-to-Use Scheduling*: VR4300 has a 2-cycle load-use latency. Interleave independent unpack and math instructions across 2 cycles to eliminate pipeline bubbles.

### Vector B: Attention & Mamba SSM Scan Optimization (1.048 s / 49.1M ticks)

1. **VR4300 64-bit SWAR / Vectorization for Mamba SSM**:
   - In `sd_mamba_step`, state updates and dot products can be unrolled using 64-bit doubleword operations (`daddu`, `dsll`, `dsra`).
2. **D-Cache Thrashing Mitigation**:
   - VR4300 has an 8 KiB direct-mapped D-cache. When Mamba state ($2.25\text{ MiB}$) and activations collide on identical `addr % 8192`, cache lines thrash constantly. Align and pad critical scratch buffers to distinct cache sets.

### Vector C: Speculative Decoding ($B=2,3$) Under Strict 8 MiB RDRAM Ceiling

1. **Hard RDRAM Memory Budget**:
   - Base N64 (4 MiB) cannot run Falcon-H1-90M; Expansion Pak (8 MiB) is strictly required. Current resident heap is **6.78 MiB** (leaving only ~1.2 MiB for libdragon OS, stack, and framebuffers).
   - In ROM builds, `FALCON_PIN_SLABS=5` (not 7) and `SMOL_PROMPT_TRUNC=20` must be used to prevent heap collision with the 1 MiB DMA ring buffer at `0x80711800`.
2. **The Speculative Trap**:
   - Naively duplicating the 2.36 MB int16 Mamba state for speculative branch rollback will cause an instant Out-Of-Memory crash.
3. **Required Design**:
   - Implement a **Delta-State Rollback Ring** (storing only state deltas for the $B$ draft tokens) rather than full state copies.
   - Model $T_B / \mathbb{E}[\text{accepted tokens}]$ including intermediate vocab heads, verification costs, and draft time before committing N64 code.

---

## 5. Summary Reference Documents in Repo

- [`docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64-work/docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md): Section 8a (Table 8a measured telemetry) and Section 9 (co-design opportunities).
- [`docs/PHASE1_COHERENT_LOSSY_EVALUATION_2026-10-03.md`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64-work/docs/PHASE1_COHERENT_LOSSY_EVALUATION_2026-10-03.md): Full Phase 1 empirical evaluation across 8 task domains.
- [`benchmarks/n64/results/ares-mac-falcon-sc64-retimed-luts-full24-2026-10-03.log`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64-work/benchmarks/n64/results/ares-mac-falcon-sc64-retimed-luts-full24-2026-10-03.log): Full 24-token Ares guest telemetry log.
- [`benchmarks/n64/falcon_luts.h`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64-work/benchmarks/n64/falcon_luts.h): Fast nonlinear LUTs header.
- [`benchmarks/n64/rsp/rsp_gemv_i4v.S`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64-work/benchmarks/n64/rsp/rsp_gemv_i4v.S): Retimed 4-`lqv` vector GEMV microcode.
