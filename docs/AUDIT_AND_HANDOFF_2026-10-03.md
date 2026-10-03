# Comprehensive Senior Audit, Architectural Findings & Handoff Prompt

## Executive Summary
This document provides the definitive architectural audit of the **Falcon-H1-Tiny-90M-Instruct** Nintendo 64 LLM decoder implementation, analyzes the physical roofline balance on the Nintendo 64 + SummerCart64 platform, reports the state of active optimizations, and provides a clear operational handoff for incoming agents.

---

## 1. Subagent Lifecycle & Working Tree State
- **Subagent Cleanup**: All active subagents (`989957c9` - Attention optimization implementer, `d83b88e6` - Vocab clustered pack implementer) were cleanly terminated via `manage_subagents kill_all`.
- **Git Worktree Status**:
  - Location: `/Volumes/NVM/AI Coding Projects/Tensor64-work`
  - Active Branch: `claude/exciting-goodall-pnep0d` (strictly isolated from `main`).
  - Working tree state: **Clean** (`git status -s` is empty).
  - Clean HEAD commit: `8ee734d`.

---

## 2. Hardware Roofline Audit & Machine Balance

### Ares vs. Physical SummerCart64 Ground Truth (Updated with Empirical Ares SC64 Runs)

| Pipeline Stage / Component | Ares IPL3 Baseline (5.23 MB/s) | SC64 Conservative (`PWD=5`, 24.26 MB/s) | SC64 Aggressive (`PWD=3`, 36.19 MB/s) | Physical Nature & Limiting Factor |
|---|---|---|---|---|
| **PI DMA Transfer** | **6.14 s** (287.6M ticks) | **2.05 s** (96.17M ticks) | **1.38 s** (64.46M ticks) | Accelerated from 5.23 MB/s to 24.26–36.19 MB/s via SC64 PWD tuning |
| **RSP INT4 GEMV** | **1.07 s** (50.14M ticks) | **1.07 s** (50.14M ticks) | **1.07 s** (50.14M ticks) | Vectorized microcode (`rsp_gemv_i4v.S`) in RSP DMEM/IMEM (62.5 MHz) |
| **VR4300 FP32 Epilogue** | **1.14 s** (53.44M ticks) | **1.14 s** (53.44M ticks) | **1.14 s** (53.44M ticks) | CPU FP32 group affine dequantization ($y = S \cdot (\text{dot} - B \cdot \sum a)$) |
| **Attention + Mamba2 SSM** | **0.99 s** (46.44M ticks) | **0.99 s** (46.44M ticks) | **0.99 s** (46.44M ticks) | Causal conv, RoPE, GQA attention softmax, selective state scan |
| **Norm & INT16 Quant** | **0.16 s** (7.31M ticks) | **0.16 s** (7.31M ticks) | **0.16 s** (7.31M ticks) | Input/residual RMSNorm, activation quantization |
| **Total Non-DMA Compute** | **3.38 s** (158.42M ticks) | **3.38 s** (158.42M ticks) | **3.38 s** (158.42M ticks) | **Identical across bus regimes; strictly CPU/RSP compute-bound** |
| **Total Step Time** | **9.52 s** (446.05M ticks) | **5.43 s** (254.59M ticks) | **4.76 s** (222.88M ticks) | **SummerCart64 cuts latency by 1.75x–2.00x out of the box** |

### Core Architectural Finding
On SummerCart64, the decoder is **strictly compute-bound at ~3.38 s/token** (71.1% compute in aggressive mode). With PI DMA already reduced to 1.38–2.05 s, memory bus optimization alone cannot reach the target **1.0 s/token**. Reaching 1.0 s/token requires:
1. **Aggressive Lossy Co-Design & Pruning**: High-value lossy optimizations (dynamic FFN group skipping, aggressive vocab pruning, low-rank drafting) where semantic coherence is preserved.
2. **Pushing Custom RSP Microcode to Hardware Limits**: Full exploitation of RSP VU/SU dual-issue, vector multiply-accumulate pipelining, and fused epilogue dequantization.
3. **Multi-Token Prediction / Speculative Decoding**: Leveraging spare compute to emit multiple tokens per weight-streaming pass.

---

## 3. Verified Optimizations & Negative Results Ledger

### Verified Wins (Gated Behind Default-OFF Flags)
1. **CPU/RSP Lookahead Pipeline (`-DT64_FALCON_LOOKAHEAD=1`)**:
   - Overlaps CPU epilogue and Mamba evaluation with asynchronous RSP GEMVs.
   - Pinned slab restriction (`s->pin`, slabs 0..6) prevents ring buffer overwrites.
   - **Gain**: Cuts unoverlapped RSP wait ticks from 50.19M to **42.99M (-14.3% / ~153 ms)** per token.
2. **CPU FP32 Epilogue Register Tiling (`-DT64_FALCON_EPI_OPT=1`)**:
   - 8-row accumulation tiling in FPRs `$f8..$f15`, precomputed `gsum_f32`, and loop unrolling.
   - **Gain**: Cuts epilogue ticks from 53.07M to **48.10M (-9.37% / ~106 ms)** per token.
3. **Synergy Combination (`LOOKAHEAD=1` + `EPI_OPT=1`)**:
   - Bit-exact across all 24 golden tokens.
   - Trims non-DMA compute on SummerCart64 from ~3.20 s down to **~2.94 s/token**.
4. **Balanced K-Means Vocab Shortlisting Prototype (`scripts/gen_vocab_permutation.py`)**:
   - $k=32, S=1024$ balanced k-means with token frequency re-pinning.
   - Resident RDRAM slabs retain **80.98% frequency mass** (0 DMA).
   - $K=13$ is 100% exact on the golden prompt (saves 3.83 MB/token, 52% of DMA).
   - $K=21$ is 100% exact across 10 prompts (saves 1.18 MB/token).

### Negative Results (Do NOT Re-attempt Without New Design)
- **In-Flight RSP SIMD Fixed-Point Epilogue (`-DT64_FALCON_RSP_EPILOGUE=1`)**:
  - Rounding errors accumulate across 24 layers $\times$ 9 GEMVs, flipping token 15 from `" Humphrelle"` to `" Humphrelon"`. Gated OFF.
- **Naive Unpermuted Vocab Shortlist (`-DT64_FALCON_VOCAB_SHORTLIST=1`)**:
  - Contiguous slabs in default pack have arbitrary token IDs; exact only at $K=25$ (0 savings). Requires clustered pack permutation.
- **Unrestricted Asynchronous Head Lookahead**:
  - Caused ring buffer overwrite race with interrupt pump. Lookahead must remain restricted to pinned slabs.

---

## 4. Priority Roadmap for Long-Running Continuation Agent

### Priority 1: Attention & RoPE Inner-Loop Unrolling (Compute Win: ~100–200 ms)
- **Target File**: `benchmarks/n64/falcon_decoder.c` (`sd_attention` and `sd_rope`).
- **Mechanism**:
  - In `sd_attention`, unroll the 64-element inner loop over `SD_HD` for key dot-products by 4 or 8 with accumulator splitting (`dot0..dot3`) to cover the 5-cycle VR4300 FP latency.
  - In `sd_rope`, unroll the 32-element loop (`half = 32`) by 4 or 8.
  - Hoist invariant scale multiplications outside the token history loop.
- **Constraint**: Must be gated behind `-DT64_FALCON_ATTN_OPT=1` and pass the native golden test bit-identically.

### Priority 2: Clustered Pack Exporter & Shortlist Integration (DMA & Compute Win: ~0.82 s)
- **Target Files**: `scripts/apply_vocab_permutation.py` and `benchmarks/n64/falcon_decoder.c`.
- **Mechanism**:
  - Re-order tensor 0 in `data/falcon-h1-tiny-90m-g64.t64f` based on the permutation from `scripts/gen_vocab_permutation.py`.
  - Wire `sd_embed` lookup through `inv_perm` (32,768 `uint16_t` table).
  - Stream only the top $K=13$ slabs on the golden prompt, cutting 3.83 MB/token DMA and 50% of head GEMV compute.

### Priority 3: Contextual FFN Gating Sparsity (DMA & Compute Win: ~0.5–1.0 s)
- **Target File**: `benchmarks/n64/falcon_decoder.c` (SwiGLU FFN).
- **Mechanism**:
  - Measure gate activation energy across the 12 groups of 64 (`SD_FFN = 768`).
  - Skip UP and DOWN projection GEMVs for inactive groups using random-access PI DMA.

---

## 5. Golden Verification Command
Always verify zero model drift with the golden test harness before committing:
```bash
cd benchmarks/n64 && cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_MAX_NEW=24 \
   -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1 \
   -I. falcon_decoder.c host_smol/main_falcon.c -lm -o /tmp/native_falcon && \
T64_PACK="../../data/falcon-h1-tiny-90m-g64.t64f" /tmp/native_falcon
```
**Expected Golden Text**:
`Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17`
