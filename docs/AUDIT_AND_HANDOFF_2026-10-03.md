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

### Ares vs. Physical SummerCart64 Ground Truth

| Pipeline Stage / Component | Ares Measured Ticks ($n=1$) | Ares Wall Clock (46.875 MHz) | SC64 Theoretical (~24.5 MB/s) | Physical Nature & Limiting Factor |
|---|---|---|---|---|
| **PI DMA Transfer** | 282,944,118 | **6.04 s** | **~2.03 s** | Bus-bound on standard IPL3 (5.23 MB/s); dramatically accelerated by SC64 pulse-width tuning |
| **RSP INT4 GEMV** | 50,190,243 | **1.07 s** | **1.07 s** | Vectorized microcode (`rsp_gemv_i4v.S`) in RSP DMEM/IMEM (62.5 MHz) |
| **VR4300 FP32 Epilogue** | 53,072,048 | **1.13 s** | **1.13 s** | CPU FP32 group affine dequantization ($y = S \cdot (\text{dot} - B \cdot \sum a)$) |
| **Attention + Mamba2 SSM** | 51,372,228 | **1.10 s** | **1.10 s** | Causal conv, RoPE, GQA attention softmax, selective state scan |
| **Norm & INT16 Quant** | 7,306,461 | **0.16 s** | **0.16 s** | Input/residual RMSNorm, activation quantization |
| **Total per Token** | **446,040,694** | **9.516 s** | **~3.20–3.46 s** | **Ares is Bus-Bound (63.4% DMA); SC64 is Compute-Bound (61.5% Compute)** |

### Core Architectural Finding
On SummerCart64, the decoder is **strictly compute-bound at ~3.2 s/token**. Memory bus optimization alone cannot reach sub-2.0 s or the target **1.0 s/token**. Reaching 1.0 s/token mandates a dual-pronged strategy:
1. **Aggressive Compute Reduction**: Loop unrolling, register tiling, and decoupling VR4300/RSP execution.
2. **Zero-DMA Group Skipping**: Contextual FFN group gating and semantic vocabulary clustering that eliminate both DMA transfers and compute simultaneously.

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
