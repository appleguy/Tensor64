# Handoff: Falcon-H1-90M N64 + SummerCart64 Optimization (2026-10-03)

This handoff documents the exact state, verification methodology, hardware roofline model, and next actions for optimizing Falcon-H1-Tiny-90M decode latency toward 1.0 s/token on Nintendo 64 + SummerCart64.

---

## 1. Repository & Branch State
- **Worktree**: `/Volumes/NVM/AI Coding Projects/Tensor64-work`
- **Active Branch**: `claude/exciting-goodall-pnep0d`
- **Current HEAD**: [`8707e19`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64-work) (Clean, fully synchronized with `origin/claude/exciting-goodall-pnep0d`).
- **Canonical Repo**: `/Volumes/NVM/AI Coding Projects/Tensor64` (`main` was cleanly fast-forwarded to `8f5b2de` earlier per user instruction).
- **Expansion Pak & Memory Budget**: Strict 8 MiB RDRAM requirement. Pinned ring buffer at `0x80711800` in Device 1. Total resident footprint is ~7.71–8.00 MiB.

---

## 2. Environment & Tooling
- **Native macOS arm64 Toolchain**:
  - Located at: `~/.local/share/n64-toolchain` (`mips64-elf-gcc 16.2.0`, `mkdfs`, `n64tool`, `n64.mk`).
  - Set environment:
    ```bash
    export N64_INST=$HOME/.local/share/n64-toolchain
    export PATH=$N64_INST/bin:$PATH
    ```
- **Ares N64 Emulator (macOS)**:
  - Binary: `/Applications/ares.app/Contents/MacOS/ares`
  - Launch method: `open -a /Applications/ares.app <patched_rom.z64>`
  - ROM header patch: Bytes `0x3b..0x3d` must be patched to ASCII `NZL` (seek 59) so Ares allocates 32 KB SRAM for benchmarking outputs. Output logs are read via `strings <name>.ram`.
- **Model Data**:
  - Packed weights: `data/falcon-h1-tiny-90m-g64.t64f` (relative to worktree root).
  - Sidecar centroid / permutation scripts: `scripts/gen_vocab_permutation.py`.

---

## 3. Physical Machine Balance & Roofline Model

### Ares vs. Physical Hardware Baseline (Step n=1, 46.875 MHz Ticks)
Measured from full-prompt Ares benchmark (`benchmarks/n64/results/ares-mac-falcon-full-gravity-2026-10-03.log`):

| Subsystem | Ares Ticks (n=1) | Ares Time (s) | Notes |
|---|---|---|---|
| **PI DMA Wait** | 282,944,118 | **6.04 s** | Dominated by IPL3 standard cartridge bus (~5.23 MB/s streaming 49.8 MB) |
| **RSP GEMV Wait** | 50,190,243 | **1.07 s** | Vectorized INT4 GEMV microcode |
| **CPU FP32 Epilogue** | 53,072,048 | **1.13 s** | Group affine dequantization on VR4300 CPU |
| **Attention + Mamba** | 51,372,228 | **1.10 s** | Causal conv, SSM parameter scaling, RoPE, GQA softmax |
| **Quantization & Norm**| 7,306,461 | **0.16 s** | Input/residual RMSNorm and INT16 activation quantization |
| **Total Step Time** | **446,040,694** | **9.516 s** | **Bus-Bound under Ares** |

### SummerCart64 Hardware Projection (~24.5 MB/s)
- **PI Bus Floor**: $49.8\text{ MB} / 24.5\text{ MB/s} = \mathbf{2.03\text{ s/token}}$.
- **Baseline Non-DMA Compute**: $1.07\text{ s} + 1.13\text{ s} + 1.10\text{ s} + 0.16\text{ s} = \mathbf{\sim 3.46\text{ s/token}}$ (or $\sim 3.20\text{ s}$ without overhead).
- **Core Insight**: Under SummerCart64, the system is strictly **compute-bound at ~3.2–3.4 s/token**. Reaching sub-2.0 s and targeting 1.0 s requires aggressive compute reduction (overlapping RSP and CPU, optimizing inner loops, and skipping dormant weights via shortlisting/sparsity).

---

## 4. Completed Work & Feature Matrix

All optimizations are gated behind preprocessor defines (default OFF) to ensure baseline builds remain untouched:

### A. Vectorized Int16 Mamba2 Scan Overlay
- **Files**: `benchmarks/n64/rsp/rsp_mamba_scan.S`, `benchmarks/n64/rsp/mamba_scan.c`
- **Flag**: `-DT64_FALCON_INT16_MAMBA=1` (Active in baseline).
- **Status**: Fixed 24-bit immediate in `andi` via `lui`/`ori`/`and` in commit `5b5dcb2`. Verified bit-exact. Cuts Mamba compute from ~900 ms down to ~26 ms.

### B. CPU/RSP Lookahead Pipeline
- **File**: `benchmarks/n64/falcon_decoder.c`
- **Flag**: `-DT64_FALCON_LOOKAHEAD=1` (Default OFF).
- **Status**: Bit-exact natively and on Ares.
- **Mechanism & Fix**: Decouples VR4300 and RSP execution during layer projections (Q, K, V, FFN). Solved an asynchronous ring-buffer overwrite hazard by restricting head lookahead strictly to RDRAM-pinned slabs (`s->pin`, 0..6).
- **Measured Gain**: Reduces unoverlapped RSP wait ticks from 50.19M down to **42.99M (-14.3% / ~153 ms)** per token.

### C. CPU FP32 Epilogue Optimization
- **File**: `benchmarks/n64/falcon_decoder.c`
- **Flag**: `-DT64_FALCON_EPI_OPT=1` (Default OFF).
- **Status**: Bit-exact across all 24 golden tokens and logits.
- **Mechanism**: Eliminates VR4300 FPR register stack spills by 8-row accumulation tiling in `$f8..$f15`; precomputes `gsum_f32` during activation quantization to remove `cvt.s.w` instructions; unrolls inner loops.
- **Measured Gain**: Reduces epilogue ticks from 53.07M down to **48.10M (-9.37% / ~106 ms)** per token.

### D. Combined Synergy (`LOOKAHEAD=1` + `EPI_OPT=1`)
- **Status**: Verified bit-exact on native host and Ares.
- **Measured Gain**: Both gains operate constructively without interference. Shaves **~260 ms** of non-DMA compute per token, bringing SC64 projected decode time down from ~3.20 s to **~2.94 s/token**.

### E. Balanced K-Means Vocabulary Shortlisting (Feasibility & Tooling)
- **Tool**: `scripts/gen_vocab_permutation.py`
- **Status**: Feasibility study complete; script implemented and verified.
- **Findings**:
  - Unpermuted vocab was exact only at $K=25$ (saving 0 bytes).
  - Balanced k-means ($k=32, S=1024$) with token frequency re-pinning concentrates **80.98% frequency mass** into the 7 RDRAM-pinned slabs (0 ROM DMA bytes).
  - $K=13$ is 100% exact on the golden prompt (saves 3.83 MB / 52% of streamed head bytes).
  - $K=21$ is 100% exact across all 10 evaluated test prompts (224 steps, saves 1.18 MB/token).
  - $K=8$ achieves 95.1% hit rate across all prompts, saving **5.01 MB/token** (~0.96 s on Ares, **~0.82 s on SC64**).

### F. Negative Results Documented (Do Not Re-Attempt without Redesign)
- **In-Flight RSP SIMD Fixed-Point Epilogue (`-DT64_FALCON_RSP_EPILOGUE=1`)**: Single-layer PSNR is > 100 dB, but accumulated rounding across 24 layers $\times$ 9 GEMVs causes greedy decode to flip token 15 from `" Humphrelle"` to `" Humphrelon"` (logit gap 0.075). Sweeps across Q-formats (Q14–Q16 scale, Q10–Q12 zero) did not eliminate the flip. Kept default OFF.

---

## 5. Golden Verification Procedure

Before making any new commits, verify that the golden test command passes cleanly:

```bash
cd benchmarks/n64
cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_MAX_NEW=24 \
   -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1 \
   -I. falcon_decoder.c host_smol/main_falcon.c -lm -o native_falcon
T64_PACK="../../data/falcon-h1-tiny-90m-g64.t64f" ./native_falcon
```

**Expected Golden Output**:
```
Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17
```

---

## 6. Next Actions for Continuing Workers

1. **Unroll Attention & Mamba Inner Loops (High-ROI Compute Optimization)**:
   - As documented in the profiling assessment, unroll the 64-element inner loops in `sd_attention` (dot product and V weighted sum) and `sd_rope` in `falcon_decoder.c`.
   - Hoist the head scaling factor `scale` outside the context token history loop.
   - Target: shave 5–10M ticks (~100–200 ms) from the 51M-tick attention block.

2. **Integrate K-Means Clustered Pack for Exact Shortlisting (High-ROI Memory Optimization)**:
   - Use `scripts/gen_vocab_permutation.py` to produce cluster-permuted weight tensors and an inverse token lookup table.
   - Wire `sd_embed` through `inv_perm` and load the 64 KiB `falcon_vocab_centroids.bin` sidecar.
   - At $K=13$, this will achieve 100% exact output on the golden prompt while skipping 12 unpinned slabs, saving **3.83 MB/token** and cutting compute/DMA by **~0.6–0.7 s**.

3. **Contextual FFN Gating Sparsity**:
   - In `falcon_decoder.c`, evaluate gate energy across the 22 groups of 64. Groups with near-zero gate activations can skip UP and DOWN projection slabs.
   - Because cartridge PI DMA allows arbitrary byte/word random-access, skipping dormant FFN groups directly cuts ROM streaming and RSP execution without architectural penalties.
