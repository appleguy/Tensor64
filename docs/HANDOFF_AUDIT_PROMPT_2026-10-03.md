# Handoff Prompt: Single-Pass Senior Audit & Continuation for Falcon-H1-90M on Nintendo 64 + SummerCart64

> Historical prompt. Its branch and multiple-checkout rules are obsolete. Current repository instructions are in docs/REPOSITORY_WORKFLOW.md: one checkout at /Volumes/NVM/AI Coding Projects/Tensor64, main only.


## Mission
You are an expert AI system architect and performance engineer tasked with conducting a **single-pass audit** of the Falcon-H1-Tiny-90M Nintendo 64 LLM decoder codebase, assessing the physical hardware roofline balance, synthesizing high-ROI findings, and orchestrating subsequent optimization cycles toward **1.0 s/token** on N64 + SummerCart64.

---

## 1. Environment & Workspace Map
- **Worktree Root**: `/Volumes/NVM/AI Coding Projects/Tensor64-work`
- **Active Branch**: `claude/exciting-goodall-pnep0d` (Clean, synchronized with `origin/claude/exciting-goodall-pnep0d` at commit `8ee734d`).
- **Canonical Repo**: `/Volumes/NVM/AI Coding Projects/Tensor64` (`main` is at `8f5b2de`). Do not dirty or alter this repo unless requested.
- **Mac arm64 N64 Toolchain**:
  - Located at: `~/.local/share/n64-toolchain` (`mips64-elf-gcc 16.2.0`, `mkdfs`, `n64tool`, `n64.mk`).
  - Required Environment:
    ```bash
    export N64_INST=$HOME/.local/share/n64-toolchain
    export PATH=$N64_INST/bin:$PATH
    ```
- **Ares N64 Emulator (macOS)**:
  - Binary: `/Applications/ares.app/Contents/MacOS/ares`
  - Run method: `open -a /Applications/ares.app <patched_rom.z64>`
  - ROM Header Requirement: Bytes `0x3b..0x3d` must be patched to ASCII `NZL` (seek 59) so Ares maps 32 KB SRAM for benchmarking outputs (`printf 'NZL' | dd of=<rom.z64> bs=1 seek=59 conv=notrunc`).
  - Results Inspection: Read with `strings <rom_dir>/<rom_name>.ram | grep T64BENCH`.
- **Model Data**:
  - Pack: `data/falcon-h1-tiny-90m-g64.t64f` (relative to worktree root).
  - Format: `T64FHM01` (group-64 INT4 quantized weights with planar lo/hi 16-bit dot accumulators and per-group affine scales/biases).
- **Expansion Pak & Memory Budget**: Strict 8 MiB RDRAM requirement. PI DMA incoming ring buffer is isolated in RDRAM Device 1 (`0x80711800`).

---

## 2. The Golden Verification Anchor (Zero Drift Requirement)
Before creating any commits or accepting code modifications, you must verify **zero model drift** on the golden test prompt using the native test harness:

```bash
cd benchmarks/n64
cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_MAX_NEW=24 \
   -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1 \
   -I. falcon_decoder.c host_smol/main_falcon.c -lm -o native_falcon
T64_PACK="../../data/falcon-h1-tiny-90m-g64.t64f" ./native_falcon
```

**Expected Exact Output**:
```
Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17
```
*(All 24 generated tokens and their `logit_milli` logit values must match bit-identically).*

---

## 3. Physical Machine Balance & Measured Roofline State

From the verified full-prompt Ares benchmark log (`benchmarks/n64/results/ares-mac-falcon-full-gravity-2026-10-03.log`):

| Subsystem Component | Measured Ares Ticks (n=1) | Ares Wall Time (46.875 MHz) | Physical State & Dynamics |
|---|---|---|---|
| **PI DMA Wait** | 282,944,118 | **6.04 s** | Dominated by IPL3 standard cartridge bus (~5.23 MB/s streaming 49.8 MB) |
| **RSP GEMV Wait** | 50,190,243 | **1.07 s** | Vectorized INT4 GEMV microcode (`rsp_gemv_i4v.S`) |
| **CPU FP32 Epilogue** | 53,072,048 | **1.13 s** | Group affine dequantization on VR4300 CPU |
| **Attention + Mamba** | 51,372,228 | **1.10 s** | Causal conv, SSM parameter scaling, RoPE, GQA softmax |
| **Quantization & Norm**| 7,306,461 | **0.16 s** | Input/residual RMSNorm and INT16 activation quantization |
| **Total Step Time** | **446,040,694** | **9.516 s** | **Bus-Bound under Ares** |

### Critical Architectural Finding:
- On physical hardware with **SummerCart64 (SC64)** achieving **23.8–25.0 MB/s** under tuned pulse-width `PI_BSD_DOM1_PWD`, streaming 49.8 MB drops to **2.03 s/token**.
- Baseline non-DMA compute is **~3.20–3.46 s/token**.
- **Crucial Takeaway**: On SummerCart64, the decoder is **strictly compute-bound at ~3.2 s/token**. It cannot reach sub-2.0 s or the 1.0 s/token goal by memory bandwidth alone. Substantial compute reductions (and zero-DMA skipping) are mandatory.

---

## 4. Current Codebase Features & Negative Results Ledger

### Implemented & Verified Wins (Gated behind compiler flags, default OFF):
1. **RSP Mamba2 Scan Overlay Fix**:
   - `benchmarks/n64/rsp/rsp_mamba_scan.S` (commit `5b5dcb2`). Fixed 24-bit immediate in `andi` using `lui`/`ori`/`and`. Unblocked N64 toolchain assembly.
2. **CPU/RSP Lookahead Pipeline (`-DT64_FALCON_LOOKAHEAD=1`)**:
   - `benchmarks/n64/falcon_decoder.c` (commit `668482b`). Overlaps CPU epilogue and Mamba evaluation with asynchronous RSP GEMV.
   - Restricts lookahead to RDRAM-pinned head slabs (`s->pin`, slabs 0..6) to eliminate asynchronous ring buffer overwrite hazards.
   - **Measured Gain**: Reduces unoverlapped RSP wait ticks from 50.19M down to **42.99M (-14.3% / ~153 ms)** per token.
3. **CPU FP32 Epilogue Optimization (`-DT64_FALCON_EPI_OPT=1`)**:
   - `benchmarks/n64/falcon_decoder.c` (commit `9fa03a1`). Eliminates VR4300 FPR register stack spills via 8-row accumulation tiling (`$f8..$f15`), precomputes `gsum_f32`, and unrolls inner loops.
   - **Measured Gain**: Reduces epilogue ticks from 53.07M down to **48.10M (-9.37% / ~106 ms)** per token.
4. **Combined Synergy (`LOOKAHEAD=1` + `EPI_OPT=1`)**:
   - Verified bit-exact. Cuts non-DMA compute on SummerCart64 from ~3.20 s down to **~2.94 s/token**.
5. **Balanced K-Means Vocab Shortlisting**:
   - `scripts/gen_vocab_permutation.py` (commit `9fa03a1`). Dequantizes tensor 0, runs balanced k-means ($k=32, S=1024$), and sorts clusters by token frequency.
   - Pinned slabs 0..6 retain **80.98% frequency mass** in RDRAM (0 DMA).
   - $K=13$ is 100% exact on the golden prompt (saves 3.83 MB/token, 52% of DMA).
   - $K=21$ is 100% exact across all 10 evaluated test prompts (224 steps, saves 1.18 MB/token).
   - $K=8$ achieves 95.1% multi-prompt exactness, saving **5.01 MB/token** (~0.96 s on Ares, **~0.82 s on SC64**).

### Negative Results (Do NOT re-implement without redesign):
- **In-Flight RSP SIMD Fixed-Point Epilogue (`-DT64_FALCON_RSP_EPILOGUE=1`)**: Single-layer PSNR > 100 dB, but accumulated rounding across 24 layers $\times$ 9 GEMVs causes greedy decode to flip token 15 from `" Humphrelle"` to `" Humphrelon"` (logit gap 0.075). Sweeps across Q-formats did not restore exactness. Gated OFF.

---

## 5. Audit Tasks for the Incoming Auditor
1. **Audit `falcon_decoder.c`**:
   - Review lookahead syncpoint management (`rspq_syncpoint_wait`) and metadata retention (`s->meta_hold`).
   - Audit the FP32 epilogue loop unrolling and ensure no cache line false-sharing exists.
2. **Audit Section 9 & Table 8a in `docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md`**:
   - Verify that all recorded ticks and seconds are accurately attributed to Ares guest vs. native host vs. derived SC64 estimates.
3. **Audit Pack Export & K-Means Integration**:
   - Evaluate `scripts/gen_vocab_permutation.py` against `experiments/open_checkpoints/export_falcon_h1_g64.py`.

---

## 6. Optimization Roadmap for the Long-Running Agent

### High-ROI Priority 1: Unroll Attention & Mamba Loops (Compute)
- In `falcon_decoder.c`, unroll the 64-element inner loops in `sd_attention` (key-dot-product and V weighted sum) and `sd_rope`.
- Hoist head scaling factor `scale` outside the token history loop.
- Target: Shave 5–10M ticks (~100–200 ms) from the 51M-tick attention block.

### High-ROI Priority 2: Cluster-Permuted Pack Export (Memory & DMA)
- Use `scripts/gen_vocab_permutation.py` to rewrite tensor 0 in the `.t64f` pack format, generating an updated pack with semantic slab clusters.
- Wire `sd_embed` via the inverse permutation table.
- At $K=13$, stream only 13 unpinned slabs on the golden prompt, cutting DMA by 3.83 MB/token and head compute by ~50%.

### High-ROI Priority 3: Contextual FFN Gating Sparsity (Memory & Compute)
- In `falcon_decoder.c`, measure gate energy across the 12 groups of 64 in the SwiGLU FFN (`SD_FFN = 768`).
- Where group energy is below threshold, skip UP and DOWN projection GEMVs using random-access PI DMA.

---

## 7. Operating Principles
- **Sub-Agent Delegation**: Extensively delegate discrete tasks to sub-agents (assembly, C implementation, benchmark runs, doc updates). Use lighter models (`flash_lite`) where appropriate.
- **Never Touch `main`**: All commits must go directly to `origin/claude/exciting-goodall-pnep0d`.
- **Zero Hallucination / Independent Re-Verification**: Always re-verify sub-agent claims with concrete command executions.
- **Expansion Pak Enforcement**: Total memory must strictly remain within 8 MiB RDRAM.
