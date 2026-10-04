# Handoff: Falcon-H1-90M N64 + SummerCart64 Optimization (2026-10-03)

> Historical handoff snapshot. The current single checkout is /Volumes/NVM/AI Coding Projects/Tensor64 on main; older references to a separate Tensor64-work checkout are superseded by docs/REPOSITORY_WORKFLOW.md.


This handoff documents the exact state, verification methodology, hardware roofline model, and next actions for optimizing Falcon-H1-Tiny-90M decode latency toward 1.0 s/token on Nintendo 64 + SummerCart64.

---

## 1. Repository & Branch State
- **Worktree**: `/Volumes/NVM/AI Coding Projects/Tensor64-work`
- **Branch state after cleanup**: `main` at `db44fa1`; the historical `claude/exciting-goodall-pnep0d` branch is no longer the active branch.
- **Working-tree state**: This handoff does not assert that either checkout is clean.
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

## 3. Ares Guest-Model Observations & Uncalibrated Scenarios

The following timings are Ares guest Count observations, converted at 46.875 MHz. Ares is not calibrated against physical N64 + SummerCart64 timing. See the [Ares timing and hardware-correlation guide](ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md).

### Recorded Ares runs

| Capture | Guest-model observation | Interpretation |
|---|---|---|
| Full-gravity IPL3 baseline (`ares-mac-falcon-full-gravity-2026-10-03.log`) | Step n=1: 446,040,694 ticks (9.516 Ares guest s); `dma_ticks` 282,944,118 (6.04 s exposed wait). | Historical Ares baseline only. `dma_ticks` is not total PI service time. |
| Conservative register scenario (`PWD=5, RLS=2`; `ares-mac-falcon-sc64-conservative-2026-10-03.log`) | Truncated quick run, step n=1: 254,589,466 ticks (5.431 s); `dma_ticks` 96,165,786 (2.052 s exposed wait). | Old 24.26 MB/s label is `issued bytes / dma_ticks`, invalid as total PI throughput. |
| Aggressive register scenario (`PWD=3, RLS=1`; `ares-mac-falcon-sc64-aggressive-2026-10-03.log`) | Truncated quick run, step n=1: 222,883,967 ticks (4.754 s); `dma_ticks` 64,460,287 (1.375 s exposed wait). | Old 36.19 MB/s label uses the same invalid quotient; it is not a measured SC64 rate. |
| K=21 `qroofline_full24`, step n=10 (`ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log`) | 138,810,628 ticks (2.961 s), 47,999,008 bytes issued, `dma_raw` 121,675,210 ticks. | ~18.49 decimal MB/s derived from Ares issue-to-interrupt intervals. Not physical. The raw log lacks full build flags and ROM/pack hashes. |
| Physical console | No physical timing capture is recorded. | PI throughput, end-to-end latency, and the physical bottleneck remain unknown. |

The 24.26/36.19 MB/s values may be kept only as historical Ares register-scenario labels. Do not use them as PI service rates. The qroofline estimate is specific to its Ares capture, not a general Ares-to-hardware conversion. Component counters overlap; neither their sum nor an exposed-wait comparison establishes a physical compute-bound result.

### Conditional roofline use

For a stated hypothetical PI rate R, `issued_bytes / R` gives a transfer-only scenario floor. It does not predict the end-to-end step. The actual physical rate and the critical path must be measured on the target N64 + SummerCart64 setup.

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
- **Ares guest-model observation**: Selected compute timer buckets improve by about **260 ms** in the recorded runs. The physical SC64 end-to-end gain is unknown until measured.

### E. Balanced K-Means Vocabulary Shortlisting (Feasibility & Tooling)
- **Tool**: `scripts/gen_vocab_permutation.py`
- **Status**: Feasibility study complete; script implemented and verified.
- **Findings**:
  - Unpermuted vocab was exact only at $K=25$ (saving 0 bytes).
  - Balanced k-means ($k=32, S=1024$) with token frequency re-pinning concentrates **80.98% frequency mass** into the 7 RDRAM-pinned slabs (0 ROM DMA bytes).
  - $K=13$ is 100% exact on the golden prompt (saves 3.83 MB / 52% of streamed head bytes).
  - $K=21$ is 100% exact across all 10 evaluated test prompts (224 steps, saves 1.18 MB/token).
  - $K=8$ achieves 95.1% hit rate across all prompts, saving **5.01 MB/token**. The previously stated ~0.96 s Ares and ~0.82 s SC64 savings are not hardware measurements; physical latency effect is unknown.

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
