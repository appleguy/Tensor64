# Comprehensive Senior Audit, Architectural Findings & Handoff Prompt

## Executive Summary
This handoff summarizes Falcon-H1-Tiny-90M-Instruct implementation status and Ares guest-model observations. It does not establish a physical N64 + SummerCart64 roofline; that calibration remains pending.

---

## 1. Subagent Lifecycle & Working Tree State
- **Subagent Cleanup**: All active subagents (`989957c9` - Attention optimization implementer, `d83b88e6` - Vocab clustered pack implementer) were cleanly terminated via `manage_subagents kill_all`.
- **Git Worktree Status**:
  - Location: `/Volumes/NVM/AI Coding Projects/Tensor64-work`
  - Branch cleanup superseded this snapshot: the active checkout is `main` at `db44fa1`; no Falcon topic branch is used. Do not infer that the current working tree is clean from this historical handoff.

---

## 2. Ares Guest-Model Observations & Physical Calibration Status

All times below are guest Count observations from Ares, converted at 46.875 MHz. They do not measure physical SummerCart64 performance. See the [Ares timing and hardware-correlation guide](ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md) for timer semantics and evidence classifications.

| Ares capture | Guest-model observation | Interpretation |
|---|---|---|
| IPL3 baseline, full-gravity (`ares-mac-falcon-full-gravity-2026-10-03.log`) | Step n=1: 446,040,694 ticks (9.516 s); `dma_ticks` 282,944,118 (6.036 s exposed wait). | Ares only; exposed wait is not total PI transfer service. |
| PWD=5, RLS=2 quick scenario (`ares-mac-falcon-sc64-conservative-2026-10-03.log`) | Truncated run, step n=1: 254,589,466 ticks (5.431 s); `dma_ticks` 96,165,786 (2.052 s exposed wait). | Historical 24.26 MB/s figure is issued bytes divided by exposed `dma_ticks`; invalid as total PI throughput. |
| PWD=3, RLS=1 quick scenario (`ares-mac-falcon-sc64-aggressive-2026-10-03.log`) | Truncated run, step n=1: 222,883,967 ticks (4.754 s); `dma_ticks` 64,460,287 (1.375 s exposed wait). | Historical 36.19 MB/s figure uses the same invalid quotient. These are Ares settings, not validated SC64 rates. |
| K=21 `qroofline_full24`, step n=10 (`ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log`) | 138,810,628 ticks (2.961 s), 47,999,008 issued bytes, `FINE_PI,dma_raw` 121,675,210 ticks. | ~18.49 MB/s derived from Ares issue-to-interrupt intervals. Not a physical measurement; the raw log omits complete build flags and ROM/pack hashes. |
| Physical N64 + SummerCart64 | No physical timing capture is recorded. | Hardware PI rate, decode latency, and bottleneck remain unknown. |

Ares component timers overlap and do not add up to end-to-end latency. Do not conclude that physical decoding is compute-bound, or that bus optimization cannot reach a target, from these emulator runs. Physical machine balance requires a matched console capture.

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
   - Ares guest component counters show about 260 ms less in the selected compute buckets; the physical SummerCart64 end-to-end effect is unmeasured.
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
