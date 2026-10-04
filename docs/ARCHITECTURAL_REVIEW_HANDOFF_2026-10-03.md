# Strategic Architectural Review & Co-Design Handoff: Falcon-H1-Tiny-90M on N64

> Historical handoff snapshot. The current single checkout is /Volumes/NVM/AI Coding Projects/Tensor64 on main; this document's separate-workspace and protection instructions are superseded by docs/REPOSITORY_WORKFLOW.md.


> **Target Platform**: Nintendo 64 (NEC VR4300 64-bit CPU @ 93.75 MHz, Reality Coprocessor RSP @ 62.5 MHz, 8 MiB Expansion Pak RDRAM) + SummerCart64. Ares PWD/RLS scenarios exist, but no physical PI rate is measured.
> **Model Target**: Falcon-H1-Tiny-90M-Instruct (hybrid 18 Mamba2 SSM + 6 GQA Attention layers, $d_{\text{model}} = 512$, $d_{\text{ffn}} = 768$, 12 groups of 64, 32,768-token tied INT4 embedding/LM head).
> **Current Ares observation**: A tracked K=21 capture reports **2.961 Ares guest-model s/token (138,810,628 ticks at 46.875 MHz)**. This is a record among the documented Ares captures, not a physical-console result.
> **Next Objective**: Drive decode latency from **2.961 s/token toward 1.0 s/token** via Candidate B1 RSP vector epilogue co-design, pack-wide lossy compression ($\le 18.5$ MB/token), and contribution-aware FFN routing while preserving the default bit-exact golden path.

---

## 1. Operating Environment & Mandatory Work Rules

* **Current Repository Policy**: This historical handoff predates checkout consolidation. Use only `/Volumes/NVM/AI Coding Projects/Tensor64` on `main`; see `REPOSITORY_WORKFLOW.md`.
* **Strict Protection**: **NEVER** clean, reset, or modify the canonical checkout at `/Volumes/NVM/AI Coding Projects/Tensor64` (uncommitted work lives there).
* **Toolchain Location**: Native arm64 macOS MIPS toolchain at `~/.local/share/n64-toolchain`:
  ```zsh
  export N64_INST=$HOME/.local/share/n64-toolchain
  export PATH=$N64_INST/bin:$PATH
  ```
* **Mandatory Subagent Policy (Cost & Speed Optimization)**:
  - Main orchestrator operates on **Gemini 3.8 Flash** at High effort for final coordination, hard architectural choices, verification, and commits.
  - **DEFAULT TO DELEGATING** all mechanical, parallelizable, profiling, table updating, script creation, and build/run tasks to **Flash-Lite** (`model: "flash_lite"`) subagents.
  - Never accept a subagent's "verified" claim without re-running the command yourself. Ensure disjoint file edits across concurrent subagents.
* **Mandatory Golden Check**: Must pass with default flags before **every** commit:
  ```zsh
  cd benchmarks/n64 && cc -O2 -DT64_NATIVE_FALCON -DT64_SMOL_MAX_NEW=24 -DT64_FALCON_INT16_MAMBA=1 -DT64_FALCON_BATCH_EPILOGUE=1 -I. falcon_decoder.c host_smol/main_falcon.c -lm -o native_falcon && T64_PACK=../../data/falcon-h1-tiny-90m-g64.t64f ./native_falcon
  ```
  **Expected Text Exactly**: `Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17`
  All behavior-changing optimizations must sit behind default-OFF flags (`0`).

---

## 2. Ares Guest-Model Observations & Physical Calibration Status

All Ares times below are guest Count observations converted at 46.875 MHz, not physical console seconds. See the [Ares timing and hardware-correlation guide](ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md).

| Ares capture | Guest-model measurement | Interpretation |
|---|---|---|
| IPL3 baseline, full-gravity (`ares-mac-falcon-full-gravity-2026-10-03.log`) | Step n=1: 446,040,694 ticks (9.516 s); exposed `dma_ticks` 282,944,118 (6.036 s). | Ares-only observation; `dma_ticks` is not total PI service. |
| PWD=5, RLS=2 quick scenario (`ares-mac-falcon-sc64-conservative-2026-10-03.log`) | Truncated step n=1: 254,589,466 ticks (5.431 s); `dma_ticks` 96,165,786 (2.052 s). | Historical 24.26 MB/s label is issued bytes divided by exposed `dma_ticks`, invalid as total PI throughput. |
| PWD=3, RLS=1 quick scenario (`ares-mac-falcon-sc64-aggressive-2026-10-03.log`) | Truncated step n=1: 222,883,967 ticks (4.754 s); `dma_ticks` 64,460,287 (1.375 s). | Historical 36.19 MB/s label uses the same invalid quotient. Both rows are Ares register scenarios, not physical SC64 rates. |
| K=21 `qroofline_full24`, step n=10 (`ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log`) | 138,810,628 ticks (2.961 s); 47,999,008 issued bytes; `FINE_PI,dma_raw` 121,675,210 ticks. | ~18.49 decimal MB/s derived from Ares issue-to-interrupt intervals. Not physical. The raw log lacks full flags and ROM/pack hashes. |
| Physical N64 + SummerCart64 | No timing capture is recorded. | PI rate, end-to-end latency, and machine balance remain unknown. |

The old 24.26/36.19 MB/s figures may be retained only as historical Ares PWD/RLS scenario labels; do not use them as PI service rates. Ares component counters overlap and are not additive. No physical compute-bound conclusion follows from these runs.

---

## 3. Coherent Lossy Evaluation Summary & Breakthroughs

### Breakthrough 1: Candidate B1-Q14-Tile Epilogue Pre-Multiply Quantization
- **Core Math**: Precompute tile maximum exponents $e_{\text{sc}}, e_{\text{bi}} = \max_{r \in \text{tile}, g} \lfloor \log_2(|\text{val}|) \rfloor$ per 8-row tile. Quantize each group's BF16 scale and bias to signed 16-bit Q14 coefficients:
  $$q_{\text{sc}} = \text{round}(\text{scale} \cdot 2^{14 - e_{\text{sc}}}), \quad q_{\text{bi}} = \text{round}(\text{bias} \cdot 2^{14 - e_{\text{bi}}})$$
  clamped to `[-32768, 32767]`.
- **24-Token Sweep (192 evaluated tokens)**:
  - **95.83% token agreement** (7 of 8 prompts 100% bit-exact, golden prompt 100% bit-exact).
  - Mean Relative $L_2$ Error: **0.0317** (slashed by 54% from B1-Row's 0.0687).
  - Cosine Similarity: **0.9928**.
  - Max Absolute Error: **60.77** (vs 159.97 in B1-Row).
- **64-Token Continuous Generation Stability (512 evaluated tokens)**:
  - **91.60% token agreement** over 64 continuous generation steps (vs 75.20% for B1-Row).
  - Mean Relative $L_2$ Error at 64 tokens: **0.0834** (slashed by 66% from B1-Row's 0.2478).
  - Cosine Similarity: **0.9641** (vs 0.8878 for B1-Row).
  - **5 of 8 prompts remain 100% bit-exact across all 64 continuous generation tokens**, including the golden prompt (`"What is gravity?"`).
  - **Strictly Bounded Error**: No exponential compounding or catastrophic drift.
- **Flagged Pack Conversion Tool (`scripts/convert_to_b1_q14_pack.py`)**:
  - Successfully generated `data/falcon-h1-tiny-90m-g64-b1-q14.t64f`.
  - Verified via `tests/verify_b1_q14_pack.py`: global maximum absolute reconstruction error across all 217 tensors is **0.000061** ($\ll 0.001$).
  - Weight codes layout is 100% bit-exact (zero changes to GEMV weight layout).

### Breakthrough 2: Asynchronous PI Ring (`desc_q[512]`) & Head Publication Barrier
- **Problem**: In naive shortlisting, non-adjacent slab requests missed in the ring buffer (`match == false`), triggering `sd_ring_reset()` and exposing raw cartridge latency (+4.30M ticks).
- **Remedy**:
  - Implemented bounded descriptor queue (`desc_q[512]`) with explicit slot ownership states (`ISSUED`, `COMPLETED`, `ACQUIRED`, `RELEASED`).
  - Head publication barrier pauses the PI streamer after forward tensor 216 until `sd_head_greedy` selects and publishes `chosen[0..K-1]` head descriptors together via `sd_ring_publish_head`.
  - Next-token forward plan (`1..216`) is published immediately after head descriptors.
- **Result on Ares**: `resets = 0`, `bytes_discarded = 0`, net step latency dropped from 3.010 s to **2.961 s/token**.
- **Adaptive K Simulation (`scripts/eval_adaptive_k.py`)**:
  - Fixed $K=21$ achieves 83.33% argmax recall, saving 1.77 MB/token over full 32 slabs.
  - Adaptive thresholding introduces variable-length DMA transfer blocks that complicate ring scheduling; **Fixed $K=21$ is recommended for deterministic hardware execution**.

### Architectural Decision Gate: Speculative Decoding ($B=2, B=3$) Formally REJECTED
- **Simulation**: Conducted in `scripts/eval_speculative_decoding.py` across 8 prompt domains.
- **Acceptance Rates**: $\alpha_1 = 0.816, \alpha_2 = 0.672 \implies E[\text{tokens}] = 2.36$ ($B=2$) and $2.69$ ($B=3$).
- **RDRAM Memory Wall**: A full 24-layer SSM state shadow requires **2,359,296 bytes (2.36 MB)**, which drastically exceeds the remaining ~347 KB RDRAM headroom above the 8.00 MiB limit.
- **Decision Gate Status**: **REJECTED** for the modeled current Ares profile. Tiled no-commit replay recomputation overhead and $B \times \text{LM head}$ evaluations ($B \times 0.48\text{ s}$) negate the modeled gains; the physical console profile is unknown.

---

## 4. Prioritized Architectural Targets to Reach 1.0 s/token

### Target 1: Reduce the Largest Recorded Ares Bucket — CPU FP32 Epilogue (1.021 Ares guest s / 47.9M ticks)
1. **Candidate B1 Chained RSP Row-Tile Epilogue Implementation**:
   - Implemented in `benchmarks/n64/rsp/rsp_epilogue_b1.S`, `rsp/epilogue_b1.h`, `rsp/epilogue_b1.c`, and `test_rsp_epilogue_b1.c`.
   - Uses `VMUDN` (unsigned $\times$ signed) and `VMADH` (signed $\times$ signed) to accumulate 48-bit `acc_dot` and `acc_bias` streams across groups.
   - Extracts via `VSAR` into DMEM, writes to RDRAM, and lets CPU perform final scalar $2^{e_{\text{sc}}-14} \cdot \text{ascale}$ conversion once per row (~10 CPU cycles/row).
2. **In-Flight Fusion Path (Option B)**:
   - Budget analysis in `docs/RSP_EPILOGUE_BUDGET.md` proves that Option B (In-Flight Fusion inside `rsp_gemv_i4v.S`) eliminates 7.38 MB/token of intermediate RDRAM dot traffic and 105 overlay switches, saving **0.313 s/token** over separate overlay chaining.
   - Ares-model target only: reduce the CPU epilogue from the recorded 1.021 Ares guest s toward **~0.20–0.25 s**. The resulting end-to-end latency is unverified; the prior **~2.15 s/token** figure is a projection, not a measurement.

### Target 2: Byte-Saving Lossy Co-Design to Reach 1.0 s PI Streaming Limit
In the K=21 qroofline Ares capture, 47,999,008 bytes over 121,675,210 issue-to-interrupt ticks gives a derived Ares estimate of ~18.49 MB/s and a 2.596 s transfer interval. This is an emulator-only scenario, not an empirical physical rate. For a hypothetical measured physical rate R, a one-second transfer-only budget would be R MB/token; the end-to-end requirement must be measured.
1. **Route 6a: Pack-Wide Mixed-Precision / Vector-Quantized Compression**:
   - Evaluated in `scripts/eval_lossy_compression_ffn_routing.py`.
   - The analysis script reports **18.45 MB/token**; at the qroofline-derived ~18.49 MB/s Ares estimate this byte count implies roughly a one-second transfer-only interval in that model. It is not a physical projection.
2. **Route 6b: Contribution-Aware FFN Routing**:
   - Scoring group contribution based on activation magnitude times weight norm achieves **78.12% token agreement**, saving **2.53 MB/token** and **33.3% FFN compute**, successfully avoiding the failed untrained gate-norm heuristic.

---

## 5. Artifacts and References in Repo

- **Telemetry Log**: `benchmarks/n64/results/ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log` (2.961 s Ares guest-model observation; among the documented Ares captures).
- **Architecture Notes**: `docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md` (Table 8a, Sections 9e, 9f, 9g, 9h).
- **Epilogue Q14 Evaluations**: `eval_outputs/epilogue_q14_sweep.json` (24 tokens), `eval_outputs/epilogue_q14_long_eval.json` (64 tokens).
- **RSP Epilogue Budget & Microcode**: `docs/RSP_EPILOGUE_BUDGET.md`, `eval_outputs/rsp_epilogue_budget.json`, `benchmarks/n64/rsp/rsp_epilogue_b1.S`.
- **Pack Converter & Verifier**: `scripts/convert_to_b1_q14_pack.py`, `tests/verify_b1_q14_pack.py`.
- **Speculative Decoding Analysis**: `eval_outputs/speculative_decoding_analysis.json`.
- **Lossy Routes Analysis**: `eval_outputs/lossy_routes_analysis.json`.
- **Adaptive K Sweep**: `eval_outputs/adaptive_k_sweep.json`.
