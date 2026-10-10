# Senior Architect & Co-Design Engineer Handoff: Physical N64 Hardware-in-the-Loop Co-Design Audit & Continuation

**Date**: 2026-10-10  
**Repository**: [`https://github.com/appleguy/Tensor64`](https://github.com/appleguy/Tensor64)  
**Workspace**: `/Volumes/NVM/AI Coding Projects/Tensor64` (branch `main` only)  
**Authoritative Cursor**: [`docs/CODESIGN_EXECUTION_CURSOR.md`](CODESIGN_EXECUTION_CURSOR.md)  
**Synthesized Spec**: [`docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md`](N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md)  

---

## 1. Executive Instructions for the Incoming Model

### 1.1 Context Management & Cost Optimization (Mandatory Policy)
- **Keep the Primary Context Lean**: You are the senior orchestrator responsible for high-level architectural decisions, strict mathematical consistency, and Git hygiene.
- **Delegate Mechanical Work to Cheaper Subagents**: Use lighter, cheaper subagent tiers (e.g., **Sonnet Low**, **Haiku**, or **Flash-Lite**) for mechanical tasks:
  - Repetitive test runs, broad file searches, log audits, document summarization, and script scaffolding.
  - Never dump massive raw `.jsonl` telemetry files or trace files into the primary orchestrator's context window. Instead, have subagents run focused extraction commands (using Python CLI snippets or `jq`) and return succinct summaries.
- **Linear Commits on `main`**: Always work directly on `main`. Run `scripts/check_upstream_main_only.sh` before mutating git state. Make small, atomic commits with informative messages and push frequently.

### 1.2 Hardware Safety & Safe Reset Protocol
- **Single Console Authority**: Physical console timing on the Nintendo 64 + SummerCart64 is the sole ground truth. Ares emulator timings are strictly for control-flow sanity, never physical calibration evidence.
- **Software Resets First**: Always attempt USB software reboots (`scripts/sc64_live.py`, `dist/summercart64_payload/host-tools/sc64deployer`).
- **Software Reboot Requirement**: When building benchmark or probe ROMs for physical execution, **ALWAYS** compile with:
  ```bash
  SC64_DEV_RELAUNCH=1 BENCH_PI_LAT=5 BENCH_PI_PWD=7 BENCH_PI_PGS=15 BENCH_PI_RLS=1
  ```
  Enabling `SC64_DEV_RELAUNCH=1` compiles in `sc64aux_poll()` inside `t64_terminal_idle_loop()`, allowing SummerCart64 AUX commands to reboot the console cleanly over USB without requiring physical power switch toggles.
- **Fail-Safe Gate**: If an unrecoverable hardware lock occurs requiring a physical power toggle, complete file writes, checkpoint `docs/CODESIGN_EXECUTION_CURSOR.md`, stop immediately to save tokens, and ask the user for a reset.

---

## 2. Completed Milestones Audit (P1 through P5)

Before advancing, audit the existing completed deliverables against the verification ledger:

```
[P1/P2: U05-B Compute-Only RSP] ---> [P3: U08 Physical Contention] ---> [P4: U09 Unified Calibration]
                                                                                   |
                                                                                   v
[Architecture Synthesis] <--------- [Roofline Bottleneck Proof] <--------- [P5: U10 Simulation]
```

### 2.1 P1 / P2 (U05-B) — Pure Compute-Only RSP Fit (Complete)
- **Artifact**: `eval_outputs/u05-normalized-measurements.jsonl` (15 compute-only rows, `work_boundary=rsp_vector_dot_compute_only`).
- **Evidence**: Replaced the historical composite `gemv_command_including_internal_sp_dma` rows. Linear regression on canonical profile `t64:hardware_profile:v1:e7a57dae09d97fefd96922cc` yields:
  - **Slope**: `0.30988` CP0 ticks/MAC (~2.48 cycles/MAC chunk, exactly reflecting 8-way SIMD vector dual-issue throughput + unrolled loop overhead).
  - **Invocation Intercept**: `402.18` ticks (~8.5 µs per chunk invocation).
  - **Uncertainty**: 180 ticks.
- **Coverage**: Full 8/8 direct cost primitive models fitted with zero emulator fallback.

### 2.2 P3 (U08) — Real Hardware Contention Telemetry (Complete)
- **Raw Physical Capture**: `benchmarks/n64/results/physical-sc64/20261009-223727--0700-u08-contention/`
- **Normalized Dataset**: `eval_outputs/u08-contention-normalized.jsonl` (83 complete rows).
- **Major Silicon Discoveries**:
  1. **Cartridge PI DMA vs. RSP SP-DMA Overlap**: Concurrent execution (`pi_plus_sp_dma`) matches isolated PI DMA (`pi_only`) within **<0.2%** (min overlap fraction 99.35%). Cartridge PI streaming and RSP SP-DMA overlap almost 100% concurrently with zero observable bus starvation. Pairwise scheduler policy: `physical_concurrent_slowdown` (duration multipliers: PI DMA `1.0001×`, SP DMA `1.0427×`).
  2. **CPU Uncached Stream vs. SP-DMA**: The RDRAM memory bus serializes CPU uncached reads with SP-DMA transfers (`physical_serialize`, max overlap ratio $\le 5\%$).
  3. **RSP Sync Baseline**: Empty `rspq_wait()` baseline is `706` ticks (~15.0 µs).

### 2.3 P4 (U09) — Unified Physical Calibration Package (Complete)
- **Artifact**: `eval_outputs/u09-calibration-package.json` bound to `eval_outputs/u09-bound-resource-manifest.json`.
- **Validation**: 270 total observations (255 canonical rev4 primitives + 15 U05 compute-only primitives). All 8 direct cost primitives validated; 98 contention/baseline records cleanly accounted for in excluded evidence. Passes `validate_cost_calibration`.

### 2.4 P5 (U10) — Candidate Simulation & The Governing Roofline (Complete)
- **Artifact**: `eval_outputs/u10-candidate-predictions.json`.
- **Simulation Predictions Across Tile Chunking**:
  - Candidate 0 (32 rows): 42.85 ms (2,008,653 ticks)
  - Candidate 1 (64 rows): 38.16 ms (1,788,813 ticks)
  - Candidate 2 (128 rows): 35.82 ms (1,678,893 ticks)
  - Candidate 3 (256 rows): 34.64 ms (1,623,933 ticks)
  - Candidate 4 (768 rows): 33.86 ms (1,587,293 ticks)
- **The Governing Silicon Bottleneck**:
  Across all candidates, streaming a 216 KiB weight slab over the PI bus takes **867,507 ticks (~18.51 ms)**, whereas RSP GEMV compute takes only **199,104 ticks (~4.25 ms)**.
  **The RSP is >4.3× faster than the Cartridge PI bus.** The N64 is strictly **Cartridge PI bandwidth bound**, not compute bound.

### 2.5 Architecture Synthesis — N64-Native Resident SLM (Complete)
- **Specification Document**: [`docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md`](N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md).
- **The Solution to the 11.98 MB/s PI Bottleneck**:
  Streaming weights from cartridge limits all models (F1, F2, F3) to **<0.85 tokens/second**. In contrast, RDRAM operates at **>250–500 MB/s**.
  By packing a 14.8M parameter core model in `b1_q14` format occupying **3.85 MiB permanently resident in the 8 MiB Expansion Pak RDRAM** and reusing it across 16 virtual recurrent steps:
  - Active Cartridge PI bytes per token drops to **0.00 MB**.
  - Generation speed unlocks **6.5 to 9.2 tokens/second** on physical N64 hardware.

---

## 3. Immediate Mission: What to Do Next

Choose one of two primary execution paths, or advance both in sequence:

### Path A: Further Physical Benchmark Development & Physical Grounding (Lane H/C)
1. **Implement `benchmark_cpu_pi_contention()`**:
   - In `benchmarks/n64/bench.c`, implement the missing CPU↔PI contention benchmark matching the exact contract in `codesign/tensor64_codesign/contention_experiment.py` (CPU activation quantization loop vs. asynchronous PI slab fetch).
   - Ensure the build flags include `SC64_DEV_RELAUNCH=1` and `BENCH_PI_LAT=5 BENCH_PI_PWD=7 BENCH_PI_PGS=15 BENCH_PI_RLS=1`.
2. **Deploy to Hardware & Capture Over USB**:
   - Use `sc64deployer` or `scripts/sc64_live.py` to deploy and execute on the console.
   - Capture with `scripts/sc64_capture.py` and normalize via `tensor64_codesign.evidence`.
3. **Execute P6 / U11-FINAL & U12**:
   - Freeze held-out composed validation cases before observing physical timing (`codesign/tensor64_codesign/heldout_finalize.py`).
   - Run physical held-out validation (`U12`) and score residuals (`U13`) against Gate A targets.

### Path B: SLM Co-Design Simulation & Native Model Implementation (Lane M/C)
1. **Model Implementation & Forward Pass**:
   - Implement the resident-weight recurrent architecture specified in `docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md` (Width 512, 16 recurrent steps, SwiGLU FFN, `b1_q14` tile format).
   - Verify parameter count matches 14.8M and exact state tensors fit in the 8 MiB RDRAM memory map.
2. **Execute Synthetic Hardware Probes (U23)**:
   - Build synthetic shape probes exercising the exact $512 \times 512$ and $512 \times 1024$ tile shapes on the physical console to measure raw wall-clock latency on real silicon.
   - Correlate against the U09 calibration predictions.

---

## 4. Verification Commands Quick Reference

Run these commands in your shell to verify that your environment is 100% operational:

```bash
# 1. Verify working tree is clean and on main
git status
./scripts/check_upstream_main_only.sh

# 2. Run the complete test suite (220 tests must pass)
PYTHONPATH=codesign .venv/bin/python -m unittest discover -s codesign/tests

# 3. Verify N64 GCC Toolchain
export N64_INST=$HOME/.local/share/n64-toolchain
export PATH=$N64_INST/bin:$PATH
mips64-elf-gcc --version

# 4. Check SummerCart64 Hardware Connectivity over USB
dist/summercart64_payload/host-tools/sc64deployer list
```
