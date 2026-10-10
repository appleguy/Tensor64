# Tensor64 User & Owner Requirements

**Authoritative Mandate**: 2026-10-10  
**Status**: ACTIVE — Highest Priority Guidance for Architecture & Co-Design

This document records the authoritative user and owner requirements for the Tensor64 project. All agents, architectural proposals, training pipelines, and physical decoder implementations must adhere to these directives.

---

## 1. Primary Operating Target: 1–2 Tok/s with High Quality

1. **Target Throughput**:
   - The primary optimization target is **1.0 to 2.0 tokens/second** on physical Nintendo 64 silicon.
   - Substantially faster variants (>2.5–4.5 tok/s) that sacrifice model capacity, vocabulary, or representation fidelity are explicitly **deferred** until a demonstrably high-quality version is trained, physically verified, and validated bit-exact on console.

2. **Maximize Cartridge Capacity (SummerCart64)**:
   - Exploit as much cartridge ROM storage as the SummerCart64 hardware allows:
     * **Standard Flat ROM**: Up to **64 MB** directly mapped in PI address space (`0x10000000`–`0x13FFFFFF`).
     * **Extended Banked ROM**: Up to **512 MB** via SummerCart64 bank-switching and SDRAM configuration.
   - Maximize effective parameter count, factual world knowledge, and vocabulary richness stored in cartridge ROM rather than artificially squeezing the total model into tiny budgets.

3. **Explore Multiple Architecture Concepts**:
   - Do not prematurely converge on a single topology.
   - Systematically explore, simulate, and prototype multiple candidate concepts within the 1–2 tok/s envelope:
     * **Concept A: Cartridge Engram / Retrieval-Augmented SLM** (32–64MB+ knowledge base in ROM, non-blocking DMA overlap).
     * **Concept B: Cartridge Sparse Mixture-of-Experts (MoE)** (16–32 experts in ROM, Top-2 routing per token, 1.8–1.9 tok/s, 50M–210M parameters).
     * **Concept C: Looped Recurrent Core with Dynamic Adapters** (resident core iterated 2x–3x with streamed iteration-specific LoRA adapters).
     * **Concept D: High-Capacity Deep Dense Streamed Hybrid** (10–12 layers at the physical 11.68 MB/s PI streaming ceiling).

---

## 2. Systems Inspiration from Colibri (`JustVugg/colibri`)

Adopt the core systems architecture principles from the Colibri project (audited at revision `ce370e87d7b623d7759b52ec2007d75fc5b0e87e`) adapted to the Nintendo 64's physical hardware constraints:

1. **Strict Decoupling of Resident and Streamed Weights**:
   - Keep latency-critical, small, shared components resident in RDRAM: attention projections ($Q, K, V, O$), RMSNorm scales, router logits, and activation scratchpads.
   - Store large expert bodies or engram tables in cartridge ROM, streaming only the active slices per token.

2. **Contiguous Storage Layout for Peak Sequential Bandwidth**:
   - Arrange expert matrices ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) contiguously in cartridge ROM blocks.
   - Contiguous chunk transfers allow the N64 PI DMA hardware to stream at its physical ceiling ($11.68\text{ MB/s}$, $\sim 3.83\text{ ticks/byte}$) without seek or alignment penalties.

3. **Memory Leasing & Staging Contracts**:
   - Maintain strict lifetime leases for RDRAM staging scratchpads: active expert tiles cannot be evicted while an RSP execution kernel is actively referencing them.
   - Use double-buffered staging buffers so PI DMA fills Buffer B while the RSP executes from Buffer A.

4. **Predictive I/O & Routing Lookahead**:
   - In MoE and Engram architectures, predict future layer expert selections or engram queries from earlier layer hidden states.
   - Fire non-blocking PI DMAs in advance to hide transfer latency completely behind the execution of intervening layers.
   - Prefetch is strictly advisory: if a lookahead mispredict occurs, fall back to demand fetch of the true selected expert.

5. **Telemetry & Execution Discipline**:
   - Separate demand misses from prefetch hits in hardware telemetry.
   - Keep prefetch-only execution (preserving exact model mathematics and token sequence) strictly distinct from cache-preferred routing policies (which modify expert selection for latency).

---

## 3. Physical Ground Truth & Reference Corpus

1. **Hardware Authority**:
   - The authoritative ground truth for all performance measurements, execution times, and numerical results is the physical Nintendo 64 console (`SC64A9NQ69`) over SummerCart64 USB.
   - Ares emulator is strictly a control-flow sanity harness; Ares timings are not physical evidence.
   - Host measurements are not console measurements.

2. **Specialist N64 Reference Corpus & Skills**:
   - Authoritative N64 systems research, manuals, and specialist skills are located at:
     * Standalone corpus: `/Volumes/NVM/n64-research` (`skills/` and `n64-reference/`).
     * Repository integration: `.agents/skills/n64-reference-research/SKILL.md` and `n64-reference/`.
   - Consult relevant specialist skills (`n64-summercart64`, `n64-pi-dma-analysis`, `n64-rsp-and-sp-dma`, `n64-rdram-and-ri`, `tensor64-bit-exact-decode`) before designing new low-level mechanisms.

3. **Golden Rule & Git Workflow**:
   - Always run `./scripts/check_upstream_main_only.sh` before mutating the repository.
   - Target branch `main` only. Keep commits small, descriptive, and push frequently.
