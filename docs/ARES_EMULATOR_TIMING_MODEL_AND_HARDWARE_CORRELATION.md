# Ares Emulator (v148.7) Timing Model & Physical N64 Hardware Correlation Guide

**Author**: Tensor64 Architectural & Hardware Codesign Working Group  
**Date**: October 3, 2026  
**Audience**: Tensor64 Core Engineers, Benchmarking Agents, Hardware Reviewers  
**Target Platform**: Nintendo 64 (NEC VR4300 @ 93.75 MHz, SGI RSP @ 62.5 MHz, 8 MiB Expansion Pak RDRAM) & SummerCart64 (Fast-PI)  
**Emulator Reference**: Ares v148 (`v148.7` build on macOS Metal driver)

---

## 1. Executive Summary

Ares v148.7 is the primary cycle-approximating emulator used for automated regression testing and comparative development in Tensor64. It provides deterministic, repeatable evaluation across code revisions under identical settings.

**Crucial Methodological Distinction**:
> **Ares guest-cycle ticks are not physical Nintendo 64 console timings.**  
> Ares implements an emulated timing model governed by its own internal schedulers, JIT/interpreter interleaving, and device models. While delta comparisons between two ROM builds on the same Ares configuration provide high-confidence signals regarding code improvements, absolute latency figures must never be claimed as physical console seconds.

This guide codifies the exact execution model of Ares v148.7, defines the precise semantics of all Tensor64 telemetry fields, establishes standard benchmarking protocols, and outlines the physical console validation plan.

---

## 2. Ares v148.7 Architectural & Timing Model Analysis

### 2.1 VR4300 CPU Clock and COP0 Count Register
- The Nintendo 64 VR4300 CPU runs at **93.75 MHz**.
- The COP0 `Count` register increments at half CPU frequency: **46.875 MHz** (1 tick = ~21.333 ns).
- In Ares, `TICKS_READ()` accesses COP0 Count. Ares advances this register based on its guest scheduler.
- **Host CPU Speed Independence**: Host CPU performance (e.g. Apple Silicon M-series vs Intel x86_64) affects how fast Ares runs in *host wall-clock seconds*, but does **not** change the number of guest COP0 ticks recorded by the ROM.
- Ares initial Count value at ROM boot is hardcoded to a fixed startup value (Ares issue #350); therefore, only **relative Count deltas** (`b - a`) are meaningful.

### 2.2 Peripheral Interface (PI) DMA Timing Model
- **Ares DMA Mechanics**: When the guest CPU writes to the PI length register (`PI_WR_LEN` / `PI_RD_LEN`), Ares executes an immediate host-side `memcpy` between cartridge ROM image and RDRAM.
- **Duration Formula**: Ares queues a timed completion event based on an algebraic duration formula reading the PI domain timing registers:
  - `PI_BSD_DOM1_LAT_REG` (latency)
  - `PI_BSD_DOM1_PWD_REG` (pulse width)
  - `PI_BSD_DOM1_PGS_REG` (page size)
  - `PI_BSD_DOM1_RLS_REG` (release duration)
- **Model Divergence from Physical Cartridge**:
  - In Ares, adjusting PWD and RLS directly alters the programmed delay before the completion event fires and raises the PI interrupt.
  - However, this is **not** a cycle-by-cycle simulation of a physical SummerCart64 FPGA state machine, SDRAM/PSRAM controller latency, or cartridge connector signal integrity.
  - In physical hardware, SummerCart64 firmware, FPGA bus turnaround, and flashcart memory controller refresh cycles introduce non-linearities not modeled by Ares's linear queue formula.

### 2.3 Reality Signal Processor (RSP) Execution Model
- Ares models RSP execution with pipeline clocks, instruction issue rates, and internal stalls.
- **Sensor Scope in Tensor64**: In Tensor64, `rsp_ticks` is recorded by reading VR4300 COP0 Count immediately before submitting an RSP command list to `rspq` and immediately after `rspq_wait()` (and associated cache management).
- Consequently, `rsp_ticks` represents **CPU-observed RSP task completion latency**, which includes RSPQ queue dispatch, RSP pipeline execution, DMA transfers between RDRAM and DMEM/IMEM, and CPU interrupt/polling overhead. It is **not** an isolated hardware RSP cycle counter.

### 2.4 Memory Controller Arbitration & Bus Contention
- Physical N64 RDRAM utilizes a 9-bit Rambus channel (RDRAM) running at 250 MHz (500 MB/s peak burst).
- The Reality Coprocessor (RCP) memory controller arbitrates access between CPU, RSP, RDP, and PI DMA.
- Concurrent background PI DMA and un-cached CPU stores (or RSP DMAs) experience Rambus bank conflicts and memory controller queue stalls on physical hardware.
- Ares implements an idealized memory bus where memory access penalties during active DMA transfers are simplified.

---

## 3. Telemetry Field Definitions & Lexicon

To maintain scientific integrity across all benchmark tables, research documents, and architecture notes, every engineer and agent must adhere to the following terminology:

| Telemetry Field | Exact Semantic Meaning | Common Misinterpretation to Avoid |
|---|---|---|
| **`total_ticks`** | Guest COP0 Count ticks (at 46.875 MHz) from step initiation through token selection. Report as: *Ares guest Count ticks* or *Ares-modeled seconds* (`ticks / 46,875,000`). | Do NOT cite as "physical console seconds" or "hardware execution time". |
| **`dma_ticks`** | Accumulated ticks spent blocked inside `sd_slab_acquire` waiting for an un-arrived ring buffer slot. Report as: *Exposed slab-acquisition wait*. | Do NOT call this "total cartridge DMA duration" or "bus transfer time". Slabs transferred concurrently while CPU/RSP compute do not contribute to `dma_ticks`. |
| **`rom_bytes`** | Cumulative byte count of PI DMA transfers initiated by `sd_ring_issue`. Report as: *Issued PI bytes*. | Do NOT report as "completed bytes" or "effective wire throughput". |
| **`idle_ticks`** | Guest ticks where the PI ring buffer had no pending descriptors to stream because compute had not yet published next requests. | Does not indicate physical bus idle time if DMA FIFO was full. |
| **`rsp_ticks`** | CPU COP0 ticks elapsed between `rspq_write` and `rspq_wait` completion. Report as: *CPU-observed RSP/GEMV latency*. | Do NOT interpret as pure RSP arithmetic cycles. |
| **`quant_ticks`** | CPU COP0 ticks executing activation quantization and group-sum accumulation. | Includes cache writeback and pipeline stalls. |
| **`epilogue_ticks`** | CPU COP0 ticks executing the dot-product unscaling, dequantization, and FMA accumulation loop. | Target of the B1 RSP epilogue offload. |

### Forbidden Calculations
1. **Never divide `rom_bytes` by `dma_ticks`** to compute "transfer bandwidth". Dividing issued bytes (~48 MB) by exposed wait (e.g. 0.60 s) yields an absurd >80 MB/s figure because 77% of the transfer occurred concurrently during CPU/RSP compute!
2. **Never sum component timers to verify `total_ticks`**. Because PI DMA, RSP SIMD execution, and CPU work execute concurrently in overlapping pipelines, component sums will not equal total elapsed step time.

---

## 4. Standardized Ares Benchmarking Protocol

To guarantee bit-exact and cycle-comparable reproducibility across all subagents and environments:

### 4.1 Automated Launcher Configuration
Every automated invocation via `tools/run_ares_mac.sh` must explicitly specify all driver and threading flags rather than relying on host user configuration files:

```bash
/Applications/ares.app/Contents/MacOS/ares \
  --system "Nintendo 64" \
  --no-file-prompt \
  --setting Audio/Driver=None \
  --setting Video/Driver=Metal \
  --setting Video/Blocking=false \
  --setting Video/ThreadedRenderer=true \
  --setting Input/Defocus=Block \
  --setting Nintendo64/ExpansionPak=true \
  "$NAME.z64" > "$NAME.log" 2>&1
```

### 4.2 Benchmark Reporting Standard
When logging or reporting benchmark results in git commits or architecture notes, format using this standard template:

> **Ares v148.7 Model Run (`<run_name>`)**:
> - **Configuration**: Fast-PI (PWD=3, RLS=1), Expansion Pak (8 MiB), Shortlist K=21.
> - **Step 10 Latency**: `136,595,796` Ares guest Count ticks (**2.914 s** at 46.875 MHz).
> - **Exposed DMA Wait**: `29,529,343` ticks (0.630 s).
> - **CPU Epilogue**: `47,932,795` ticks (1.022 s).
> - **RSP GEMV**: `31,973,324` ticks (0.682 s).
> - **ROM Bytes Issued**: `47,996,928` B (4 unpinned slabs skipped).
> - *Notice: These are Ares v148.7 emulator model results, not physical N64 console timings.*

---

## 5. Physical N64 Hardware Validation Plan

When validating on physical Nintendo 64 hardware equipped with a SummerCart64 (SC64):

### Phase 1: Environment & Firmware Baseline
1. Record exact console revision (NTSC-U CPU-01..09, NUS-CPU-NUS), Expansion Pak authenticity (OEM vs third-party), and power supply stability.
2. Record SummerCart64 firmware version, FPGA bitstream revision, and SD card / eMMC bus mode.
3. Test conservative standard PI timing (header default) before enabling Fast-PI register overrides (PWD=3, RLS=1).

### Phase 2: Micro-Benchmarking Raw Cartridge Bus Throughput
1. Execute a standalone PI DMA microbenchmark sweeping transfer lengths (512 B to 512 KiB) across aligned and unaligned RDRAM boundaries and 2 MiB SDRAM page crossings.
2. Measure **Issue-to-Handler-Entry Ticks** by timestamping with `TICKS_READ()` immediately prior to writing `PI_WR_LEN` and at the first instruction of the PI interrupt service routine.
3. Establish true physical transfer limits under clean, zero-compute conditions.

### Phase 3: End-to-End Decode Correlation
1. Flash the exact bit-for-bit Falcon-H1-Tiny-90M ROM (`tensor64_bench.z64`).
2. Run the 24-token golden prompt (`What is gravity?`).
3. Capture the SRAM/UART log output.
4. Directly compare physical guest Count deltas against Ares v148.7 model ticks across:
   - Prefill latency
   - Step 10 total ticks
   - Exposed slab-acquisition wait
   - CPU-observed RSP execution time
5. Calculate empirical calibration scaling factors between Ares v148.7 and physical hardware.
