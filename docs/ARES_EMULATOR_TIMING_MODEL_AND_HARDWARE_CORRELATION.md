# Ares Emulator (v148.7) Timing Model & Physical N64 Hardware Correlation Guide

**Author**: Tensor64 Architectural & Hardware Codesign Working Group  
**Date**: October 3, 2026  
**Audience**: Tensor64 Core Engineers, Benchmarking Agents, Hardware Reviewers  
**Target Platform**: Nintendo 64 (NEC VR4300 @ 93.75 MHz, SGI RSP @ 62.5 MHz, 8 MiB Expansion Pak RDRAM) & SummerCart64 (Fast-PI)  
**Emulator Reference**: Ares v148 (`v148.7` build on macOS Metal driver)
**Calibration status (2026-10-04)**: No paired physical-console timing capture, Ares-to-hardware calibration factor, or numeric prediction-error bound is recorded in this repository.

---

## 1. Executive Summary

Ares v148.7 is used for functional checks and emulator-counter measurements in Tensor64. Repeated captures under the same Ares build and configuration can characterize what that emulator reports for a ROM. They do not establish how accurately Ares predicts physical-console timing or whether an Ares-observed speedup will have the same size or ranking on hardware.

**Crucial Methodological Distinction**:
> **Ares guest-cycle ticks are not physical Nintendo 64 console timings.**  
> Ares guest Count ticks can be converted to Ares-modeled seconds using the configured guest Count rate. That conversion is not a hardware calibration. There is currently no paired physical N64 + SummerCart64 capture, empirical correlation factor, or numeric error bound in this repository. Treat Ares timing differences as emulator-only observations and hypotheses for hardware until paired measurements are available.

This guide records the semantics of Tensor64's timing fields, distinguishes observed data from calculations and scenarios, and describes a future paired-capture method. The Ares implementation notes below are a project-level characterization, not a source-audited or physically calibrated model.

---

### Ares telemetry persistence preflight (2026-10-04)

The combined Falcon telemetry ROM completed its one-step decode smoke run and the full controlled PI suite in Ares. The extracted schema-3 SRAM payload was 15,184 bytes with CRC-32 e8a1454e, sequence 9, 60 PI_BLOCK rows, and four PI_DECODE_SLABS rows; extraction reported STATUS,capture,passed. The capture reports Ares guest SMOL_STEP at 598,185,418 ticks (12.761 Ares-modeled seconds at 46.875 MHz), with dom1_pwd=2 and dom1_rls=3. This is a one-run smoke observation with that ROM/configuration. It validates record generation, SRAM persistence, and parsing; it does not measure physical N64 timing, establish prediction accuracy, or calibrate the older fast-PI captures.

## 2. Ares Timing-Model Description and Limits

### 2.1 VR4300 CPU Clock and COP0 Count Register
- The Nintendo 64 VR4300 CPU runs at **93.75 MHz**.
- The COP0 `Count` register increments at half CPU frequency: **46.875 MHz** (1 tick = ~21.333 ns).
- In Ares, `TICKS_READ()` accesses COP0 Count. Ares advances this register based on its guest scheduler.
- **Host CPU Speed Independence**: Host CPU performance (e.g. Apple Silicon M-series vs Intel x86_64) affects how fast Ares runs in *host wall-clock seconds*, but does **not** change the number of guest COP0 ticks recorded by the ROM.
- Ares initial Count value at ROM boot is hardcoded to a fixed startup value (Ares issue #350); therefore, only **relative Count deltas** (`b - a`) are meaningful.

### 2.2 Peripheral Interface (PI) DMA Timing Model
- **Project-level Ares model description**: The current working understanding is that Ares copies the requested data between the emulated cartridge image and RDRAM when the guest writes the PI length register (`PI_WR_LEN` / `PI_RD_LEN`), then schedules a timed completion event using PI domain timing registers. This description has not been validated here against a pinned Ares source revision.
  - `PI_BSD_DOM1_LAT_REG` (latency)
  - `PI_BSD_DOM1_PWD_REG` (pulse width)
  - `PI_BSD_DOM1_PGS_REG` (page size)
  - `PI_BSD_DOM1_RLS_REG` (release duration)
- Changes to PWD/RLS affect completion timing in the Ares runs recorded by this project. This is an emulator observation, not a measurement of SummerCart64 transfer service.
- **Model divergence from physical cartridge**: Ares does not reproduce the exact SummerCart64 FPGA state machine, cartridge memory-controller behavior, connector signal integrity, or all physical bus interactions. No numeric Ares-to-physical PI error or calibration factor is known. Any linearity or accuracy claim needs paired captures at the same settings.

### 2.3 Reality Signal Processor (RSP) Execution Model
- Ares models RSP execution with pipeline clocks, instruction issue rates, and internal stalls.
- **Sensor Scope in Tensor64**: In Tensor64, `rsp_ticks` is recorded by reading VR4300 COP0 Count immediately before submitting an RSP command list to `rspq` and immediately after `rspq_wait()` (and associated cache management).
- Consequently, `rsp_ticks` represents **CPU-observed RSP task completion latency**, which includes RSPQ queue dispatch, RSP pipeline execution, DMA transfers between RDRAM and DMEM/IMEM, and CPU interrupt/polling overhead. It is **not** an isolated hardware RSP cycle counter.

### 2.4 Memory Controller Arbitration & Bus Contention
- Physical N64 RDRAM utilizes a 9-bit Rambus channel (RDRAM) running at 250 MHz (500 MB/s peak burst).
- The Reality Coprocessor (RCP) memory controller arbitrates access between CPU, RSP, RDP, and PI DMA.
- Concurrent PI, CPU, RSP, and RDP activity can contend for shared physical memory resources. The impact for Tensor64's access pattern has not been measured on the target console.
- Treat Ares contention behavior as emulator-specific. No paired data quantifies its accuracy for RDRAM arbitration, cache effects, or concurrent DMA.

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

### Evidence classifications

Use these labels whenever citing a performance number:

| Label | Meaning | Example / limit |
|---|---|---|
| **Measured — Ares** | Raw guest-counter or telemetry value captured while the ROM ran in a named Ares build/configuration. | A `SMOL_STEP` Count delta is an Ares observation, not a physical console result. |
| **Measured — physical** | Raw counter/telemetry captured on the identified N64 and cartridge configuration. | No physical performance capture is currently recorded in this repository. |
| **Derived** | Arithmetic computed from measured values and stated assumptions. | Ticks divided by the guest Count rate gives Ares-modeled seconds; bytes divided by a defined PI service interval gives an Ares-only rate estimate. |
| **Modeled / scenario** | A projection using assumed rates, overlap, or compute service. | 18.5/24/36 MB/s planning cases are scenarios until measured on the target cartridge. |

Do not describe a derived Ares value as a physical measurement. A tick-to-seconds conversion uses the guest clock definition; it does not supply a hardware error bar. No Ares-to-physical numeric error bound or general scaling factor is currently available.

### Forbidden Calculations
1. **Never divide `rom_bytes` by `dma_ticks`** to compute PI transfer throughput. `dma_ticks` is exposed slab-acquisition wait; transfers that complete while other work runs do not contribute their full service interval to that wait. The historical conservative/aggressive Ares logs advertise **24.26/36.19 MB/s** (`ares-mac-falcon-sc64-conservative-2026-10-03.log` and `ares-mac-falcon-sc64-aggressive-2026-10-03.log`), but these figures match issued `rom_bytes` divided by exposed `dma_ticks`. They are invalid as total PI service-throughput estimates and must not be used to project physical SummerCart64 performance.
   A different counter is available in the K=21 `qroofline_full24` capture: `FINE_PI,dma_raw` sums per-DMA initiation-to-interrupt intervals. For step n=10, the log records 47,999,008 issued bytes and 121,675,210 `dma_raw` ticks; dividing bytes by that interval at 46.875 MHz gives approximately **18.49 MB/s**. This is a **derived Ares issue-to-interrupt estimate only**, for that run/configuration; it is not a physical measurement or a hardware calibration. The run and its provenance are documented in `docs/N64_NATIVE_ARCHITECTURE_STUDY_2026-10-03.md` §3 and recorded in `benchmarks/n64/results/ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log`. The study notes that the log does not embed the complete compiler flags or ROM/pack hashes, so the capture's build provenance is not independently self-authenticating.
2. **Never sum component timers to verify `total_ticks`**. Because PI DMA, RSP SIMD execution, and CPU work execute concurrently in overlapping pipelines, component sums will not equal total elapsed step time.

---

## 4. Standardized Ares Benchmarking Protocol

To make Ares captures reproducible and interpretable across environments:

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
> - **Evidence class**: Measured in Ares; seconds are ticks divided by the guest Count rate.
> - *Notice: These are Ares emulator results, not physical N64 console timings. Include the raw log, ROM/source/pack hashes, complete build flags, and Ares settings with the report.*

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
5. Keep each metric separate. `total_ticks` is end-to-end latency; `dma_ticks` is exposed wait; `dma_raw` is the sum of PI issue-to-interrupt intervals; and `rsp_ticks` is CPU-observed task latency. Do not combine or rename these as though they measured the same service.

### Phase 4: Paired repeated-run analysis

1. Use the same bit-identical ROM, pack, prompt, compiler/toolchain outputs, PI settings, and measurement boundaries in Ares and on hardware. Record ROM, pack, and source revision hashes; complete build flags; Ares version/settings; console revision; RDRAM/Expansion Pak; SummerCart64 firmware; and PI register values. If a setting cannot be matched, mark that comparison as unmatched.
2. Capture raw per-step and per-transfer records, checksums, and decode output. Repeat each platform/configuration in at least five independent runs, with warm-up behavior stated and at least twenty steady-state decode steps per run where feasible. Preserve all samples, including failures; do not report only a selected best run.
3. For each metric, report Ares and physical distributions separately (median, range, and p95 when sample size supports it), then report a metric-specific physical/Ares ratio for matched samples. Compare PI service using completed bytes and the summed issue-to-interrupt intervals; report exposed slab-acquisition wait separately. Compare end-to-end step latency directly at the same token positions and workload.
4. Do not assume a single scaling factor applies to PI, CPU, RSP, cache, and end-to-end latency. Any observed ratio describes only the tested build, hardware, firmware, settings, workload, and sample range. Do not claim a general error bound until broader paired data support one; the current repository has no numeric bound.
5. Keep `total_ticks` as its own end-to-end measure. Component counters overlap and are diagnostic; they must not be summed to reconstruct total latency or used to infer a hardware bottleneck without matching physical telemetry.
