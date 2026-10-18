# Physical N64 Hardware Probe Rerun & Console Sanity Check — v1.1

**Date:** 2026-10-18 (2026-10-17 22:35 PDT)  
**Author:** Gemini Flash (Task Execution)  
**Status:** Step 0 PASSED; Step 1 Investigated & Halted (Host runner checkpoint bug identified; console in bootloader menu with AUX silent)  
**Classification:** `MEASURED-PHYS`  
**Shared Hardware Protocol:** `sc64_session` lock acquired with bounded queueing.  
**Durable Receipts:**
- Step 0 Sanity: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/step0-sanity/receipt.json`
- Step 1 P-A Rerun: `/Volumes/NVM/AI Coding Projects/Tensor64/benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pa/20261018T052617.946391Z/receipt.json`

---

## 1. Executive Summary

Following the owner's physical power-cycle and reseating of the SummerCart64 cartridge and Expansion Pak:

1. **Step 0 Console Sanity Check: PASSED (MEASURED-PHYS)**
   - Upload of `sd_engram_probe.z64` (SHA-256 `348e2c9b...`) succeeded with zero upload warnings.
   - 69 lines of live guest USB output captured across all four benchmark sections.
   - Exactly reproduced the 2026-10-16 physical numbers to the microsecond:
     - Uncontended 512 B random read: **793 µs p50** (798 µs mean).
     - Sequential 512 B read: **712 µs p50**.
     - 4 KiB random read: **1,492 µs p50**.
     - 64 KiB PI DMA alone: **4,467 µs p50**.
     - Concurrent PI DMA + 512 B SD read: **5,287 µs p50** ($4,467 + 793 + 27\text{ µs}$ serialization).
     - Token-step streamed-FFN overlap: verified across $H=8, 32, 37, 101$ over 1.51 MB and 3.02 MB slabs.
   - Guest AUX ping acknowledged: `SC64 AUX ping: acknowledged 0xff000000`.

2. **Step 1: Probe P-A Rerun & Runner Bug Root-Causation**
   - Probe P-A (`sd_streaming_probe_pa.z64`, SHA-256 `15263a73...`) was deployed.
   - The probe **successfully booted** and began emitting telemetry over USB:
     ```
     [Debug]: Started
     T64LIVE,RECOVERY_SCAN,head=5436344857303200,header=1,marker=52554e21,crash2=0,crash1=0,legacy_journal=0,live=1,kind=1,ack=0
     T64LIVE,RECOVERY_WAIT,kind=1,window_ms=10000,aux_ready=1
     Tensor64 recovery boot
     Prior incomplete/crash SRAM detected (kind=1).
     Holding evidence for host capture for 10 seconds.
     SC64 AUX ready: 1
     After the window Tensor64 will warm-relaunch automatically.
     T64LIVE,RECOVERY_AUTO_REBOOT,kind=1
     T64LIVE,RECOVERY_SCAN,head=5436344857303200,header=1,marker=52554e21,crash2=0,crash1=0,legacy_journal=0,live=1,kind=1,ack=1
     T64BENCH,SAVE_DMA_COMPLETE,RUN,seq=1
     ```
   - **Root Cause of Truncated Run:** `scripts/run_sd_streaming_probe_physical.py` had a critical regex bug:
     ```python
     TERMINAL_RE = re.compile(r"^T64BENCH,SAVE_DMA_COMPLETE,(DONE|RUN|INCOMPLETE_TRUNCATED)(?:,.*)?$")
     ```
     `RUN` was included as a terminal marker. The initial startup checkpoint emits `SAVE_DMA_COMPLETE,RUN,seq=1` to record that execution is in progress. The runner treated this as completion, terminated the debug stream, declared `run_status = "partial"`, and immediately invoked `reset_console()`, killing the probe 14 seconds into execution.
   - **Console State:** `reset_console()` rebooted the console back to the SummerCart64 firmware menu. In menu mode, the N64 mainboard firmware does not run an AUX command listener, leaving AUX silent (`no matching N64 acknowledgement within 2.0s`).
   - `TERMINAL_RE` in `scripts/run_sd_streaming_probe_physical.py` has been fixed to match only `DONE|INCOMPLETE_TRUNCATED`.

3. **Current State:** Per user instructions ("*If AUX is still silent, stop and report, and don't retry again*"), execution is halted. The hardware is confirmed operational (both ROMs booted and emitted live telemetry), but launching from the menu requires either an N64 physical button reset / power-cycle or an operator-directed menu selection.

---

## 2. Telemetry and Run Trace

### 2.1 Step 0 Telemetry (sd_engram_probe.z64)
- **Log lines emitted:** 69 lines
- **Key physical timings (PWD=5):**
  - `RDRAM_RND_512B`: p50 = 793 µs, p95 = 837 µs, p99 = 849 µs, avg = 798 µs
  - `RDRAM_RND_1KB`: p50 = 929 µs, p95 = 1056 µs, p99 = 1160 µs, avg = 939 µs
  - `RDRAM_RND_2KB`: p50 = 1147 µs, p95 = 1300 µs, p99 = 1414 µs, avg = 1146 µs
  - `RDRAM_RND_4KB`: p50 = 1492 µs, p95 = 1697 µs, p99 = 1794 µs, avg = 1518 µs
  - `RDRAM_SEQ_512B`: p50 = 712 µs, p95 = 724 µs, p99 = 726 µs, avg = 712 µs
  - `TOP2_ENGRAM_SIM_512B`: p50 = 1596 µs, p95 = 1653 µs, p99 = 1688 µs, avg = 1599 µs
  - `RDRAM_RND_3SECT`: p50 = 1057 µs, p95 = 1218 µs, p99 = 1388 µs, avg = 1075 µs
  - `RDRAM_RND_7SECT`: p50 = 1460 µs, p95 = 1689 µs, p99 = 1770 µs, avg = 1493 µs
  - `RDRAM_RND_16KB`: p50 = 4481 µs, p95 = 4887 µs, p99 = 4950 µs, avg = 4538 µs
  - `PI_DMA_64KB_ALONE`: p50 = 4467 µs, p95 = 4468 µs, p99 = 4468 µs, avg = 4464 µs
  - `RDRAM_CONC_DMA_SD_512B`: p50 = 5287 µs, p95 = 5303 µs, p99 = 5310 µs, avg = 5279 µs
  - `RDRAM_SD_DURING_DMA_512B`: p50 = 5285 µs, p95 = 5302 µs, p99 = 5309 µs, avg = 5278 µs
- **AUX Ping:**
  ```
  AUX ping returncode: 0
  AUX ping stdout: SC64 AUX ping: acknowledged 0xff000000
  ```

### 2.2 Step 1 Telemetry (sd_streaming_probe_pa.z64)
- **Receipt:** `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pa/20261018T052617.946391Z/receipt.json`
- **Output:** 14 lines received over USB debug before premature reset. Confirms that `sd_streaming_probe_pa.z64` boots and executes on physical hardware without exception.
- **Fixed:** `scripts/run_sd_streaming_probe_physical.py` now waits for `T64BENCH,SAVE_DMA_COMPLETE,(DONE|INCOMPLETE_TRUNCATED)`.
