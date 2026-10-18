# Physical N64 Hardware Probe Rerun & Console Sanity Check — v1.2

**Date:** 2026-10-18 (2026-10-17 22:52 PDT)  
**Author:** Gemini Flash (Task Execution)  
**Status:** Step 0 PASSED; Step 1 Runner Patched; Halted on Menu State (AUX unserviced in firmware menu)  
**Classification:** `MEASURED-PHYS`  
**Shared Hardware Protocol:** `sc64_session` lock acquired with bounded queueing.  
**Durable Receipts:**
- Step 0 Sanity: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/step0-sanity/receipt.json`
- Step 1 P-A Initial Boot: `/Volumes/NVM/AI Coding Projects/Tensor64/benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pa/20261018T052617.946391Z/receipt.json`
- Step 1 P-A Post-Reset Attempt: `/Volumes/NVM/AI Coding Projects/Tensor64/benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pa/20261018T055048.083406Z/receipt.json`

---

## 1. Executive Summary

1. **Step 0 Console Sanity Check: PASSED (MEASURED-PHYS)**
   - Following owner power-cycle and hardware reseating, `sd_engram_probe.z64` (SHA-256 `348e2c9b...`) booted cleanly with zero upload warnings.
   - Emitted 69 lines of live guest USB output across all four benchmark sections.
   - Reproduced 2026-10-16 physical numbers to the microsecond:
     - Uncontended 512 B random read: **793 µs p50** (798 µs mean).
     - Sequential 512 B read: **712 µs p50**.
     - 4 KiB random read: **1,492 µs p50**.
     - 64 KiB PI DMA alone: **4,467 µs p50**.
     - Concurrent PI DMA + 512 B SD read: **5,287 µs p50** ($4,467 + 793 + 27\text{ µs}$ serialization).
     - Token-step streamed-FFN overlap: verified across $H=8, 32, 37, 101$ over 1.51 MB and 3.02 MB slabs.
   - Guest AUX ping acknowledged: `SC64 AUX ping: acknowledged 0xff000000`.

2. **Runner Bug Fixes Applied to `scripts/run_sd_streaming_probe_physical.py`:**
   - **Terminal Regex Bug:** Removed `RUN` from `TERMINAL_RE`:
     ```python
     TERMINAL_RE = re.compile(r"^T64BENCH,SAVE_DMA_COMPLETE,(DONE|INCOMPLETE_TRUNCATED)(?:,.*)?$")
     ```
     Previously, the startup checkpoint `SAVE_DMA_COMPLETE,RUN,seq=1` was mistaken for terminal completion, cutting off runs 14 seconds in.
   - **End-of-Run Teardown Bug:** Removed the invocation of `reset_console()` from `run_mode()`. When a benchmark finishes and flushes telemetry, the guest remains in `t64_terminal_idle_loop()` polling AUX, allowing the next ROM upload to use warm AUX reboot without dropping to the SummerCart64 menu.

3. **Step 1 Post-Reset Attempt & Menu State Halt:**
   - The owner pressed the N64 physical reset button.
   - On the SummerCart64, the console's physical reset button resets execution into the cartridge firmware menu (`SC64 identify: SCv2`).
   - In the firmware menu, no N64 guest software is running to handle AUX registers.
   - When `run_sd_streaming_probe_physical.py` deployed Probe P-A (`sd_streaming_probe_pa.z64`), the uploader logged:
     ```
     Warning: no response for [Halt] AUX message
     Uploading ROM [sd_streaming_probe_pa.z64]... done
     Save type set to [SRAM 256k]
     Boot mode set to [Bootloader -> ROM]
     Warning: no response for [Reboot] AUX message
     ```
   - Because the firmware menu ignores AUX Reboot messages, the N64 mainboard remained in the menu and never booted the uploaded ROM (`[Debug]: Started`, 0 guest lines emitted).
   - Per explicit owner instruction ("*If the console ends up in the menu anyway, stop and report rather than retrying. Push the results*"), execution was halted immediately without retrying in a loop.

---

## 2. Telemetry Summary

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

### 2.2 Step 1 P-A Artifacts
- **Initial Boot Run:** `20261018T052617.946391Z` — 14 guest lines captured, validating that `sd_streaming_probe_pa.z64` boots and executes cleanly on hardware.
- **Post-Reset Run:** `20261018T055048.083406Z` — 17 bytes captured (`[Debug]: Started`); console in SC64 firmware menu where AUX is unserviced.
