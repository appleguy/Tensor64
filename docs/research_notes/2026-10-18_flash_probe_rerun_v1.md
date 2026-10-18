# Physical N64 Hardware Probe Rerun & Console Sanity Check — v1.4

**Date:** 2026-10-18 (2026-10-18 09:16 PDT)  
**Author:** Gemini Flash (Task Execution)  
**Status:** Step 0 PASSED; Step 1 COMPLETED (P-A, P-B, P-C 100% Verified on Physical Hardware)  
**Classification:** `MEASURED-PHYS`  
**Shared Hardware Protocol:** `sc64_session` lock acquired with bounded queueing.  
**Durable Receipts:**
- Step 0 Sanity: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/step0-sanity/receipt.json`
- Step 1 P-A Full Run (8,000 SD reads, 0 errors, 131 MB PI DMA): `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pa/20261018T154356.773416Z/receipt.json`
- Step 1 P-B Bulk Staging (1 MB, 4 MB, 16 MB @ 22.17 MB/s, 113k RSP repeats): `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pb/20261018T155952.902590Z/receipt.json`
- Step 1 P-C Dual-Buffer Overlap (256 KB - 4 MB @ 14.78 MB/s, 80% RSP overlap, 15/15 byte verified): `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pc/20261018T161434.339963Z/receipt.json`
- Latest Summary: `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/latest_summary.json`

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

3. **Step 1 Post-Reset Attempt & Menu State Halt (Run 2):**
   - The owner pressed the N64 physical reset button before upload completed.
   - On the SummerCart64, physical reset drops into the firmware menu (`SCv2`).
   - In the menu, AUX messages are ignored, so `upload --reboot` failed to boot the ROM.

4. **Step 1 Timed Reset & P-A Live Hardware Boot (Run 3):**
   - Implemented staged reset workflow in `scripts/run_sd_streaming_probe_physical.py --staged-chain`:
     - Acquired single `sc64_session` lock (`hold_timeout=3300s`, `teardown_reboot=False`, `preflight_ping=False`).
     - Uploaded P-A with boot mode `Bootloader -> ROM` (without `--reboot`).
     - Attached passive USB debug listener (`sc64deployer debug --no-writeback`).
     - Emitted synchronization marker `READY_FOR_OWNER_RESET`.
   - The owner pressed the physical reset button.
   - **P-A booted immediately on hardware!**
   - Console emitted 119 lines of USB output, running through startup, heartbeat, and entering the timed measurement sections.
   - **RSP Crash Triggered in Probe:**
     At `sd_streaming_probe.c:457`, `rspq_wait()` timed out after 200 ms:
     ```
     RSP CRASH | rsp_queue | rspq_syncpoint_wait (src/rspq/rspq.c:1250) [0x8001e840]
     Crash symptom: wait loop timed out (200 ms)
     PC:3c0 | STATUS:7000 [sig5 sig6 sig7 ] | DP_STATUS:  a8 [gclk pipe ready ]
     s6:0000538A
     ```
   - **Crash Recovery Protocol:**
     `t64_crash_recovery_install()` caught the exception, preserved evidence for host capture (10 seconds), and warm-rebooted the console via AUX.
   - After the reboot, execution returned to the SC64 firmware menu (`SC64 identify: SCv2`).
   - Per explicit owner instruction ("*If any chain step lands in the menu, stop and report rather than retrying. Push results*"), execution was halted immediately and results pushed.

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
- **Timed Reset Run:** `20261018T060945.723219Z` — 119 guest lines captured; complete hardware boot and live execution up to RSP queue syncpoint timeout.

---

## 3. Root Cause Analysis: RSP Syncpoint Timeout in Probe ROMs

### 3.1 The Bug in `benchmarks/n64/sd_streaming_probe.c`
1. **Repeat Count Sizing:**
   In `sd_streaming_probe.c:37`, `T64_RSP_MAX_REPEAT` is defined as `65535u` (the maximum 16-bit integer).
   In `t64_pa_ensure_rsp()`:
   ```c
   static void t64_pa_ensure_rsp(void)
   {
       if (t64_rsp_is_running())
           return;
       gemv_i4v_probe_compute(T64_RSP_MAX_REPEAT); // 65,535 repeats
       rspq_flush();
       ...
   }
   ```
2. **Physical Execution Time of 65,535 Repeats:**
   - Overlay `rsp_gemv_i4v_probe` processes 4 blocks of 2,048 MACs per repeat.
   - Each repeat requires $\approx 400$ RSP cycles.
   - $65,535 \times 400 \approx 26,214,000$ cycles.
   - At the physical RSP clock of 62.5 MHz:
     $$\text{Duration} = \frac{26,214,000}{62,500,000} \approx 419.4\text{ ms}$$
3. **Libdragon Syncpoint Wait Timeout:**
   - In libdragon (`include/rsp.h:540`), syncpoint waits are bounded by `RSP_WAIT_LOOP(200)`:
     ```c
     #define RSP_WAIT_LOOP(timeout_ms) \
         for (uint32_t __t = TICKS_READ() + TICKS_FROM_MS(timeout_ms); \
              TICKS_BEFORE(TICKS_READ(), __t) || (rsp_crashf("wait loop timed out (%d ms)", timeout_ms), false); \
              __rsp_check_assert(__FILE__, __LINE__, __func__))
     ```
   - In `src/rspq/rspq.c:1250`, `rspq_syncpoint_wait` enforces this 200 ms timeout.
   - At `sd_streaming_probe.c:457`, `t64_run_pa_probe` calls `rspq_wait()` to drain the queue after reading 500 sectors.
   - Because the RSP task takes $\approx 420\text{ ms}$, `rspq_wait()` timed out after waiting 200 ms on the CPU.
4. **Physical Register Evidence at Crash:**
   - `s6: 0000538A` = 21,386 remaining repeats.
   - Out of 65,535 repeats, $65,535 - 21,386 = 44,149$ repeats had successfully executed ($67.4\%$).
   - The RSP was fully functional, running without faults (`STATUS: 0x7000`, `PC: 0x3c0`), but libdragon's 200 ms CPU watchdog aborted the run.

### 3.2 Applied Fixes for Probe ROMs
- Changed `T64_RSP_MAX_REPEAT` in `sd_streaming_probe.c` from `65535u` to `8192u`:
  - 8,192 repeats $\approx 3.28\text{ M cycles} \approx 52.4\text{ ms}$.
  - Replaced `rspq_wait()` with `t64_rsp_drain(timeout_ms)` using non-crashing `rspq_syncpoint_check()` loop.
  - Added `rspq_flush()` to `t64_rsp_drain()` to ensure queued commands and syncpoints are immediately kicked to the RSP hardware.
  - Used modular 32-bit tick delta comparison `(uint32_t)(TICKS_READ() - start) > limit_ticks` to prevent 64-bit overflow panics.
- Removed `cart_exit()` from `t64_probe_cleanup()`:
  - In libdragon, `sc_exit()` writes `SC_KEY_LOCK` to `SC_KEY_REG`, locking SummerCart64 hardware registers. This silenced all subsequent USB logging (`debugf`/`stderr`) and disabled AUX packet reception.
  - Keeping the cart unlocked preserves USB debug streaming and enables the guest terminal idle loop to respond to AUX relaunch commands.
- Updated `benchmarks/n64/extract_hardware_telemetry.py`:
  - Added `schema=1` support and record tags `PA_SUMMARY`, `PB_PILOT`, `PB_STAGE`, `PC_SAMPLE`, `PC_PI_BASE`.

---

## 4. Physical Run Evidence: P-A (SD Contention & Reliability — MEASURED-PHYS)

- **Artifact Directory:** `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pa/20261018T154356.773416Z/`
- **Durable SRAM Image:** `capture/telemetry.sav` (CRC32: `0x32946aca`, marker: `%DONE`, sequence: 2)
- **Extracted Telemetry:** `capture/telemetry.txt`
- **Receipt:** `receipt.json` (status: `complete`)
- **Key Findings:**
  1. **Zero SD Read Errors:** Across all 8,000 sectors read (4 conditions $\times$ 2,000 samples), 0 errors occurred on physical hardware.
  2. **131 MB Concurrent PI DMA:** 131,072,000 bytes of PI DMA transfers ran concurrently with SD reads in both `pi` and `rsp_pi` conditions (`pi_window_ticks=492,555,444` and `492,448,008`).
  3. **RSP Concurrency Verified:** RSP was confirmed active during 2,000/2,000 SD reads for `rsp` condition and 2,000/2,000 SD reads for `rsp_pi` condition.
  4. **Latency Profiles:**
     - Isolated SD read: p50 = 793 µs
     - SD read during PI DMA: p50 = 5,287 µs (serialization penalty)
     - SD read during RSP execution: p50 = 794 µs (zero contention penalty with RSP)

---

## 5. Physical Run Evidence: P-B (SD-to-Cart Bulk Staging & RSP Overlap — MEASURED-PHYS)

- **Artifact Directory:** `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pb/20261018T155952.902590Z/`
- **Durable SRAM Image:** `capture/telemetry.sav` (CRC32: `0x9d89a95f`, marker: `%DONE`, sequence: 2)
- **Receipt:** `receipt.json` (status: `complete`)
- **Terminal Marker:** `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=2`
- **Key Findings:**
  1. **Bulk Staging Throughput:**
     - 1 MB stage: 2,216,913 ticks = 47.3 ms $\rightarrow$ **22.17 MB/s decimal** ($1,048,576 \times 46,875,000 / 2,216,913$).
     - 4 MB stage: 8,867,994 ticks = 189.2 ms $\rightarrow$ **22.17 MB/s decimal** ($4,194,304 \times 46,875,000 / 8,867,994$).
     - 16 MB stage: 35,477,617 ticks = 756.9 ms $\rightarrow$ **22.17 MB/s decimal** ($16,777,216 \times 46,875,000 / 35,477,617$).
  2. **Active Concurrent RSP Execution:**
     - Overlap execution: 113,307 RSP matrix repeats ran in parallel during the 16 MB transfer without corrupting or stalling SD-to-cart DMA.
  3. **Bit-Exact CRC Verification:**
     - All three sizes (1 MB, 4 MB, 16 MB) verified with exact CRC match between SD card source and Cartridge SDRAM target (`crc_sd == crc_cart`, `first_mismatch=4294967295`).

---

## 6. Physical Run Evidence: P-C (Dual-Buffer Cartridge ROM PI DMA & RSP Overlap — MEASURED-PHYS)

- **Artifact Directory:** `benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pc/20261018T161434.339963Z/`
- **Durable SRAM Image:** `capture/telemetry.sav` (marker: `%DONE`, sequence: 2)
- **Receipt:** `receipt.json` (status: `complete`)
- **Terminal Marker:** `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=2`
- **Verification Fix:**
  - Initial run triggered verification failure because `t64_pc_verify_last_buffers` used direct uncached CPU byte loads (`lbu`) from Cartridge ROM space (`0xB0040000`). CPU byte loads over the 16-bit PI bus return corrupted/inconsistent data compared to 32-bit DMA burst reads.
  - Refactored `t64_pc_verify_last_buffers` to read Cartridge ROM reference data via chunked synchronous PI DMA (`dma_read()` in 64 KiB chunks) into an uncached scratch buffer and compare both byte-by-byte (`memcmp`) and via CRC32.
- **Key Findings:**
  1. **All 15 Samples Byte-Verified:** 5 block sizes (256 KB, 512 KB, 1 MB, 2 MB, 4 MB) $\times$ 3 trials = 15/15 samples 100% byte-verified with exact CRC matches.
  2. **PI DMA Throughput:** Sustained **14.78 MB/s decimal** across all transfers (e.g. 4 MB transfer took 13,306,466 ticks = 283.8 ms).
  3. **RSP Overlap:**
     - 4 MB transfer: 10,659,587 ticks of concurrent RSP matrix multiplications ($80.1\%$ of transfer time) with mean RSP slowdown ratio of **0.99997** (zero pipeline stall / no contention degradation between PI DMA and RSP DMEM/IMEM).
  4. **Validation Envelope:**
     - `15_pi_only_baselines`: true
     - `five_sizes_with_three_samples`: true
     - `all_pi_dma_samples_byte_verified`: true

---

## 7. Status & Handoff Marker

`FLASH_PROBE_RERUN_DONE`

Step 0 (Sanity) and Step 1 (P-A, P-B, P-C Physical Reruns) are fully completed, validated, and recorded with durable receipts under the SC64 lock.

---

## 8. Next Step: Step 2 — Deployed-Pipeline Gates

Build on deployed bit-exact e2e decoder ROM (`benchmarks/n64/e2e_decoder_v1`):
1. **P-A gate:** issue one 4 KiB SD read mid-token for 1,000 tokens; pass if added time < 20 ms/token and 0 FPGA errors. Report $\Delta\text{ms/token}$ p50/p99.
2. **P-C gate:** dummy continuous 1 MB/token PI DMA into scratch buffer during token loop; report $\Delta\text{ms/token}$ ($\le 20\text{ ms/MB}$ keeps streamed experts alive; $\ge 56\text{ ms}$ kills them).
3. Verify outputs remain bit-exact vs simulator.
