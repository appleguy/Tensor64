# Physical N64 Hardware Probe Rerun & Console Sanity Check — v1.0

**Date:** 2026-10-18 (2026-10-17 20:53 PDT)  
**Author:** Gemini Flash (Task Execution)  
**Status:** BLOCKED at Step 0 (Console Sanity Failure: AUX unresponsive, 0 guest USB lines)  
**Classification:** `MEASURED-PHYS`  
**Shared Hardware Protocol:** `sc64_session` lock acquired with bounded queueing; console reset verification attempted.  
**Durable Receipt:** `/Volumes/NVM/Tensor64-Private/working/physical-sc64/step0-sanity/receipt.json`

---

## 1. Executive Summary: Step 0 Halt

Per owner-approved handoff instructions (`docs/research_notes/2026-10-18_flash_probe_rerun_and_rsp_patch_handoff_v1.md`), Step 0 console sanity verification was executed inside an exclusive `sc64_lock` session using the known-good physical ROM from 2026-10-16 (`sd_engram_probe.z64`, SHA-256 `348e2c9bdc3375dc25e3759071e7a2aa023c57a7c25d3b3eacf2d1f814eaae53`).

**Result:** The console sanity gate **FAILED**.
- SummerCart64 USB/FTDI interface is responsive to host control (`CMDv` returns `SC64 identify: SCv2`).
- ROM upload to cartridge SDRAM succeeded.
- However, the N64 guest CPU never executed or acknowledged AUX commands (`Warning: no response for [Halt] AUX message`, `Warning: no response for [Reboot] AUX message`).
- The 60-second passive debug listener captured 0 lines of N64 CPU output (only the host deployer banner `[Debug]: Started`).
- Subsequent standalone AUX ping and halt probes timed out without N64 acknowledgement.

Per the explicit contract ("*If AUX still does not answer, stop and report exactly what you saw; do not retry in a loop*"), all physical probe reruns (Steps 1–2) and RSP audit patches (Step 3) are halted pending console hardware power/seating verification.

---

## 2. Telemetry and Run Trace

### 2.1 Hardware and Port Identification
- **Bulk Port (FTDI):** `ftdi://s:0x0403:0x6014:SC64A9NQ69`
- **Serial / Debug Port:** `serial:///dev/cu.usbserial-SC64A9NQ69`
- **SC64 Firmware Identity:** `SC64 identify: SCv2`

### 2.2 Known-Good ROM Upload
```
Uploading sd_engram_probe.z64 via ftdi://s:0x0403:0x6014:SC64A9NQ69...
Upload exit code: 0
Upload stdout:
Warning: no response for [Halt] AUX message
Uploading ROM [sd_engram_probe.z64]... done
Save type set to [SRAM 256k]
Boot mode set to [Bootloader -> ROM]
Warning: no response for [Reboot] AUX message
```

### 2.3 Guest USB Stream Monitoring
A passive debug listener was attached to `serial:///dev/cu.usbserial-SC64A9NQ69` for 60 seconds:
- **Bytes captured:** 17 bytes (`[Debug]: Started\n`)
- **Guest lines emitted:** 0 lines (expected `T64LIVE,BOOT`, `T64BENCH,START`, etc.)
- **Terminal marker:** `None`

### 2.4 AUX Command Diagnostics
- `python3 scripts/sc64_aux_control.py ping`:
  ```
  SC64 AUX ping: no matching N64 acknowledgement within 2.0s
  ```
- `python3 scripts/sc64_aux_control.py halt`:
  ```
  SC64 AUX halt: no matching N64 acknowledgement within 2.0s
  ```

---

## 3. Physical Diagnosis

The SummerCart64 cartridge derives USB power directly from the host Mac Pro USB-C connection, allowing FTDI serial communication and FPGA firmware identification (`SCv2`) even when the Nintendo 64 console mainboard is unpowered or stalled.

Because the cartridge SDRAM successfully accepts the ROM upload but the VR4300 CPU neither launches nor acknowledges AUX messages, one of the following physical states is present:
1. **Console Power Switch / AC Adapter:** The physical sliding power switch on the N64 console may not be fully in the ON position, or the N64 AC power brick is unpowered/unplugged.
2. **Cartridge Connector Contact:** Oxidation or marginal pin contact on the 30-year-old cartridge edge connector can prevent the N64 motherboard from releasing reset or reading the cartridge header.
3. **Hard Motherboard Hang:** The console may be wedged in an un-clocked state that requires a physical power cycle (power switch OFF for 5 seconds, then ON).

Execution is cleanly stopped at Step 0 per instructions without retrying in a loop.
