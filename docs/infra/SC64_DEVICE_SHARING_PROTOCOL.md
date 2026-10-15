# SummerCart64 (SC64) Physical Device Sharing & Reset Protocol

## 1. Background & Problem Statement

Tensor64 relies on physical Nintendo 64 hardware (`NUS-CPU-04` with 8 MiB RDRAM Expansion Pak) and SummerCart64 (SC64) over USB/FTDI as the definitive ground truth for kernel execution, DMA bandwidth, and memory latency.

Previously, autonomous benchmarking agents (Gemini, Sol, Qwen, etc.) risked wedging the console into an unrecoverable state requiring human physical reset button presses:
1. **Unhandled CPU Exceptions:** Under libdragon's default exception inspector, an unhandled exception (FPU notimpl, TLB miss, assertion, break) renders a crash screen and spins indefinitely with interrupts disabled. Because the console stops servicing USB/AUX polling, host reset commands (`sc64 deploy --reboot`, `sc64_aux_control.py reboot`) were ignored.
2. **Fragmented Host Locks:** Individual runner scripts implemented disparate flock logic against `/tmp/tensor64-sc64-supervisor.lock`, sometimes failing immediately instead of queueing, and failing to reboot or quiesce the console when aborted by timeout or exception.

---

## 2. Layered Architecture & Recovery Infrastructure

The device sharing infrastructure enforces reliability at both the guest ROM layer and the host orchestration layer:

```
+-------------------------------------------------------------------+
|                        Host Process Layer                         |
|  scripts/sc64_session() context manager                           |
|  - Bounded lock queueing with stale PID detection                |
|  - Pre-flight port availability & AUX ping/identify check        |
|  - Guaranteed teardown: AUX reboot on exit/exception/SIGINT       |
+-------------------------------------------------------------------+
                                  |
                                  | FTDI USB / AUX Commands
                                  v
+-------------------------------------------------------------------+
|                      Nintendo 64 Guest Layer                      |
|  benchmarks/n64/crash_recovery.c                                  |
|  - t64_crash_recovery_install() at entry of main()                |
|  - Exception handler saves capsule to SRAM & logs via debugf      |
|  - Bounded 8s AUX polling window (crash_poll_sc64_bounded)        |
|  - Auto-reboot (sc64aux_reboot) on timeout: N64 NEVER DEADLOCKS  |
|  - PI bus quiesce on NMI RESET interrupt                          |
+-------------------------------------------------------------------+
```

### 2.1 Guest-Side Crash Resiliency (`benchmarks/n64/crash_recovery.c`)

- **Mandatory Installation:** Every N64 benchmark entrypoint (`main()`) must call `t64_crash_recovery_install()` as its very first executable line:
  ```c
  #include "../crash_recovery.h"

  int main(void) {
      t64_crash_recovery_install();
      ...
  }
  ```
- **Telemetry on Exception:** When an exception occurs, `t64_exception_handler()` captures register state, attempts to record a durable crash capsule to SRAM, and immediately flushes diagnostic output over the USB debug pipe (`debugf`):
  ```
  CRASH: CPU Exception: type=2, code=9 (Breakpoint), epc=0x8000ea1c, badvaddr=...
  T64BENCH,CRASH,type=2,code=9,epc=0x8000ea1c,capsule_saved=...
  ```
- **Bounded Polling Window & Auto-Reboot:**
  Instead of entering an infinite dead spin, the handler enters `crash_poll_sc64_bounded(8000)`:
  - Actively polls SummerCart64 AUX registers for incoming host reboot commands (`SC64_AUX_REBOOT` = `0xFF000002` or `T64_AUX_REBOOT_ALT` = `0x54365242`).
  - If no host command arrives within 8 seconds, it logs `T64BENCH,CRASH_AUTO_REBOOT,window_ms=8000` and autonomously executes `sc64aux_reboot()`.
  - The console resets cleanly back to the SummerCart64 firmware menu, restoring host communication without physical intervention.
- **NMI Reset Quiescence:** The installed RESET handler resets the Peripheral Interface (`N64_PI_STATUS = N64_PI_RESET | N64_PI_CLR_INTR`), preventing in-flight PI DMAs from corrupting RCP state during soft resets.

### 2.2 Host Lock & Session Manager (`scripts/sc64_lock.py`)

All host-side access to physical SC64 hardware MUST use the `sc64_session` context manager:

```python
from sc64_lock import sc64_session

with sc64_session(
    "benchmark-run",
    wait_timeout=300.0,
    hold_timeout=1200.0,
    preflight_ping=True,
    teardown_reboot=True,
) as session:
    # Exclusive hardware lock held
    port = session.port
    ...
# Teardown reboot automatically issued, lock cleanly released
```

Key guarantees provided by `sc64_session`:
1. **Bounded Queueing (`wait_timeout`):** If another process owns `/tmp/tensor64-sc64-supervisor.lock`, subsequent callers wait with periodic progress reporting (`[sc64_lock] Waiting for SC64 lock... held by PID 12345`). Stale locks from terminated PIDs (`is_pid_alive(pid) == False`) are reported and handled.
2. **Pre-flight Health Check:** Inspects `/dev/cu.usbserial-SC64*` via `lsof` to ensure no stray process holds the port open, and verifies that the cart or running guest responds to AUX ping or identify.
3. **Guaranteed Teardown Reboot:** On exit, exception, watchdog timeout (`hold_timeout`), or OS signals (`SIGINT`, `SIGTERM`), the session issues `sc64_aux_control.py reboot` (`teardown_console()`) to ensure no benchmark ROM remains executing or staged in Cartridge SDRAM.
4. **Process Reentrancy:** Supports nested sessions within the same process thread hierarchy, tracking depth and executing teardown only upon exit of the outermost session.

### 2.3 Standalone Reset Utility (`scripts/sc64_console_reset.py`)

For manual operator use or automated health probes, `scripts/sc64_console_reset.py` acquires the hardware lock, dispatches an AUX reboot, verifies that the cart firmware has recovered (`identify`), and exits:

```bash
# Basic reset with recovery verification
python3 scripts/sc64_console_reset.py

# Custom timeouts
python3 scripts/sc64_console_reset.py --wait-timeout 10.0 --timeout 3.0 --retries 5
```

Exit codes:
- `0`: Success (reboot issued and console responsiveness verified).
- `1`: Failed verification or unexpected error.
- `2`: Lock acquisition timed out (another run is holding the console).
- `3`: Device communication error (serial port missing or busy).

---

## 3. Standardized Host Runners

The following runner scripts are standardized on `sc64_session`:
- `scripts/run_e2e_decoder_v1_physical.py`: End-to-end full decoder physical runner.
- `scripts/run_sol5_pipeline_v1_physical.py`: SOL5 single-session upload/capture runner.
- `scripts/run_resident_rsp_block_v2_physical.py`: Resident RSP block v2 benchmark runner.
- `scripts/run_engram_microbench_physical.py`: Engram streaming microbenchmark runner.

---

## 4. Operational Checklist for New Benchmarks

When adding a new benchmark or physical test target:
1. **Add Include:** Add `#include "../crash_recovery.h"` in your C entrypoint.
2. **Install Early:** Call `t64_crash_recovery_install();` as the very first statement in `main()`.
3. **Link Object Files:** Ensure your target's `Makefile` compiles and links `$(BUILD_DIR)/crash_recovery.o` and `$(BUILD_DIR)/sc64aux.o`.
4. **Use Session Manager:** Wrap host runner execution in `with sc64_session(...):`.
5. **No Direct Polling:** Never poll AUX or scrape SRAM during timed benchmark execution; listen passively on the USB debug stream for `T64BENCH,SAVE_DMA_COMPLETE,DONE` before reading telemetry.
6. **Mainline Only:** Verify that changes pass `./scripts/check_upstream_main_only.sh`.
