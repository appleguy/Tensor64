# SummerCart64 (SC64) Physical Device Sharing & Reset Protocol

## 1. Background & Problem Statement

Tensor64 relies on physical Nintendo 64 hardware (`NUS-CPU-04` with 8 MiB RDRAM Expansion Pak) and SummerCart64 (SC64) over USB/FTDI as the definitive ground truth for kernel execution, DMA bandwidth, and memory latency.

Previously, autonomous benchmarking agents (Gemini, Sol, Qwen, etc.) risked wedging the console into an unrecoverable state requiring human physical reset button presses:
1. **Unhandled CPU Exceptions and fatal paths:** Under libdragon's default exception inspector, an unhandled CPU exception renders a crash screen and spins indefinitely with interrupts disabled. Before the recovery hooks below, RSPQ crashes, failed C assertions, and direct `abort()` calls could take a similar non-returning path without polling AUX.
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
|  - Bounded teardown: upload digest-pinned park ROM or AUX reboot  |
+-------------------------------------------------------------------+
                                  |
                                  | FTDI USB / AUX Commands
                                  v
+-------------------------------------------------------------------+
|                      Nintendo 64 Guest Layer                      |
|  benchmarks/n64/crash_recovery.c                                  |
|  - t64_crash_recovery_install() at entry of main()                |
|  - CPU exception handler saves capsule and emits typed debugf log |
|  - RSPQ hook preserves libdragon's dump, then abort() recovers     |
|  - assert and abort hooks emit typed log and poll AUX              |
|  - Bounded 8s AUX polling then sc64aux_reboot()                    |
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
- **Typed crash telemetry:** `t64_exception_handler()` records CPU exceptions as `kind=cpu`. The installed libdragon RSPQ crash callback chains to libdragon's existing queue dump and marks the following `abort()` as `kind=rsp`; the assert callback reports the failed expression and source location as `kind=assert`; other `abort()` calls report `kind=abort`. These records use the USB debug pipe when initialized:
  ```
  CRASH: CPU Exception: type=2, code=9 (Breakpoint), epc=0x8000ea1c, badvaddr=...
  T64BENCH,CRASH,kind=cpu,type=2,code=9,epc=0x8000ea1c,capsule_saved=...
  T64BENCH,CRASH,kind=rsp
  T64BENCH,CRASH,kind=assert,file=main.c,line=42,func=main,expr=...
  T64BENCH,CRASH,kind=abort
  ```
- **Interrupt-disabled path:** `__rsp_crash()` disables interrupts before invoking the RSPQ crash callback. Recovery only uses `debugf`/`fflush` and direct CP0 Count/AUX MMIO polling before `sc64aux_reboot()`; it does not wait for an interrupt-driven service. The physical acceptance runner checks the typed USB record and then confirms that SC64 responds to `identify` after the guest AUX reboot.
- **RSPQ scope:** Automatic `kind=rsp` tagging wraps libdragon's standard `rsp_queue` ucode through its documented `rsp_ucode_t.crash_handler` field. The current libdragon exports the `rsp_queue` object from `rspq.c`, but does not declare it in `rspq.h`; this is an internal-symbol dependency to recheck on a libdragon upgrade. Other low-level custom ucodes still reach the interposed `abort()` recovery, but are tagged `kind=abort` unless their crash handler is similarly wrapped. The benchmark ROMs in this repository use the standard install call; no additional call is needed for the RSPQ path.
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
3. **Bounded Teardown Park:** On exit, exception, watchdog timeout (`hold_timeout`), or OS signals (`SIGINT`, `SIGTERM`), the session uploads the SHA-256-pinned `T64 IDLE (PARKED)` ROM with `sc64deployer -p ftdi://s:0x0403:0x6014:<serial> upload --reboot --no-shadow` when the ROM and pin are available (the libftdi backend uploads it in ~0.05 s; the `serial://` backend took 18.9 s and timed out, measured 2026-10-20). The park ROM sets VI_CTRL.TYPE to 0, stopping scanout and VI RDRAM reads; the previous benchmark remains staged but no longer executes. If the park ROM is missing, its digest does not match, upload fails, or `T64_SC64_TEARDOWN_PARK=0`, teardown logs the failure (backend, elapsed time, rc or timeout, stderr tail) and falls back to the legacy AUX reboot. AUX reboot alone restarts the ROM still staged in SC64 SDRAM; it does not clear cartridge SDRAM. Park upload is bounded to 8 seconds and fallback AUX reboot to 5 seconds, so teardown completes within 13 seconds.
4. **Console Reservations (sharing between batches and turn-based agents):** A batch that re-requests the lock 60 s after each session always won against the owner's manual Sol thread, which makes one-shot attempts (`--wait-lock 0`) between turns (2026-10-20, Sol SOL7 refused twice). Any agent may hold the next window with `python3 scripts/sc64_reserve.py reserve --who <name> --minutes <=60` (`release --who <name>` when done; `status` shows the holder and reservations). While another name's reservation is live, every *waiting* acquirer (`wait_timeout > 0`) defers and reports `Deferring to reservation by ...`; one-shot attempts (`wait_timeout = 0`) and processes started with `T64_SC64_RESERVATION_NAME=<name>` are not deferred. When several reservations are live, the console is first come, first served (owner selector 2026-10-22): a waiting acquirer started with `T64_SC64_RESERVATION_NAME=<its reservation>` yields only to reservations made before its own, so agents (ChatGPT threads included) reserve and wait their turn without asking for a relayed RELEASE; re-reserving moves you to the back. The owner still approves physical resets. Reservations expire on their own, so a forgotten one costs at most 60 minutes. Multi-session batches must use a waiting acquire (`--wait-lock` > 0, long enough to outlast a reservation) and keep >= 60 s between sessions.
5. **Process Reentrancy:** Supports nested sessions within the same process thread hierarchy, tracking depth and executing teardown only upon exit of the outermost session.

### 2.3 Standalone Reset Utility (`scripts/sc64_console_reset.py`)

For manual operator use or automated health probes, `scripts/sc64_console_reset.py` acquires the hardware lock, dispatches an AUX reboot, verifies that the cart firmware has recovered (`identify`), uploads the pinned idle ROM, and exits. Use `--no-park` to retain the AUX-only behavior:

```bash
# Basic reset with recovery verification
python3 scripts/sc64_console_reset.py

# Custom timeouts
python3 scripts/sc64_console_reset.py --wait-timeout 10.0 --timeout 3.0 --retries 5

# Reset and verify without uploading the idle ROM
python3 scripts/sc64_console_reset.py --no-park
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
- `scripts/test_crash_recovery_physical.py`: RSPQ crash and failed-assert recovery acceptance test (the legacy CPU-exception case remains selectable with `--case cpu`).

---

## 4. Operational Checklist for New Benchmarks

When adding a new benchmark or physical test target:
1. **Add Include:** Add `#include "../crash_recovery.h"` in your C entrypoint.
2. **Install Early:** Call `t64_crash_recovery_install();` as the very first statement in `main()`.
3. **Link Object Files:** Ensure your target's `Makefile` compiles and links `$(BUILD_DIR)/crash_recovery.o` and `$(BUILD_DIR)/sc64aux.o`.
4. **Use Session Manager:** Wrap host runner execution in `with sc64_session(...):`.
5. **No Direct Polling:** Never poll AUX or scrape SRAM during timed benchmark execution; listen passively on the USB debug stream for `T64BENCH,SAVE_DMA_COMPLETE,DONE` before reading telemetry.
6. **Mainline Only:** Verify that changes pass `./scripts/check_upstream_main_only.sh`.
7. **Stay software-resettable (hang rules, MEASURED-PHYS 2026-10-20, `docs/research_notes/2026-10-20_hang_recovery_answers_v1.md`):**
   With interrupts on, a host AUX reboot recovers CPU spins, RSP stalls and PI/SP DMA waits in ~50-80 ms, with no owner.
   - Bound every interrupts-disabled span with a CP0 Count deadline. On expiry, re-enable interrupts and call `abort()`
     (bounded AUX poll, then self-reboot). A pending reboot is served only when interrupts return.
   - Give every hardware wait (SP/PI/SI busy, RSP flag, semaphore) a Count deadline, even with interrupts on.
   - Build with the current `sc64aux.c` (f9f8d2a or later). Its CART IRQ handler waits for an in-flight PI DMA (<= 50 ms),
     then resets the PI and re-reads the SC64 ID before reading AUX. Older ROMs lost the reboot during PI DMA streaming
     3 times in 4. Do not mask the CART IRQ; if a loop must, call `sc64aux_poll()` between transfers.
   - State that must survive `sc64aux_reboot()` goes in RDRAM 0x31C-0x35B. IPL3 zeroes RDRAM from 0x400 on warm boots.
   - Still needs the owner: a guest that never re-enables interrupts or polls AUX, a wedge where no code runs, or a hang
     before `t64_crash_recovery_install()`. The SC64 cannot reset the console (its RESET/NMI pins are inputs).
   - Diagnose a stuck guest with `scripts/sc64_aux_control.py reboot --trace`: `CMP X` means SC64 took the write; a
     non-matching `PKT X` means the guest's handler ran but read a wrong value.
