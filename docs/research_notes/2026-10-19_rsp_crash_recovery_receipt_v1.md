# RSP crash recovery receipt

**Recorded:** 2026-10-19 18:19 PDT  
**Scope:** Guest recovery implementation and native/host validation only. No console, cart, USB, or serial operation was performed; physical acceptance remains with the SC64 operator.

## Findings and upstream check

The read-only local libdragon source snapshot is `trunk-e356bf3f56f7` (full commit `e356bf3f56f7afbf7e5246329562f145965cfdfc`). `git ls-remote https://github.com/DragonMinded/libdragon.git refs/heads/trunk` resolved to that same commit. The matching local source files show:

- `src/rsp.c:218-220` disables interrupts at entry to `__rsp_crash()`. `src/rsp.c:438-454` invokes the active ucode's `rsp_ucode_t.crash_handler`, writes the remaining backtrace/DMEM dump, renders, then calls `abort()`. This preserves a useful post-dump interception point.
- `include/rsp.h:291-303` documents the per-ucode `crash_handler` callback. There is no global weak RSP-crash hook in this revision.
- `src/rspq/rspq.c:251-254` defines `rsp_queue` with `rspq_crash_handler`; its diagnostic dump is at `src/rspq/rspq.c:392-437`. `rsp_queue` is an exported object in the archive but is not declared in `rspq.h`.
- `src/system.c:77` defines `__assert_func_ptr`; `src/system.c:1471-1475` calls it and then `abort()`. `src/entrypoint.S:45-47` installs libdragon's default assert inspector callback before `main()`. The default `debug_assert_func` enters the non-returning inspector path (`src/debug.c:640-674`), so chaining to it would prevent recovery.
- `src/debug.c:152-155,538-550` routes `debugf`/stderr through the configured USB log writer. libdragon itself emits RSP diagnostics through `debugf` after disabling interrupts (`src/rsp.c:397-418`). The guest recovery path uses that same synchronous output path, direct CP0 Count/AUX MMIO polling, and then `sc64aux_reboot()`; no interrupt-driven wait is added.

Primary sources at the checked revision: [libdragon `rsp.c`](https://github.com/DragonMinded/libdragon/blob/e356bf3f56f7afbf7e5246329562f145965cfdfc/src/rsp.c), [`rsp.h`](https://github.com/DragonMinded/libdragon/blob/e356bf3f56f7afbf7e5246329562f145965cfdfc/include/rsp.h), [`rspq.c`](https://github.com/DragonMinded/libdragon/blob/e356bf3f56f7afbf7e5246329562f145965cfdfc/src/rspq/rspq.c), [`system.c`](https://github.com/DragonMinded/libdragon/blob/e356bf3f56f7afbf7e5246329562f145965cfdfc/src/system.c), and [`entrypoint.S`](https://github.com/DragonMinded/libdragon/blob/e356bf3f56f7afbf7e5246329562f145965cfdfc/src/entrypoint.S). These are source-derived software behaviors, not physical timing claims.

### Rejected approaches

- The CPU exception registration hook cannot catch libdragon's `__rsp_crash()` or a direct `abort()`; the RSP path ends at `abort()` instead of raising a CPU exception.
- Replacing `__rsp_crash()` would skip libdragon's native register, RSPQ, backtrace, and DMEM dump. The implementation keeps that dump and intercepts the final `abort()`.
- Replacing `__assert_func()` directly was unnecessary. The runtime `__assert_func_ptr` hook is already used by libdragon; the recovery callback reports the assertion expression/location and bypasses the non-returning inspector callback.
- The RSPQ callback field is supported, but libdragon has no public setter for its internal `rsp_queue` instance. The implementation weakly references that currently exported symbol and wraps its callback while preserving the original dump. A libdragon upgrade must recheck this internal-symbol dependency. Other custom low-level ucodes still recover through `abort()` but are tagged `kind=abort` unless their own crash callback marks the RSP path.

## Design and behavior

`t64_crash_recovery_install()` remains the only required ROM call and must stay first in `main()`.

- The standard `rsp_queue.crash_handler` wrapper sets an RSP-pending flag and chains to libdragon's original RSPQ dump. After libdragon completes its remaining diagnostics, the interposed `abort()` emits `T64BENCH,CRASH,kind=rsp`, runs the existing bounded 8-second AUX poll, and falls through to `sc64aux_reboot()` on timeout.
- The installed `__assert_func_ptr` callback emits `kind=assert` with file, line, function, and expression, then uses the same bounded poll/reboot path. It replaces the default inspector callback because that callback does not return.
- Other `abort()` calls emit `kind=abort` and use that same recovery path. Existing CPU exception telemetry is now `kind=cpu` and retains its saved capsule fields.
- The physical probe keeps the original CPU exception mode and adds `rsp` and `assert` modes. The RSP probe initializes RSPQ and calls libdragon's documented `rsp_crashf()`, exercising `__rsp_crash()` and its native dump/abort path. This checks the common RSP crash handler path; it does not independently test natural RSP hang detection or `rspq_syncpoint_wait()` timeout behavior. The runner requires the expected typed crash line, the auto-reboot line, and a successful SC64 `identify` after reboot.

## Native build and host validation

Built with the read-only native toolchain at `/Users/tech/.local/share/n64-toolchain`; all build outputs are on NVM:

```text
N64_INST=/Users/tech/.local/share/n64-toolchain make -C benchmarks/n64/crash_test_probe clean all
```

The build produced CPU, RSP, and assert probe ROMs. ELF symbol inspection confirmed the RSP probe links `abort`, `__rsp_crash`, `__assert_func_ptr`, `rsp_queue`, and the recovery hooks. Host checks passed:

- `python3 scripts/test_hardware_telemetry_extractor.py` — 7 tests passed.
- `python3 -m py_compile scripts/test_crash_recovery_physical.py` — passed.
- `python3 scripts/test_crash_recovery_physical.py --help` — passed; no hardware operation was started.

ROM SHA-256 values (via `zhash`):

| ROM | SHA-256 |
|---|---|
| `benchmarks/n64/crash_test_probe/crash_test_probe_rsp.z64` | `c621d7d4aeefe3694cad6a1f95b96556b9526d165cc4d81104d81e488ece83c1` |
| `benchmarks/n64/crash_test_probe/crash_test_probe_assert.z64` | `d88beab5d52c2a3c5f8b22663c31f3e475200a2255dccfd40b938ed282b7c8b1` |
| `benchmarks/n64/crash_test_probe/crash_test_probe_cpu.z64` | `148efd6c83f2bfde0cb468fc87571465acf566473892b4c425e67a3cacdcd587` |

## Physical acceptance

Not run here by instruction. The operator-run command is:

```bash
N64_INST=/Users/tech/.local/share/n64-toolchain make -C benchmarks/n64/crash_test_probe clean all && python3 scripts/test_crash_recovery_physical.py
```

The runner acquires the SC64 session lock itself. Its default cases are RSP and assert; add `--case cpu` to include the existing CPU exception probe (or pass repeated `--case` flags to select exact cases).

## Existing source-level links to `crash_recovery.o`

The following standalone ROM Makefiles link the recovery object: `crash_test_probe`, `e2e_decoder_v1`, `kernels`, `probe_rom1a`, `probe_rom2`, `rdram_probe`, `resident_block_rsp_v2`, `resident_block_v1`, `sd_tail_probe`, `sol5_rope`, `sol5_softmax`, `sol5_swiglu`, and `sol5_vector_ops`. The shared `benchmarks/n64/Makefile` adds it to the common `ROM_TARGET` build, including the optional `engram_microbench` output. `scripts/build_sol5_pipeline_v1.py` and `scripts/build_sol5_stream_ffn_v1.py` also inject it into their generated ROM Makefiles. This is a source-level inventory; it does not assert that any existing prebuilt ROM has been rebuilt with this fix.
