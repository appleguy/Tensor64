# SC64 park ROM and teardown receipt

**Completed:** 2026-10-20 15:27 PDT  
**Evidence class:** host build and mocked host tests only; no SC64/N64 operation was performed.

## Result

Added a minimal `T64 IDLE (PARKED)` ROM. `main()` installs crash recovery first, initializes AUX, writes zero to VI_CTRL at uncached address `0xA4400000` (`VI_CTRL.TYPE = 0`), then polls AUX every 10 ms. It does not initialize the display, draw a frame, display text, use RSP or issue PI DMA. This leaves the console with VI scanout disabled so a future session starts without inheriting the prior ROM's framebuffer activity.

The register choice is source-derived: pinned libdragon trunk `e356bf3f56f7afbf7e5246329562f145965cfdfc`, `src/vi.h` defines `VI_REGISTERS_ADDR` as `0xA4400000`, `VI_CTRL` as register 0, and `VI_CTRL_TYPE_BLANK` as `0b00` (source record `libdragon-trunk-e356bf3`). Pinned N64brew Neon64 v2 `master@a0d110fe473f8d2a18741658a2b9fddc03259fa9`, `src/vi.asm:12-21`, accesses `VI_STATUS` at the VI base (record `neon64v2-master-a0d110f-file-src-vi-asm`). These source references establish register mapping and blank-mode definitions; physical VI behavior remains for console acceptance.

## Artifact

- Versioned ROM: `/Volumes/NVM/Tensor64-Private/working/sc64_park/v1/t64_sc64_park.z64`
- Stable teardown ROM: `/Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64`
- Pin: `/Volumes/NVM/Tensor64-Private/working/sc64_park/current.sha256`
- Manifest: `/Volumes/NVM/Tensor64-Private/working/sc64_park/v1/manifest.json`
- ROM SHA-256 (`zhash`): `019da4e581576f015b20bd5c41310fc56139408de3c1bc24b2798972126efd97`
- Header title verified from ROM bytes: `T64 IDLE (PARKED)`

The build script refuses an existing versioned output directory, hashes source inputs and toolchain files into the manifest, and publishes the stable ROM and digest. The private ROM was built locally; it was not uploaded.

## Teardown behavior

With a matching ROM and pin, teardown invokes:

```text
/Volumes/NVM/AI Coding Projects/Tensor64/dist/summercart64_payload/host-tools/sc64deployer -p serial://<session.port> upload --reboot --no-shadow /Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64
```

The deployer command is bounded to 8 seconds. Missing/mismatched ROM or upload failure/timeout falls back to AUX reboot, bounded to 5 seconds (the AUX CLI's 3-second timeout plus a 2-second subprocess allowance). The combined worst-case teardown bound is 13 seconds. `T64_SC64_TEARDOWN_PARK=0` keeps the AUX-only teardown path. Callers using `teardown_reboot=False` still manage reboot themselves. `sc64_console_reset.py` parks after reboot and successful identify unless `--no-park` or the environment opt-out is set.

## Verification

- `python3 scripts/build_sc64_park_rom.py`: succeeded; ROM linked at 100,504 text + 22,708 data + 2,092 BSS; `zhash` reported the digest above.
- `python3 scripts/test_sc64_lock.py`: **11 tests passed** (4.41 s), covering matching pin, missing ROM/pin, digest mismatch, deployer error/timeout, environment opt-out, and `teardown_reboot=False`, plus existing lock tests. The deployer is mocked in tests.
- `python3 -m py_compile scripts/sc64_lock.py scripts/sc64_console_reset.py scripts/build_sc64_park_rom.py scripts/test_sc64_lock.py`: passed.
- Requested `python3 -m pytest scripts/test_sc64_lock.py` could not start because this Python environment has no `pytest` module. The same host test file passed through its `unittest` runner above.
- `git diff --check` on the changed source/docs: passed.

## Console acceptance for t64-codesign

After reviewing the ROM and code, run three sessions using an existing ROM, each followed by session teardown. Confirm the park ROM boots after each, VI output is blank with scanout off, and a subsequent session uploads successfully. Then run `python3 scripts/sc64_console_reset.py` and confirm it also leaves the park ROM active. This acceptance remains pending because this task explicitly excluded console access.

## Repository files changed

- `AGENTS.md`
- `benchmarks/n64/sc64_park/main.c`
- `benchmarks/n64/sc64_park/Makefile`
- `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`
- `docs/research_notes/2026-10-20_sc64_park_rom_receipt_v1.md`
- `scripts/build_sc64_park_rom.py`
- `scripts/sc64_console_reset.py`
- `scripts/sc64_lock.py`
- `scripts/test_sc64_lock.py`
