# Probe ROM 2 build receipt v3 — PI source-window CRC

**Date:** 2026-10-19 PDT  
**Task:** `20261019-165703-c5b4`  
**Scope:** Correct the PI reference CRC for the final linked ROM layout, rebuild and run host checks. No console, SC64, USB, FTDI, or serial access in this task.

## Physical evidence and diagnosis

The operator's v2 physical run (`probe-rom2-v2-20261019`, ROM SHA `f6dcf1b0…`) completed DFS initialization and the 1 MiB reference `dma_read` without hanging, then reported `PI_REFERENCE_CRC=f25128b8` against the stale `PI_EXPECTED_CRC=9a65002c`. The byte window was correct. The manifest had CRCed `asset[0:1 MiB]`, while `setup_pi_source()` advances the ROM source to the next 64 KiB boundary and reads `asset[source_offset:source_offset+1 MiB]`.

For the reported linked asset base `0x10031bc0`, the aligned offset is `0xe440`, and that window CRC is `f25128b8`. This reconciles the physical log with the deterministic payload; the earlier CRC was layout-dependent and described the wrong window.

## Fix

The build now performs two native builds. It locates the PI asset in the first linked z64, derives the aligned window CRC, rebuilds with that CRC compiled into `PI_EXPECTED_CRC`, and asserts that the second linked ROM kept the same asset base, source offset, and CRC. Manifest generation uses the final linked asset window, and the physical runner pins the rebuilt ROM SHA. The strict capture verifier continues to compare every PI-overlap record's `pi_crc32` against `pi_stream.expected_dma_crc32`.

Host coverage reproduces the physical case exactly: base `0x10031bc0` -> source offset `0xe440` -> CRC `f25128b8`, and rejects a capture with a mismatched PI CRC.

## Frozen manifest diff

Only the PI expected DMA CRC and rebuilt ROM identity changed; all per-case `expected_result_crc32` values and prediction/timing fields are byte-for-byte unchanged from the pre-fix manifest.

```diff
   "asset_sha256": "732c154f3c2e5bf34ba75bae5ac543192f75eab01025a989bd5836a78284d6e5",
-  "expected_dma_crc32": "9a65002c",
+  "expected_dma_crc32": "f25128b8",
@@
-  "sha256": "f6dcf1b0730efac0541b838da0fe5cba2ed36b4d16c538b2d453c1c811af23ee"
+  "sha256": "9ac639d1652b1645ac71445781f44f6c48823bbfbd0906952088c2c5c32c5dfa"
```

## Build and checks

- Native build: `N64_INST=/Users/tech/.local/share/n64-toolchain benchmarks/n64/probe_rom2/build.sh` completed.
- Layout in both passes: asset base `0x10031bc0`, aligned source offset `0xe440`, CRC `f25128b8`; second-pass layout assertion passed.
- Final ROM: `benchmarks/n64/probe_rom2/build/t64_probe_rom2.z64`, 1,327,104 bytes; SHA-256 `9ac639d1652b1645ac71445781f44f6c48823bbfbd0906952088c2c5c32c5dfa`.
- `/opt/anaconda3/bin/python3 -m pytest -q benchmarks/n64/probe_rom2/test_verify_capture.py`: **6 passed**.
- Shared `hardware_telemetry.c` emitted its existing unused helper/state warnings during the native build.
- This build has not been run on physical hardware. The operator's v2 run establishes that the hang was resolved for that image; the corrected CRC image still needs the operator's HIL run.
