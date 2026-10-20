# Probe ROM 2 build receipt v2 — PI timing hang diagnosis

**Date:** 2026-10-19 PDT
**Task:** `20261019-165703-c5b4`
**Lane:** H — Hardware & Execution
**Scope:** source diagnosis, rebuild and emulator attempt only. No physical N64, SC64, USB, FTDI, or serial access.

## Hang fix v2

The ROM 2 startup sequence applied experimental PI DOM1 timing 5/5/15/1 before `dfs_init` and the 1 MiB reference `dma_read`. That left bootstrap ROM reads exposed to the same timing under test. In the accepted SOL5 path, `dfs_init` and the initial core `dma_read` precede the 5/5/15/1 write (`benchmarks/n64/sol5_stream_ffn/main.c:186,193`). libdragon `dma_read` calls `dma_wait`, which loops until PI is idle without a timeout (`/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/src/dma.c:212-223`).

Fix: keep boot DOM1 settings throughout ROM/DFS setup and the reference DMA. `pi_raw_start` now saves DOM1 and applies 5/5/15/1 only immediately before each measured PI transaction; `run_case` restores the saved value after completion/abort. Added USB `debugf` markers at initialization phases, reference-DMA begin/end, warmup begin/end, and each sample begin/end. The previous physical receipt records only runner `RUN` followed by timeout, so this source-path diagnosis is not yet a physical causal confirmation; the new markers are intended to localize any remaining failure during the operator's next HIL run.

## Build and checks

- Built with `N64_INST=/Users/tech/.local/share/n64-toolchain benchmarks/n64/probe_rom2/build.sh`.
- ROM: `benchmarks/n64/probe_rom2/build/t64_probe_rom2.z64`, 1,327,104 bytes; SHA-256 `f6dcf1b0730efac0541b838da0fe5cba2ed36b4d16c538b2d453c1c811af23ee` (`zhash`).
- `scripts/run_probe_rom2_physical.py` pins that exact ROM hash.
- Compared `run_manifest.json` against the pre-change snapshot at `/Volumes/NVM/AI Agent Runtime/state/zd/20261019-165703-c5b4/run_manifest.before.json`: all content except the rebuilt ROM SHA/size entry is equal, including the frozen predictions and cases.
- `/opt/anaconda3/bin/python3 -m pytest -q benchmarks/n64/probe_rom2/test_verify_capture.py`: **4 passed**.
- Build warnings are pre-existing unused helpers/state in shared `hardware_telemetry.c`.

## Ares result and limits

Ares v148 was run for 90 seconds with `Audio/Driver=None`, `Video/Driver=None`, and Expansion Pak enabled. It did not exit or expose a terminal event; after termination, its configured save directory contained no SRAM image. The log contains only macOS Cocoa Natural Language service errors. Ares' checked source snapshot (`/Volumes/NVM/n64-research/n64-reference/emulators/ares/source/ares-a776c509bdec`) has no ISViewer implementation; libdragon `debug_init_emulog()` only enables `debugf` logging after ISViewer magic-register readback succeeds (`src/debug.c:95-120,580-586`). Thus this Ares run is **not** a functional pass and provides no guest-phase evidence. No claim about physical timing or overlap is made.

The original frozen protocol/prediction table and prior build evidence are in [receipt v1](2026-10-19_probe_rom2_build_receipt_v1.md). The next physical run is still required to confirm the hang is resolved and validate the fixed timing scope.
