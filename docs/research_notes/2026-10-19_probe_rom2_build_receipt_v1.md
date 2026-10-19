# Probe ROM 2 build receipt — RDRAM / SP DMA / CPU cache under PI

**Date:** 2026-10-19 PDT
**Task:** `20261019-160634-8949`
**Lane:** H — Hardware & Execution
**Scope:** build and functional validation only; no physical N64, SummerCart64, USB, FTDI, or serial operation in this task.

## Frozen protocol and predictions

The case set and predictions below were frozen in `benchmarks/n64/probe_rom2/run_manifest.json` before building or running the ROM. All rate ranges are engineering hypotheses copied from the approved probe plan, not confidence intervals from new data. CP0 tick conversions use the plan’s nominal 46.875 MHz value; physical seconds require the same-console external Count calibration.

- 74 cases × 5 randomized repetitions = 370 measured records; one unrecorded warmup per case.
- PI concurrency uses one 1 MiB ROM→RDRAM DMA to a disjoint destination at LAT/PWD/PGS/RLS = 5/5/15/1. Each transfer is compared byte-for-byte with a preloaded reference, CRC checked, and guard checked.
- PI asset: 1,114,112 B; first 1,048,576 B DMA CRC32 9a65002c, asset SHA-256 732c154f3c2e5bf34ba75bae5ac543192f75eab01025a989bd5836a78284d6e5.
- SP-DMA uses libdragon `rsp_load_data`, DMEM offset 0, RDRAM source modulo 16 of 0 or 8. The API requires source and DMEM addresses 8-byte aligned; both offsets satisfy that contract.
- CPU cache reads use one 16-byte line touch per cold streaming line; the 4 KiB warm case repeats the resident set 64 times. GEMV “warm replay” is an untimed full pass before timing; weights exceed the 8 KiB D-cache, so this is partial recency, not full cache residency.
- PI progress is sampled before and after the measured work. Physical strict mode requires PI progress at both boundaries and completion after the work; functional emulator mode checks payload correctness without treating emulator timing as physical overlap evidence.

### Per-case frozen predictions

| ID | Case | Predicted median [80% interval] | Predicted CP0 Count ticks (interval) | Expected result CRC32 |
|---:|---|---:|---:|---:|
| 0 | `sp_32_mod16_0_solo` | 1.3 [0.5, 3] MB/s | 500–3,000 | `9b23616c` |
| 1 | `sp_32_mod16_0_pi_pwd5` | 1.248 [0.44, 3.06] MB/s | 490–3,410 | `9b23616c` |
| 2 | `sp_32_mod16_8_solo` | 1.3 [0.5, 3] MB/s | 500–3,000 | `eb15e6c5` |
| 3 | `sp_32_mod16_8_pi_pwd5` | 1.248 [0.44, 3.06] MB/s | 490–3,410 | `eb15e6c5` |
| 4 | `sp_64_mod16_0_solo` | 2.5 [1.6, 3.4] MB/s | 882–1,875 | `24e7f7d7` |
| 5 | `sp_64_mod16_0_pi_pwd5` | 2.4 [1.408, 3.468] MB/s | 865–2,131 | `24e7f7d7` |
| 6 | `sp_64_mod16_8_solo` | 2.5 [1.6, 3.4] MB/s | 882–1,875 | `6c3a8ee0` |
| 7 | `sp_64_mod16_8_pi_pwd5` | 2.4 [1.408, 3.468] MB/s | 865–2,131 | `6c3a8ee0` |
| 8 | `sp_128_mod16_0_solo` | 5.2 [3.6, 6.8] MB/s | 882–1,667 | `e4500ef8` |
| 9 | `sp_128_mod16_0_pi_pwd5` | 4.992 [3.168, 6.936] MB/s | 865–1,894 | `e4500ef8` |
| 10 | `sp_128_mod16_8_solo` | 5.2 [3.6, 6.8] MB/s | 882–1,667 | `d2af64fc` |
| 11 | `sp_128_mod16_8_pi_pwd5` | 4.992 [3.168, 6.936] MB/s | 865–1,894 | `d2af64fc` |
| 12 | `sp_256_mod16_0_solo` | 10.4 [7.3, 13.5] MB/s | 888–1,644 | `8cf52601` |
| 13 | `sp_256_mod16_0_pi_pwd5` | 9.984 [6.424, 13.77] MB/s | 871–1,868 | `8cf52601` |
| 14 | `sp_256_mod16_8_solo` | 10.4 [7.3, 13.5] MB/s | 888–1,644 | `98383958` |
| 15 | `sp_256_mod16_8_pi_pwd5` | 9.984 [6.424, 13.77] MB/s | 871–1,868 | `98383958` |
| 16 | `sp_512_mod16_0_solo` | 19.6 [13.7, 25.5] MB/s | 941–1,752 | `21b0256e` |
| 17 | `sp_512_mod16_0_pi_pwd5` | 18.816 [12.056, 26.01] MB/s | 922–1,991 | `21b0256e` |
| 18 | `sp_512_mod16_8_solo` | 19.6 [13.7, 25.5] MB/s | 941–1,752 | `2f483b63` |
| 19 | `sp_512_mod16_8_pi_pwd5` | 18.816 [12.056, 26.01] MB/s | 922–1,991 | `2f483b63` |
| 20 | `sp_1024_mod16_0_solo` | 37 [25.9, 48.1] MB/s | 997–1,854 | `b4bd9147` |
| 21 | `sp_1024_mod16_0_pi_pwd5` | 35.52 [22.792, 49.062] MB/s | 978–2,107 | `b4bd9147` |
| 22 | `sp_1024_mod16_8_solo` | 37 [25.9, 48.1] MB/s | 997–1,854 | `49d5f8ed` |
| 23 | `sp_1024_mod16_8_pi_pwd5` | 35.52 [22.792, 49.062] MB/s | 978–2,107 | `49d5f8ed` |
| 24 | `sp_2048_mod16_0_solo` | 65 [45.5, 84.5] MB/s | 1,136–2,110 | `6c09af3f` |
| 25 | `sp_2048_mod16_0_pi_pwd5` | 62.4 [40.04, 86.19] MB/s | 1,113–2,398 | `6c09af3f` |
| 26 | `sp_2048_mod16_8_solo` | 65 [45.5, 84.5] MB/s | 1,136–2,110 | `42fb2d1a` |
| 27 | `sp_2048_mod16_8_pi_pwd5` | 62.4 [40.04, 86.19] MB/s | 1,113–2,398 | `42fb2d1a` |
| 28 | `sp_4096_mod16_0_solo` | 72 [50, 90] MB/s | 2,133–3,840 | `80368ab1` |
| 29 | `sp_4096_mod16_0_pi_pwd5` | 69.12 [44, 91.8] MB/s | 2,091–4,364 | `80368ab1` |
| 30 | `sp_4096_mod16_8_solo` | 72 [50, 90] MB/s | 2,133–3,840 | `0fbca33f` |
| 31 | `sp_4096_mod16_8_pi_pwd5` | 69.12 [44, 91.8] MB/s | 2,091–4,364 | `0fbca33f` |
| 32 | `cache_4096_warm_4k_solo` | 90 [40, 180] MB/s | 68,266–307,200 | `1d8a7c24` |
| 33 | `cache_4096_warm_4k_pi_pwd5` | 90 [40, 180] MB/s | 68,266–307,200 | `1d8a7c24` |
| 34 | `cache_8192_cold_stream_solo` | 20 [8, 55] MB/s | 6,981–48,000 | `da10ad96` |
| 35 | `cache_8192_cold_stream_pi_pwd5` | 20 [7, 58] MB/s | 6,620–54,858 | `da10ad96` |
| 36 | `cache_16384_cold_stream_solo` | 20 [8, 55] MB/s | 13,963–96,000 | `181bf3dd` |
| 37 | `cache_16384_cold_stream_pi_pwd5` | 20 [7, 58] MB/s | 13,241–109,715 | `181bf3dd` |
| 38 | `cache_32768_cold_stream_solo` | 20 [8, 55] MB/s | 27,927–192,000 | `c597d053` |
| 39 | `cache_32768_cold_stream_pi_pwd5` | 20 [7, 58] MB/s | 26,482–219,429 | `c597d053` |
| 40 | `cache_65536_cold_stream_solo` | 20 [8, 55] MB/s | 55,854–384,000 | `b0bdc1f1` |
| 41 | `cache_65536_cold_stream_pi_pwd5` | 20 [7, 58] MB/s | 52,965–438,858 | `b0bdc1f1` |
| 42 | `gemv_i8_i8_64_warm_replay_solo` | 13 [8, 20] MMAC/s | 76,800–192,000 | `3ccb44cf` |
| 43 | `gemv_i8_i8_64_warm_replay_pi_pwd5` | 13 [8, 20] MMAC/s | 76,800–192,000 | `3ccb44cf` |
| 44 | `gemv_i8_i8_64_cold_weights_solo` | 13 [8, 20] MMAC/s | 76,800–192,000 | `3ccb44cf` |
| 45 | `gemv_i8_i8_64_cold_weights_pi_pwd5` | 13 [8, 20] MMAC/s | 76,800–192,000 | `3ccb44cf` |
| 46 | `gemv_i8_i8_128_warm_replay_solo` | 13 [8, 20] MMAC/s | 153,600–384,000 | `9533e1a8` |
| 47 | `gemv_i8_i8_128_warm_replay_pi_pwd5` | 13 [8, 20] MMAC/s | 153,600–384,000 | `9533e1a8` |
| 48 | `gemv_i8_i8_128_cold_weights_solo` | 13 [8, 20] MMAC/s | 153,600–384,000 | `9533e1a8` |
| 49 | `gemv_i8_i8_128_cold_weights_pi_pwd5` | 13 [8, 20] MMAC/s | 153,600–384,000 | `9533e1a8` |
| 50 | `gemv_i8_i16_64_warm_replay_solo` | 13 [8, 20] MMAC/s | 76,800–192,000 | `92903b60` |
| 51 | `gemv_i8_i16_64_warm_replay_pi_pwd5` | 13 [8, 20] MMAC/s | 76,800–192,000 | `92903b60` |
| 52 | `gemv_i8_i16_64_cold_weights_solo` | 13 [8, 20] MMAC/s | 76,800–192,000 | `92903b60` |
| 53 | `gemv_i8_i16_64_cold_weights_pi_pwd5` | 13 [8, 20] MMAC/s | 76,800–192,000 | `92903b60` |
| 54 | `gemv_i8_i16_128_warm_replay_solo` | 13 [8, 20] MMAC/s | 153,600–384,000 | `2ae666b2` |
| 55 | `gemv_i8_i16_128_warm_replay_pi_pwd5` | 13 [8, 20] MMAC/s | 153,600–384,000 | `2ae666b2` |
| 56 | `gemv_i8_i16_128_cold_weights_solo` | 13 [8, 20] MMAC/s | 153,600–384,000 | `2ae666b2` |
| 57 | `gemv_i8_i16_128_cold_weights_pi_pwd5` | 13 [8, 20] MMAC/s | 153,600–384,000 | `2ae666b2` |
| 58 | `gemv_i4_i8_64_warm_replay_solo` | 9 [5, 15] MMAC/s | 102,400–307,200 | `9038f9a1` |
| 59 | `gemv_i4_i8_64_warm_replay_pi_pwd5` | 9 [5, 15] MMAC/s | 102,400–307,200 | `9038f9a1` |
| 60 | `gemv_i4_i8_64_cold_weights_solo` | 9 [5, 15] MMAC/s | 102,400–307,200 | `9038f9a1` |
| 61 | `gemv_i4_i8_64_cold_weights_pi_pwd5` | 9 [5, 15] MMAC/s | 102,400–307,200 | `9038f9a1` |
| 62 | `gemv_i4_i8_128_warm_replay_solo` | 9 [5, 15] MMAC/s | 204,800–614,400 | `15d116fd` |
| 63 | `gemv_i4_i8_128_warm_replay_pi_pwd5` | 9 [5, 15] MMAC/s | 204,800–614,400 | `15d116fd` |
| 64 | `gemv_i4_i8_128_cold_weights_solo` | 9 [5, 15] MMAC/s | 204,800–614,400 | `15d116fd` |
| 65 | `gemv_i4_i8_128_cold_weights_pi_pwd5` | 9 [5, 15] MMAC/s | 204,800–614,400 | `15d116fd` |
| 66 | `gemv_i4_i16_64_warm_replay_solo` | 9 [5, 15] MMAC/s | 102,400–307,200 | `23a87440` |
| 67 | `gemv_i4_i16_64_warm_replay_pi_pwd5` | 9 [5, 15] MMAC/s | 102,400–307,200 | `23a87440` |
| 68 | `gemv_i4_i16_64_cold_weights_solo` | 9 [5, 15] MMAC/s | 102,400–307,200 | `23a87440` |
| 69 | `gemv_i4_i16_64_cold_weights_pi_pwd5` | 9 [5, 15] MMAC/s | 102,400–307,200 | `23a87440` |
| 70 | `gemv_i4_i16_128_warm_replay_solo` | 9 [5, 15] MMAC/s | 204,800–614,400 | `86de8564` |
| 71 | `gemv_i4_i16_128_warm_replay_pi_pwd5` | 9 [5, 15] MMAC/s | 204,800–614,400 | `86de8564` |
| 72 | `gemv_i4_i16_128_cold_weights_solo` | 9 [5, 15] MMAC/s | 204,800–614,400 | `86de8564` |
| 73 | `gemv_i4_i16_128_cold_weights_pi_pwd5` | 9 [5, 15] MMAC/s | 204,800–614,400 | `86de8564` |

## Evidence classes and source boundaries

- **Documented/API contract:** RSP Programmer’s Guide printed pp. 96–97 documents SP DMA alignment and API behavior; the exact libdragon API is `rsp_load_data` / `rsp_read_data` in preview revision `39d0d6096130836a65710da6730290701d060272` (`/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/preview-39d0d6096130/src/rsp.c`). This establishes software contract, not a physical bus rate.
- **Prior physical observations, separate from this ROM:** the approved plan §1 records rev4 SP DMA issue-to-drain sweeps and existing pairwise PI/SP and CPU/PI results. Those include software queue and completion boundaries and do not establish isolated RDRAM pin bandwidth or triple contention.
- **Prediction:** all new ROM 2 rates and PI interference values are plan §5 hypotheses. This ROM’s Ares or host results cannot promote them to physical measurements.
- **Source notes:** `/Volumes/NVM/n64-research/n64-reference/manuals/rsp/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`; `.../manuals/nintendo/PROGRAMMING_MANUAL_SOURCE_NOTES.md`; `.../manuals/mips/R4300_SPECIFICATION_SOURCE_NOTES.md`; `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/LIBDRAGON_TECHNICAL_INDEX.md`; `/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/SC64_TECHNICAL_INDEX.md`.

## Build and verification

- ROM source: `benchmarks/n64/probe_rom2/main.c`; build: `benchmarks/n64/probe_rom2/build.sh`; strict capture verifier: `benchmarks/n64/probe_rom2/verify_capture.py`; tests: `benchmarks/n64/probe_rom2/test_verify_capture.py`.
- Capture uses the shared T64HW02 SRAM telemetry format (`META,kind=probe_rom2,schema=1`), the repository extractor, then the ROM 2 verifier. The verifier enforces every case/sample, expected CRC, PI payload CRC/completion, and physical overlap flag.
- ROM output: `benchmarks/n64/probe_rom2/build/t64_probe_rom2.z64` (1,327,104 B), SHA-256 `4896c87830eb151613fd0ba4babe7ae5ed216827ddb9e03019cc97908bee8d70`.
- The frozen predictions remain unchanged. Physical residuals belong in the later HIL capture and should be analyzed separately.

## Host/Ares results

**Native build:** completed on the Mac Pro (macOS arm64) with `N64_INST=/Users/tech/.local/share/n64-toolchain benchmarks/n64/probe_rom2/build.sh`. The build linked crash recovery and SC64 AUX support, emitted the 32 KiB SRAM header, and produced the ROM hash above. The only compiler warnings were unused static helpers/state from the shared `hardware_telemetry.c` object.

**Verifier tests:** `/opt/anaconda3/bin/python3 -m pytest -q benchmarks/n64/probe_rom2/test_verify_capture.py` passed (4 tests). The default `/opt/homebrew/opt/python@3.15/bin/python3` lacks `pytest`; the repo's installed Anaconda Python was used from the repository root without `-I`.

**Ares attempt:** Ares v148 launched the ROM, but its log reported `Vulkan Enabled: using paraLLEl-RDP` even with `Video/Driver=None`. The ROM had not emitted its terminal event after about 35 seconds, and its SRAM image still had the `RUN` state marker. Ares was stopped to avoid continuing a Vulkan/GPU workload. This is an incomplete emulator attempt, not a functional pass; no Ares timing or correctness claim is made. No physical console, SC64, USB, FTDI, or serial operation was performed.

## Later HIL run

Use the SC64 serialized HIL lane and its recovery protocol. `sc64_live.py` owns the `sc64_lock.py` lock for each operation. Run the ROM and save telemetry with:

```sh
python3 scripts/sc64_live.py upload benchmarks/n64/probe_rom2/build/t64_probe_rom2.z64 --reboot --label probe-rom2-20261019
python3 scripts/sc64_live.py capture --label probe-rom2-20261019 --output benchmarks/n64/results/physical-sc64/probe-rom2-20261019
python3 benchmarks/n64/probe_rom2/verify_capture.py benchmarks/n64/results/physical-sc64/probe-rom2-20261019/telemetry.txt --mode physical
```

The ROM uses SRAM save type and then waits for AUX reboot; use the owner’s `sc64_session` recovery wrapper for the complete physical session and ensure the final AUX reboot leaves no benchmark staged. The upload/capture commands above are run only by the HIL operator, not by this task.

**Expected ROM time:** approximately 2–4 minutes, including 222 concurrent 1 MiB PI transfers (37 PI cases × 5 samples plus 37 warmups), byte comparisons/CRCs, initialization, and T64HW SRAM save; this is a planning estimate based on prior PWD=5 throughput, not a measured duration. Allow additional time for boot and host capture.

## Risks and limitations

- `rsp_load_data` is synchronous. Its effective service interval includes libdragon’s pre-wait and completion wait; it is not a direct RDRAM bus occupancy measurement.
- 4 KiB warm reads test cache-hit reuse; 8–64 KiB runs are cold/streaming and their intermediate-size predictions are extrapolated from the 64 KiB plan point.
- 64×512 and 128×512 matrices exceed D-cache. Warm replay means partial cache recency; cold-weight mode invalidates the weight range before each timed slice.
- Ares may complete PI immediately or model scheduling differently. Only exact data/CRC/oracle correctness is accepted from Ares; physical overlap requires `overlap_validated=1` from real N64 execution.
- The fixed PI profile is the requested PWD=5 tuple, not evidence that the tuple is safe or fastest across console revisions.
- The 1 MiB PI destination and all measured buffers must remain disjoint; initialization checks this, and each PI transfer validates destination guards.
