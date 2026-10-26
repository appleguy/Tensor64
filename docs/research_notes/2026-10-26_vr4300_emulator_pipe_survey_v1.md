# VR4300 emulator survey and FFN timing trial

Reviewed 2026-10-26 for the predictor-fitter lane. The trial is EMULATOR evidence only; no physical console, GPU, or WRX80 was used. Emulator timing is not a measurement of N64 hardware.

## Candidates and Pipe fit

| Candidate and source revision | Pipeline, cache, and bus model | License and calibration assessment |
|---|---|---|
| **CEN64**, local corpus pin `e0641c8452a3ae8edcd2bf4e46794bb4eaafc076` (last confirmed as upstream HEAD on 2026-09-30; commit dated 2025-10-26) | Explicit VR4300 instruction-cache, register/decode, execute, data-cache, and writeback stages advanced per pclock; cache misses stall the pipe. This is the closest structural match for a Pipe CPU core. Its PI DMA counter is `bytes_to_copy / 2 + 100` with an “assume ~2 bytes/clock?” comment; the copy is deferred until completion. RI RDRAM accesses are direct memory operations, so the source does not establish realistic shared-bus arbitration or RDRAM contention. No SummerCart64 microSD/cart model. | BSD-3-Clause. The exposed CPU cycle and cache state could be calibrated against physical stage/cache probes, but a calibrated end-to-end Tensor64 predictor is not established. The pinned source has no release history and appears low-activity; inspect upstream again before adopting. Sources: [repository and license](https://github.com/n64dev/cen64), [pinned VR4300 pipeline](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/pipeline.c), [pinned PI controller](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/pi/controller.c), [pinned RI controller](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/ri/controller.c). |
| **Ares v148**, released 2026-05-30; tested installed v148 | N64 CPU JIT/interpreter, modeled I/D cache state, CP0-style instruction cycle accounting, and scheduled device synchronization including PI DMA events. Its CPU loop executes instructions and synchronizes devices; it is not an explicit five-stage, pclock-advancing CPU pipeline. This is well suited to guest control flow, counters, and functional checks. | The ares core uses a permissive ISC-style license; bundled dependencies have separate licenses. Guest counter timing can be compared with a physical stage table, but this trial shows that raw counters are not a calibrated substitute. Sources: [v148 release](https://github.com/ares-emulator/ares/releases/tag/v148), [v148 CPU source](https://github.com/ares-emulator/ares/blob/v148/ares/n64/cpu/cpu.cpp), [v148 license inventory](https://github.com/ares-emulator/ares/blob/v148/LICENSE). |
| **MAME VR4300BE**, upstream `master` sources reviewed 2026-10-26 | N64 driver uses the generic MIPS3/VR4300 core with DRC enabled at 93.75 MHz. The N64 driver comments out its I-cache (16 KiB) and D-cache (8 KiB) size settings; the generic core is not an explicit per-pclock pipeline. Useful for functional comparison and instruction/cycle accounting, but it omits the cache configuration relevant to this experiment. | MAME overall is GPL-2.0-or-later; the N64 driver and generic MIPS3 core declare BSD-3-Clause. Its generic core could be calibrated as an instruction-cost model, but it offers less direct pipeline/cache structure than CEN64. Sources: [N64 driver](https://github.com/mamedev/mame/blob/master/src/mame/nintendo/n64.cpp), [MIPS3 core](https://github.com/mamedev/mame/blob/master/src/devices/cpu/mips/mips3.cpp), [MAME license policy](https://docs.mamedev.org/license.html). |

## Ares FFN stage trial

Built the same `g5l2`, 10-block, real-Engram, fast-PI, 8,192-byte text-pad workload at FFN widths 960, 1152, and 1344 with the held-out runner builder's `--emu` option. Ares v148 ran `p5_steady`; that build runs one emulator-only repetition and records four token traces. I parsed stage intervals from the guest `X5TR` trace and averaged tokens 1–3, matching the physical comparison table. The physical values below are from [the FFN-960 console result](2026-10-25_tick_ffn960_console_result_v1.md).

The ROMs completed with `STATUS,heldout_x5_v6,passed` in Ares. Their SHA-256 digests are 960 `0ec6e44a5cd4b7486e1264ae4e3c3f42dd65b7f09c2909b1ed5f3b8f6f0db9a7`, 1152 `064f0590ea6a19e7d48d148daeaee4473532fa5b172d9caad4804588617545d6`, and 1344 `ab333e5717ff59093632864db93a4206d12ba22b0357e9fb784ce80bc3fb19a9`. ROMs and raw Ares logs remain under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/ares-emu-ffn{960,1152,1344}/g5l2/`.

Stage time in ms per decoded token:

| CPU stage | Physical 960 / 1152 / 1344 | Ares 960 / 1152 / 1344 | Physical width steps 960→1152 / 1152→1344 | Ares width steps 960→1152 / 1152→1344 |
|---|---:|---:|---:|---:|
| GEMV | 345.72 / 392.72 / 441.05 | 343.36 / 387.52 / 437.79 | +47.01 / +48.33 | +44.16 / +50.27 |
| ACT | 52.37 / 63.47 / 75.14 | 64.23 / 79.19 / 91.81 | +11.10 / +11.67 | +14.95 / +12.63 |
| QUANT | 30.66 / 36.24 / 39.98 | 33.97 / 39.25 / 43.42 | +5.58 / +3.73 | +5.28 / +4.17 |
| EPI | 25.50 / 29.00 / 29.30 | 34.92 / 40.38 / 40.41 | +3.50 / +0.30 | +5.46 / +0.03 |
| NORM | 35.79 / 36.93 / 36.81 | 42.32 / 43.73 / 43.15 | +1.14 / -0.12 | +1.41 / -0.58 |

Ares reproduces the general GEMV trend, with width-step error of -2.85 ms and +1.94 ms; its raw GEMV stage values are 2.4–5.2 ms below physical. QUANT width-step errors are -0.30 and +0.44 ms. ACT overstates the two physical width steps by 3.85 and 0.96 ms. EPI overstates the first step by 1.96 ms and misses the nearly flat second step by 0.27 ms. NORM is close on the first step and differs by 0.46 ms on the second. These widths are too few to support a durable calibration curve, and the emulator-only differences are evidence about Ares, not hardware.

## Verdict

**Do not replace Tick with raw Ares timings.** The trial checks that the compiled guest kernels execute and that Ares counters expose a useful width trend, but ACT/EPI offsets and width steps remain material. Ares still serves the repo's functional/control-flow and counter role.

**CEN64 is the best candidate to prototype as Pipe's VR4300 execution core** because it explicitly advances pipeline stages and models cache stalls. Treat that as a scoped experiment: first compare calibrated CPU stage cycles on held-out physical widths; keep PI, RDRAM/RI contention, and SC64 transfer costs in Tick or another separately calibrated device model. CEN64's current PI and RDRAM paths cannot supply those costs. MAME is a lower-priority timing base because its N64 configuration disables both cache-size settings and its CPU core does not expose a five-stage pipeline. No CEN64 or MAME kernel execution trial was run in this pass.
