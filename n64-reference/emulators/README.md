# Emulator Evidence Notes

Emulators are executable secondary documentation. Every claim here must remain labeled as emulator behavior unless independently supported by primary documentation or physical measurements.

## ares

Current N64 source tree explicitly models multiple RDRAM requesters through an `RBusDevice` enum, including:
- VR4300 I-cache
- VR4300 D-cache
- VR4300 uncached
- SP DMA
- PI DMA
- SI DMA
- VI DMA
- AI DMA
- DP DMA / drawing

The event queue includes PI DMA completion events and routes them to PI completion handlers.

Important caveat:
- ares issue #350 says cold RDRAM initialization/calibration is largely skipped and RI state is hardcoded to resemble an initialized machine.
- The issue notes that this resembles a soft-reset state more than cold hardware initialization.
- It points to Mupen64 as partially emulating the RDRAM calibration loop.

Tensor64 use:
- useful for subsystem interaction structure and differential tests;
- do not treat ares boot-time RI/RDRAM state as physical truth.

Relevant source paths to snapshot:
- `ares/n64/n64.hpp`
- `ares/n64/pi/`
- `ares/n64/ri/`
- `ares/n64/rdram/`
- `ares/n64/memory/`
- `ares/n64/cpu/dcache.cpp`
- `ares/n64/rsp/`

## CEN64

CEN64 identifies itself as a cycle-accurate Nintendo 64 emulator and has dedicated top-level directories for:
- `pi/`
- `ri/`
- `rsp/`
- `rdp/`
- `vr4300/`

This makes it a high-priority source snapshot for PI/RI timing logic and comparison against ares.

Tensor64 use:
- compare timing equations and event ordering against ares and physical test ROMs;
- catalog places where CEN64 encodes concrete cycle counts;
- distinguish implementation assumptions from hardware-derived behavior.

## Mupen64plus

The ares RI initialization issue explicitly points to Mupen64plus RDRAM code as partially emulating the calibration loop.

High-value target:
- `src/device/rdram/rdram.c`

Tensor64 use:
- inspect calibration model and source comments;
- trace any cited Rambus/N64 documentation;
- compare resulting initialization values/timing with physical cold boot.

## Rule for corpus use

No emulator behavior becomes a Tensor64 hardware rule without one of:
1. primary hardware documentation,
2. source-code comments tied to primary documentation,
3. reproduced physical-console measurement.
