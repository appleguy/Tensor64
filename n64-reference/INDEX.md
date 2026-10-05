# Tensor64 N64 Reference Corpus

This directory is the durable local-first research index for low-level Nintendo 64 and SummerCart64 work.

## Essential N64 manuals

- Nintendo 64 Programming Manual — authoritative historical programming reference; preserve exact edition/version metadata where available.
- Nintendo 64 Function Reference Manual — API and subsystem reference.
- NEC VR4300 User's Manual — primary CPU/cache/TLB/exceptions reference.
- MIPS III / R4000 architecture material — architectural context for the VR4300.
- RSP and RDP programming references — primary material where possible; community reconstructions must be labeled as such.
- Rambus/RDRAM documentation relevant to N64 — primary vendor material preferred.

Historical Nintendo/SGI SDK mirrors may have unclear redistribution status. Track metadata and URLs without assuming bundling rights.

## CPU / VR4300

Key topics:
- cache behavior and cache maintenance
- exceptions and interrupts
- TLB
- multiply/divide errata
- uncached vs cached aliases
- timing assumptions relevant to asynchronous DMA

Priority source:
- NEC VR4300 User's Manual

## RSP

Collect:
- instruction set and microcode docs
- SP DMA semantics
- synchronization/status behavior
- modern assemblers and libdragon RSP tooling
- hardware validation ROMs and performance tests

Tensor64 relevance:
- overlap of RSP execution and PI DMA
- RSP DMA contention with PI/RDRAM traffic
- tile scheduling and model weight staging

## RDP

Collect:
- command processor docs
- DP register behavior
- command FIFO behavior
- modern RDP libraries and emulator implementations

## RDRAM / RI

Collect:
- RI registers and initialization
- RDRAM timing/refresh/configuration
- bank/row organization evidence
- physical latency/bandwidth experiments
- emulator timing models, clearly labeled secondary

Tensor64 priorities:
- CPU/RSP/PI contention
- programmable RI timing
- row/bank locality
- revision-dependent behavior

## PI / cartridge bus

Collect:
- PI register semantics
- DOM1/DOM2 timing registers
- DMA completion behavior
- alignment/page/boundary restrictions
- cartridge electrical/timing expectations
- physical throughput measurements

Tensor64 priorities:
- sustained streaming throughput
- issue-to-completion timing
- safe aggressive LAT/PWD/PGS/RLS sweeps
- overlap with CPU/RSP work

## DMA / cache coherency

Collect exact rules and test cases for:
- CPU cache invalidate/writeback around PI DMA
- SP DMA interaction
- odd alignment/lengths
- completion interrupts
- memory ordering

## Boot / IPL / CIC

Collect:
- PIF/IPL/CIC docs and reverse engineering
- cold boot vs reset behavior
- direct boot differences
- state preserved across NMI/reset paths

## Modern development frameworks

### libdragon
Primary preservation target:
- source
- docs
- examples
- RSP/RDP APIs
- DMA/cache APIs
- debugging
- flashcart support
- build/toolchain containerization

Observed late `preview` baseline from research:
`39d0d6096130836a65710da6730290701d060272` (2026-09-14)

### n64brew
Preserve low-level wiki pages and references where licensing permits. Treat as community reverse engineering unless the page directly reproduces/links primary material.

### Tools
Track modern GCC/binutils/newlib, assemblers, ROM builders, debugger integrations, flashcart libraries, CI/Docker/Nix environments, asset/streaming libraries, and hardware test ROMs.

## Debugging / profiling

Priority topics:
- serial/USB debug
- crash state persistence
- automatic reboot/relaunch
- exception handlers
- profiler timestamp sources
- low-perturbation debug channels
- hardware-vs-emulator differential tests

## Hardware test ROMs

Prefer small, deterministic ROMs that isolate:
- PI timing
- RDRAM/RI timing
- SP DMA
- CPU cache behavior
- interrupts
- reset semantics
- long-running stability

## Flashcarts

### SummerCart64
See [flashcarts/sc64/SC64_TECHNICAL_INDEX.md](flashcarts/sc64/SC64_TECHNICAL_INDEX.md).

### Comparative carts
Preserve technically useful evidence for:
- Brutzelkarte
- 64drive / HW2
- EverDrive 64
- open RP2040/Pico-style carts
- other FPGA development cartridges

The goal is implementation evidence, not consumer comparison.

## SummerCart64 architecture

Highest-value source files:
- `fw/rtl/n64/n64_pi.sv`
- `fw/rtl/n64/n64_pi_fifo.sv`
- `fw/rtl/memory/memory_arbiter.sv`
- `fw/rtl/memory/memory_sdram.sv`
- official memory-map/config/command docs

Key source-derived facts from the first research pass:
- 64 MiB SDRAM-backed ROM
- 2 KiB SDRAM active-row extent
- 100 MHz SDRAM, CAS 2, burst length 1
- four-word 16-bit PI FIFOs
- N64-priority SDRAM arbitration with USB/SD/config gating during active PI SDRAM transactions
- 64 KiB address-decode crossing caveat
- writable ROM SDRAM option
- AUX low-volume debug channel

## SummerCart64 firmware

Preserve:
- exact source revisions
- bootloader
- release firmware binaries
- firmware update tooling
- changelogs and release notes

Known release baseline from first pass:
- v2.20.2, 2024-11-18

## SummerCart64 FPGA / gateware

Index exact modules for:
- PI decode/state machine
- PI FIFOs
- SDRAM controller
- arbiter
- USB DMA
- SD DMA
- reset/NMI paths
- register/config interfaces

## SummerCart64 host protocol

Preserve:
- USB packet formats
- commands
- deployer behavior
- host libraries
- reset/relaunch semantics
- ROM upload/shadowing
- save handling

## SummerCart64 debugging

Priority:
- AUX channel behavior
- host console forwarding
- low-volume signaling
- crash recovery
- remote reset/relaunch
- benchmark perturbation

## SummerCart64 performance

Priority physical experiments:
- PI throughput vs LAT/PWD/PGS/RLS
- DMA length scaling
- 2 KiB row-boundary crossing
- sequential vs random access
- USB attached/idle/active
- SD DMA interference
- save-writeback interference
- flash-backed vs SDRAM-backed ROM regions

## SummerCart64 reset / recovery

Still unresolved:
- exact host-triggered reset semantics
- N64 reset vs cartridge reset
- state retained across NMI/reset
- unattended relaunch after crash/hang
- watchdog possibilities

## Emulator implementations

Collect subsystem-specific source, not just repository links:
- ares
- CEN64
- simple64 / mupen64plus where useful
- Project64 where useful
- parallel-n64 / ParaLLEl

Label each behavior as timing-modeled, approximate, or functional-only.

## Physical performance studies

This remains a major collection gap. Prioritize real-hardware:
- PI throughput
- RDRAM latency/bandwidth
- SP DMA
- cache
- timing-register sweeps
- PCB/silicon revision comparisons
- PAL/NTSC differences
- logic-analyzer captures

## Research artifacts

- [Deep Research dossier](../docs/N64_SC64_ARCHIVAL_RESEARCH_REPORT_2026-10-04.md)
- [Tensor64-relevant findings](TENSOR64_RELEVANT_FINDINGS.md)
- [Coverage](COVERAGE.md)
- [Unanswered questions](UNANSWERED_QUESTIONS.md)
- [Structured source manifest](SOURCES.json)
