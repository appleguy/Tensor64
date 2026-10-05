# Tensor64 N64 / SummerCart64 Archival Research Dossier

Retrieved: 2026-10-05
Purpose: archival research baseline for the Tensor64 N64/SC64 reference corpus.

## Executive result

SummerCart64 is unusually well suited to Tensor64-style physical-console experimentation because its cartridge implementation is source-visible through the PI interface, SDRAM controller, arbitration logic, firmware command protocol, boot behavior, and host tooling.

The most important Tensor64-specific findings from this pass are:

1. **SC64 SDRAM has a genuine 2 KiB locality boundary.** The SDRAM controller uses `mem_bus.address[25:11]` as active bank+row identity and `address[10:1]` as column. With a 16-bit data path, that is 1024 words = 2048 bytes per active row. Same-row requests can avoid a fresh activation; row changes force precharge/reactivation.
2. **The SDRAM controller runs at 100 MHz, CAS latency 2, burst length 1.** Source constants include T_RCD=15 ns, T_RP=15 ns, T_RC=60 ns, T_RAS=37 ns, refresh interval 7.8125 us.
3. **N64 PI traffic has explicit priority/protection from config/USB/SD SDRAM traffic.** The arbiter considers N64, config, USB DMA, SD DMA in that priority order, and non-N64 SDRAM clients are gated while `pi_sdram_active` is asserted.
4. **`pi_sdram_active` spans the PI transaction.** In `n64_pi.sv`, it is asserted when the address phase selects SDRAM-backed ROM/save space and cleared on PI reset or end-of-operation.
5. **The PI front end uses four-entry 16-bit FIFOs.** `n64_pi_fifo.sv` stores four 16-bit words: only 8 bytes of buffering in each direction.
6. **SC64 exposes 64 MiB SDRAM-backed ROM plus 14 MiB usable extended flash ROM.** The final 128 KiB of SDRAM can also back save emulation unless ROM shadowing changes the arrangement.
7. **The PI decoder has a 64 KiB-boundary caveat.** Device/bus selection is based on the upper 16 bits of the starting address, so a transaction crossing a 64 KiB decode boundary can unexpectedly reach another region. The project documentation relates this to configurable PI page-size behavior.

These facts make 2 KiB alignment, PI transaction size, PI page configuration, DMA length, and host-traffic state first-class benchmark variables for Tensor64.

## Priority acquisition set

- **SummerCart64 official repository** — primary implementation source for FPGA PI logic, SDRAM, USB/SD DMA, firmware, bootloader, host utility, and hardware.
- **SummerCart64 docs and releases** — primary project documentation and historical release artifacts.
- **libdragon** — primary modern N64 SDK/toolchain with DMA/cache APIs, RSP/RDP support, debugging, filesystems, and cartridge integration.
- **command-tab/awesome-n64-development** — high-value curated discovery graph.
- **N64brew Wiki** — community reverse-engineering knowledge and pointers to primary docs.
- **Ultra64 / historical SDK mirrors** — historically important Nintendo manuals and SDK docs; redistribution status must be checked item by item.
- **NEC VR4300 User's Manual** — primary CPU-vendor documentation.
- **CEN64 and ares** — executable secondary references for timing and low-level subsystem behavior.
- **Brutzelkarte / 64drive / EverDrive-related developer sources** — comparative cartridge implementations and compatibility evidence.

## Original Nintendo / SGI material to preserve or index

At minimum:

- Nintendo 64 Programming Manual
- Nintendo 64 Function Reference Manual
- N64 SDK / libultra documentation and headers
- NuSystem documentation
- N64 Audio Development Guide
- SGI/Nintendo RCP and hardware material
- NEC VR4300 User's Manual
- MIPS R4000 / MIPS III architecture documentation
- RSP instruction and microcode documentation
- RDP command documentation
- RDRAM vendor documentation relevant to N64
- Nintendo controller/Joybus material
- PIF / IPL / CIC boot material

Where redistribution status is unclear, preserve provenance and metadata without assuming permission.

## SummerCart64 implementation baseline

Authoritative source baseline inspected:

- Repository: `Polprzewodnikowy/SummerCart64`
- Commit: `a1e7996d2cbece686820a5c785029c68514f17b0`
- Date: 2025-05-09
- Message: `[SC64][FW][SW] Cleanup and shrink CIC code`

The official repository contains both firmware/RTL and a hardware source tree under `hw/`.

### Memory hierarchy and PI map

Internal SC64 memory includes:

- 64 MiB SDRAM at internal `0x0000_0000`
- 16 MiB flash at internal `0x0400_0000`
- 8 KiB BlockRAM buffer at internal `0x0500_0000`
- EEPROM region
- 64DD/MCU buffer
- FlashRAM buffer

Significant N64-visible regions:

- `0x1000_0000` + up to 64 MiB -> SDRAM-backed ROM
- `0x1400_0000` + 14 MiB -> extended flash ROM
- `0x0800_0000` -> save emulation region using last 128 KiB SDRAM in relevant modes
- `0x1FFE_0000` -> 8 KiB BlockRAM exchange area
- `0x1FFF_0000` -> SC64 registers

`ROM_WRITE_ENABLE` allows normal ROM-backed SDRAM to become writable from the N64 side, which may enable mutable cartridge-resident staging schemes.

### SDRAM locality and arbitration

The critical address formation in `memory_sdram.sv` is effectively:

```
active bank+row <- mem_bus.address[25:11]
column          <- mem_bus.address[10:1]
```

With a 16-bit SDRAM datapath, this yields a 2 KiB active-row extent.

The arbiter priority is:

```
N64
config/control
USB DMA
SD DMA
```

Config/USB/SD requests are gated off while the N64 PI path reports SDRAM active. This does not prove zero host-side benchmark perturbation, but it strongly suggests that bulk USB/SD cannot arbitrarily steal SDRAM cycles in the middle of an active N64 PI SDRAM transaction.

### PI FIFO and transaction behavior

`n64_pi.sv` handles synchronized N64 reset/NMI/ALE/read/write signals, address decode, memory/register selection, and PI activity flags.

`n64_pi_fifo.sv` contains a four-word, 16-bit FIFO. That is only 8 bytes of buffering, making row transitions, refresh events, and service latency potentially visible at fine granularity.

The implementation also exposes useful internal debug/state information around address, transfer counts, and FIFO conditions. This creates an opportunity to distinguish:

- N64 DMA completion latency
- SC64 FIFO starvation
- SC64 SDRAM row transition/refresh
- CPU cache/coherency overhead

rather than reducing all effects to a single "PI bandwidth" number.

### Configuration, boot, reset, and debug

SC64 exposes registers at `0x1FFF_0000`, including SCR, DATA0, DATA1, IDENTIFIER, KEY, IRQ, and AUX. The documented identifier is `SCv2`.

The command set covers configuration, firmware version, USB read/write/status, SD operations, disk mapping, save writeback status, flash operations, and diagnostics.

The AUX register is a simple low-volume 32-bit N64<->PC USB ping-pong channel with optional interrupt notification. For timing-sensitive Tensor64 experiments, it is a promising mechanism for sparse start/end/crash tokens, with detailed logs collected outside measured intervals.

SC64 also supports multiple boot modes, including direct-ROM modes that bypass its N64 bootloader. Those modes are strong candidates for controlled benchmarking, but the exact resulting N64 hardware initialization state still needs physical validation.

### Firmware and release preservation

The latest published GitHub release found in the pass was **v2.20.2**, published 2024-11-18, with Linux/macOS/Windows deployers, an extras archive, and `sc64-firmware-v2.20.2.bin`.

Repository source later advanced beyond that release, so release binaries and repository head should be preserved as separate historical objects.

The project advertises approximately 23.8 MiB/s peak SD and USB I/O. That is not equivalent to N64-visible PI throughput and must not be used as such.

## Tensor64 engineering implications

### Weight streaming

Treat SC64-backed model storage as a two-level locality problem:

1. N64 PI transaction and page behavior
2. 2 KiB SDRAM-row locality inside the cartridge

At minimum benchmark:

- sequential blocks entirely within one 2 KiB row
- blocks crossing one 2 KiB row boundary
- same total bytes spread across many rows
- pseudo-random blocks with identical DMA sizes

If row-local layouts materially outperform row-crossing/random layouts on physical hardware, Tensor64's model storage format should pack hot weight groups and RSP tiles accordingly.

### DMA/compute overlap

SC64 itself does not imply that CPU/RSP compute must stop while PI reads are outstanding. Remaining constraints are N64-side:

- PI/RDRAM arbitration
- SP DMA interaction
- CPU RDRAM access
- RSP execution
- cache coherency
- interrupt/completion semantics

Those require primary N64 documentation plus physical timing ROMs.

### Benchmark contamination matrix

Measure separately:

- USB disconnected after launch
- USB attached but idle
- AUX-only one-word signaling before/after interval
- active USB log streaming
- SD idle
- queued/concurrent SD operations between PI transactions
- save-writeback pending/active

The source-backed reason is that USB DMA and SD DMA are explicit SDRAM clients, even though they are gated during active PI SDRAM transactions.

### Crash persistence and unattended recovery

A promising recovery architecture is:

```
measured code
  -> writes progress/crash record to reserved RDRAM
  -> optionally mirrors compact record to writable SC64 SDRAM
exception handler
  -> emits one AUX status word
host
  -> retrieves detailed state outside measured interval
  -> relaunches/resets through a proven host control path
```

The unresolved part is exact host-driven reset/relaunch semantics and which hardware state survives each path.

## Modern development and emulator evidence

### libdragon

Libdragon is a top-priority preservation target. It provides a modern GCC/Newlib toolchain, low-level hardware support, RSP/RDP APIs, filesystems, compression, debugging, and development-cartridge support.

The repository was observed archived on GitHub as of 2026-10-01. A late `preview` commit observed during the pass was:

- `39d0d6096130836a65710da6730290701d060272`
- 2026-09-14
- `toolchain: apply the VR4300 mulmul fix using the gcc specs`

The late tree should be frozen with docs/examples because preservation urgency has increased.

### Emulators

Treat emulators as executable secondary documentation. Extract and index subsystem-specific files for:

- PI DMA
- RI/RDRAM
- MI interrupts
- SP DMA
- RSP status/DMA
- CPU cache behavior
- exception handling
- DP/RDP command interface
- boot/PIF/CIC assumptions

Each entry should state whether behavior is cycle/timing modeled, approximate, or functional-only. Emulator behavior must not be promoted to hardware fact without independent support.

### Comparative flashcarts

High-value comparators include SummerCart64, Brutzelkarte, 64drive, EverDrive 64, El Barato 64, and RP2040/Pico-style open cartridge projects.

Brutzelkarte is especially useful because its FPGA implementation provides another open N64 cartridge interface design. 64drive is useful historically for developer USB/reset behavior. EverDrive evidence is most useful through exposed developer APIs, compatibility behavior, and host-library support when HDL is unavailable.

## Highest-value unanswered questions

1. What sustained N64-visible MiB/s does SC64 deliver under practical PI LAT/PWD/PGS/RLS settings?
2. How does throughput scale with DMA length?
3. Is the 2 KiB SDRAM row boundary measurably visible from N64 software?
4. How large is the row-crossing penalty?
5. Does deliberate bank interleaving help, or does global precharge policy erase that advantage?
6. What is the real interaction among PI DMA, SP DMA, CPU RDRAM access, and RSP execution?
7. What cache-maintenance sequence is minimally correct for asynchronous PI DMA, and what does it cost?
8. Which odd address/length/cache-line/page-boundary cases alter timing or correctness?
9. Does attached-but-idle USB measurably alter timing?
10. Does AUX-only traffic avoid meaningful benchmark perturbation?
11. When a queued USB/SD DMA is waiting, how quickly does it consume the first PI transaction gap?
12. Which host/deployer operation can reliably relaunch a ROM after an exception or infinite loop without physical power cycling?
13. Which SC64 configuration fields survive NMI, N64 reset, USB-powered console-off states, and FPGA reset?
14. Which SC64 PCB/FPGA/SDRAM revisions exist and are their timings identical?
15. Do N64 motherboard/RDRAM revisions materially alter PI/RDRAM contention or long-running thermal behavior?
16. Which PAL/NTSC clock differences matter to CPU/RSP/PI benchmark normalization?

## Coverage assessment

- SC64 memory architecture: **very strong**
- SC64 PI behavior: **strong**, physical timing still needed
- SC64 SDRAM locality: **very strong**
- SC64 command/config protocol: **strong**
- SC64 releases: **strong metadata**, binaries not yet locally hashed
- SC64 hardware files: **moderate**, schematic/BOM extraction incomplete
- SC64 issues/discussions/history: **weak**
- Original Nintendo manuals: **moderate discovery**, preservation incomplete
- VR4300 documentation: **moderate**
- RSP/RDP primary material: **moderate-to-weak**
- libdragon: **strong discovery**, file-level extraction incomplete
- Other toolchains: **moderate**
- CEN64/ares internals: **weak file-level extraction**
- Comparative flashcarts: **moderate discovery**
- Physical PI/RDRAM benchmarks: **major gap**
- Logic-analyzer/electrical evidence: **major gap**
- N64 revision-dependent timing: **major gap**

## Source URLs explicitly identified in this pass

- https://github.com/Polprzewodnikowy/SummerCart64
- https://summercart64.dev/
- https://github.com/DragonMinded/libdragon
- https://n64brew.dev/wiki/VR4300

The repository-local corpus should preserve stronger source-level links at exact revisions as those files are acquired.
