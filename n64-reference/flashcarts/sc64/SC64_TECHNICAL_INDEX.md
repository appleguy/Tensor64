# SummerCart64 Technical Index for Tensor64

Primary repository: https://github.com/Polprzewodnikowy/SummerCart64

Baseline inspected by the 2026-10-04 research pass:
`a1e7996d2cbece686820a5c785029c68514f17b0`

## Hardware architecture

Official repository includes hardware source under `hw/`. A future corpus pass should preserve PCB revisions, schematics, BOMs, FPGA/MCU part revisions, SDRAM part numbers, clocks, and revision deltas.

## Memory hierarchy

Documented internal regions include:
- 64 MiB SDRAM
- 16 MiB flash
- 8 KiB BlockRAM
- EEPROM area
- 64DD/MCU buffer
- FlashRAM buffer

Important N64-visible regions:
- `0x1000_0000`: SDRAM-backed ROM
- `0x1400_0000`: extended flash ROM region
- `0x0800_0000`: save emulation region in applicable modes
- `0x1FFE_0000`: 8 KiB BlockRAM
- `0x1FFF_0000`: SC64 registers

## FPGA architecture

### PI interface
Strongest source: `fw/rtl/n64/n64_pi.sv`

Inspect symbols/behavior around:
- ALEH/ALEL decode
- `mem_offset`
- `pi_sdram_active`
- `pi_flash_active`
- read/write transfer counters
- FIFO empty/full/debug conditions
- transaction end/reset logic

### PI FIFOs
Strongest source: `fw/rtl/n64/n64_pi_fifo.sv`

Source-derived behavior:
- `fifo_mem[0:3]`
- four 16-bit entries
- 8 bytes of buffering per FIFO

Tensor64 implication: cartridge buffering is tiny enough that internal service latency may remain observable.

## SDRAM

Strongest source: `fw/rtl/memory/memory_sdram.sv`

Source-derived facts:
- 100 MHz controller clock
- CAS latency 2
- burst length 1
- `T_RCD=15 ns`
- `T_RP=15 ns`
- `T_RC=60 ns`
- `T_RAS=37 ns`
- refresh interval about 7.8125 us

Critical address split:
- active bank+row identity: `mem_bus.address[25:11]`
- column: `mem_bus.address[10:1]`

With a 16-bit datapath, the active-row extent is 2048 bytes.

Inspect:
- `current_active_bank_row`
- row-hit test
- precharge/activate transitions
- refresh state handling
- bank/address command generation

## Arbitration

Strongest source: `fw/rtl/memory/memory_arbiter.sv`

Observed priority order:
1. N64
2. config/control
3. USB DMA
4. SD DMA

Non-N64 SDRAM requesters are gated while PI SDRAM activity is asserted.

Classification: **source-code-derived behavior**.

Physical question: whether host activity still perturbs measured performance at transaction gaps or through resources other than SDRAM arbitration.

## USB

Preserve:
- USB command protocol
- packet formats
- DMA engine
- host/deployer code
- error/recovery behavior
- attach/idle/active benchmark effects

Project-advertised peak USB/SD I/O around 23.8 MiB/s is not N64 PI throughput.

## SD

Preserve:
- SD command layer
- SD DMA path
- sector mapping
- virtual disk behavior
- save writeback interaction
- arbitration timing

## Config registers

Official register block at `0x1FFF_0000` includes:
- SCR
- DATA0
- DATA1
- IDENTIFIER
- KEY
- IRQ
- AUX

Identifier documented as `SCv2`.

## Firmware

Preserve separately:
- repository source revisions
- release binaries
- bootloader
- update/deployer tools
- release notes

Known release baseline:
- v2.20.2 (2024-11-18)

## Boot / reset

Official configuration exposes multiple boot modes, including direct modes that bypass the N64-side SC64 bootloader.

Important unresolved engineering questions:
- exact CPU/RCP initialization differences between boot modes
- host-triggered reset vs NMI vs FPGA reset semantics
- what state survives each reset path
- behavior after CPU lockup/exception
- unattended relaunch guarantees

## ROM upload / mapping

Normal ROM is SDRAM-backed. Extended ROM can use flash.

`ROM_WRITE_ENABLE` allows N64 writes into the normal ROM SDRAM region.

Potential Tensor64 use:
- mutable staging
- host-preloaded model chunks
- cartridge-resident scratch metadata
- crash/progress records

## Save emulation

The final 128 KiB of SDRAM is involved in save emulation in relevant modes. Preserve exact behavior for SRAM/FlashRAM/EEPROM modes and interactions with ROM shadowing.

## Debug interface

### AUX
Official docs describe AUX as a 32-bit N64<->PC USB ping-pong channel with no flow control and optional cartridge interrupt signaling.

Tensor64 recommendation:
- use sparse AUX markers outside measured intervals
- collect verbose state after the benchmark
- explicitly measure AUX perturbation rather than assuming zero cost

## Host tools

Preserve:
- official deployer
- command-line tools
- protocol libraries
- libdragon/libcart/UNFLoader integrations
- forks adding reset/debug features

## Benchmark contamination

Measure these as separate conditions:
- USB disconnected
- USB attached and idle
- AUX sparse signaling
- continuous USB logging
- SD idle
- queued SD DMA
- save writeback pending/active

Reason: USB and SD are explicit memory-system clients even though N64 PI activity receives priority protection.

## Known performance characteristics

Documented/source-derived:
- 2 KiB SDRAM active-row extent
- 100 MHz SDRAM controller
- tiny PI FIFO depth
- N64-priority arbiter
- 64 KiB decode-boundary caveat
- writable SDRAM-backed ROM option

Not yet established:
- sustained N64-visible MiB/s
- exact row-crossing penalty
- exact fastest stable PI timing per console/revision
- host traffic perturbation magnitude
- flash-backed ROM throughput
- PCB/revision timing differences

## Known failure modes / recovery

Still needs exhaustive issue/release-history collection for:
- hangs
- USB disconnects
- SD regressions
- reset failures
- firmware-version-specific behavior
- FPGA/PCB revision quirks
- save/writeback edge cases

## Unanswered questions

See [../../UNANSWERED_QUESTIONS.md](../../UNANSWERED_QUESTIONS.md).

## Evidence discipline

Every future claim should be labeled as one of:
- documented fact
- source-code-derived behavior
- physical-hardware observation
- emulator behavior
- community claim
- inference/hypothesis
