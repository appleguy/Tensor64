# N64 RI/RDRAM tuning plan

Date: 2026-10-04

Status: **standalone bring-up ROMs are ready; main-ROM integration remains dormant**. The shared PI-calibration worktree is intentionally untouched. `benchmarks/n64/rdram_probe/` now builds a read-only physical probe and a separately armed `RI_LATENCY` sweep ROM, while `rdram_tuning.[ch]` remains disconnected from the main Tensor64 ROM path.

## Why this exists

The N64 boot path calibrates and configures the Rambus memory system in
software. Nintendo's RCP header exposes writable RI registers at 0x04700000,
including mode, current control, transmit/receive selection, refresh timing,
and DMA latency/overlap. The RDRAM devices expose their own register bank at
0x03f00000, including delay, mode/current, refresh interval, RAS interval,
minimum interval, and address mapping.

That makes physical-console characterization worthwhile, but the failure mode
is much more dangerous than PI-domain tuning: an unstable memory setting can
corrupt the code and data implementing the benchmark itself.

## Current implementation

`rdram_tuning.[ch]` currently provides:

- read-only capture of RI state plus a retail-hardware RDRAM selector scan (five chip-select bits, physical address bits 11..15) that records plausible post-IPL3 device register sets without changing device timing;
- a parameter descriptor table with masks, risk classes, and sweepability;
- deterministic candidate generation around a captured baseline;
- a generic sweep runner that always restores the baseline after each probe;
- deterministic destructive memory-test patterns (zero, ones, AA/55, address,
  inverse address, walking one, and PRNG) plus first-error reporting and CRC32;
- deterministic access-order generation for sequential, reverse, 64-byte
  stride, 4-KiB stride, and pseudorandom stress;
- two activation barriers:
  1. the files are not in the Makefile or ROM execution path;
  2. MMIO writes compile out unless
     `T64_RDRAM_TUNING_ALLOW_WRITES=1` is deliberately supplied.

The generic write path deliberately supports RI fields only. It refuses raw
RDRAM-device writes even when writes are enabled. RDRAM register addressing
can target individual devices or broadcast via physical address bit 19;
MODE readback has inverted bits and some timing fields have write-only
semantics. That needs a device-aware layer before physical activation.

## First activation order

1. **Read-only inventory**
   - Capture RI_MODE, RI_CONFIG, RI_SELECT, RI_REFRESH, RI_LATENCY, RI_RERROR.
   - Capture the RDRAM register window and console/board metadata.
   - Repeat across cold boot, warm reset, Expansion Pak/no Expansion Pak where
     available, and multiple consoles.
2. **Baseline memory integrity**
   - Reserve a sacrificial uncached region that contains no executing code,
     stack, heap metadata, telemetry buffer, or DMA control structures.
   - Run all deterministic patterns before changing a register.
   - Verify through CPU cached and uncached aliases separately.
3. **RI_LATENCY only**
   - This is the first write sweep to activate.
   - Determine empirically which direction is more aggressive; do not encode
     that assumption into the generic sweep generator.
   - Restore the IPL3 value after every single candidate.
4. **RI_SELECT low/high nibble**
   - Sweep one nibble at a time and only after automatic crash recovery is
     known to survive memory-interface faults.
   - The literature disagrees on TX/RX naming/order; log raw nibbles first and
     resolve signal direction experimentally or from stronger documentation.
5. **RI_REFRESH delay / optimize**
   - Start with small deviations while preserving refresh enable.
   - Include long dwell tests because refresh failures can be temperature- and
     time-dependent rather than immediate.
6. **RDRAM_DELAY**
   - Implement device discovery and exact per-device restore first.
   - Run from a recovery design that does not depend on the RDRAM under test.
7. **RDRAM_MODE / current control, REF_INTERVAL, RAS_INTERVAL,
   MIN_INTERVAL**
   - Last tier. These can affect signal integrity, refresh, row timing, or
     fundamental framing constraints and can invalidate execution immediately.

## Tunable parameter inventory

### Tier A: highest expected Tensor64 value

| Parameter / experiment | Software control | Expected value | Risk | Notes |
| --- | --- | --- | --- | --- |
| PI domain-1 LAT/PWD/PGS/RLS | Verified writable PI regs | Very high | Medium-high | Already owned by the active PI agent; do not duplicate here. |
| RI_LATENCY | Verified writable RI reg | High | High | Nintendo header calls low 4 bits DMA latency/overlap. Directly relevant to memory request overlap/arbitration. |
| RI_SELECT | Verified writable RI reg | High | Boot-critical | Signal receive/transmit timing selection. IPL3 normally leaves a nonzero calibrated/configured value (commonly observed as 0x14). |
| RDRAM_DELAY | Verified RDRAM device reg | High | Boot-critical | Rambus programmable CAS delay values. Strong candidate after per-device restore exists. |
| RDRAM_RAS_INTERVAL | Verified RDRAM device reg | High | Boot-critical | Rambus row timing. Datasheet describes four timing intervals and write-only fields. |
| RDRAM_MIN_INTERVAL | Verified RDRAM device reg | High | Boot-critical | Minimum framing/refresh/powerdown intervals. |
| VI scanout load | Verified VI software control | High for headless inference | Low-medium | Disabling or minimizing active scanout removes a continuous RDRAM consumer. Measure decoder/RSP/PI throughput with VI active vs blank. |
| RDRAM placement/bank locality | Software memory layout | High | Low | Layout hot activations, DMA destinations, framebuffer, and scratch regions to test bank/row locality and contention. |
| PI DMA chunk size / alignment / queue timing | Software scheduling | High | Low | Not a timing register, but likely as important as register tuning for sustained weight streaming. |
| SP DMA block/count/skip scheduling | Verified SP DMA controls | High | Low-medium | Explore block size, count/skip, DRAM/DMEM alignment, and overlap with CPU/PI activity. |

### Tier B: potentially valuable, needs careful isolation

| Parameter / experiment | Software control | Expected value | Risk | Notes |
| --- | --- | --- | --- | --- |
| RI_REFRESH clean/dirty delay | Verified writable RI fields | Medium | Boot-critical | Could trade refresh overhead against retention margin; requires long-duration tests. |
| RI_REFRESH optimize | Verified writable RI bit | Medium | High | Measure rather than assume behavior. |
| RDRAM_REF_INTERVAL | Verified RDRAM device reg | Medium | Boot-critical | Refresh-frequency tuning; needs thermal/dwell testing. |
| RI_CONFIG current control | Verified writable RI fields | Medium | Boot-critical | Electrical rather than logical timing. Could change margin, especially across board/RDRAM revisions. |
| RDRAM_MODE | Verified RDRAM device reg | Medium | Boot-critical | Datasheet associates it with programmable output drive/current and calibration state. |
| CPU cached vs uncached buffer access | CPU/TLB/KSEG policy | Medium | Low | Quantify cache pollution, writeback cost, and best staging strategy for streamed weights. |
| TLB cacheability modes | Verified CPU page attribute | Medium | Medium | Worth measuring for mapped staging arenas; avoid changing executable mappings initially. |
| Interrupt frequency / polling strategy | Software | Medium | Low | VI/AI/SI/timer interrupts can perturb tight physical timing. Compare quiet polling mode against normal runtime. |
| AI disable / silence | Verified AI control | Low-medium | Low | Removes another RDRAM DMA client if audio is otherwise active. |
| SI/controller polling cadence | Software | Low | Low | Mostly useful for reducing benchmark noise. |
| RSP IMEM/DMEM placement and code layout | Software | Medium-high | Low | Instruction/data alignment, DMA destinations, and vector-load patterns can materially affect RSP kernels independent of RI timing. |

### Tier C: characterization, not an immediate speed knob

| Parameter / experiment | Status | Why record it |
| --- | --- | --- |
| RI_MODE operating/stop bits | Writable but boot-critical | Primarily control/state; useful for understanding initialization, not a normal performance sweep. |
| RI_CURRENT_LOAD | Write-only control action | Electrical calibration plumbing; do not poke casually. |
| RI_RERROR / RI_WERROR | Error/status controls | Essential observability during later sweeps. Clear/log between candidates. |
| RDRAM_CONFIG / device type | Device configuration | Identifies topology/capabilities; changing it is not a performance experiment. |
| RDRAM_DEVICE_ID | Device mapping | Needed for per-module discovery/restore. |
| RDRAM_REF_ROW | Test/refresh state | Characterization only. |
| RDRAM_ADDR_SELECT | Writable mapping | Could change bank/address mapping but is too destructive for early tuning. |
| RDRAM_DEVICE_MANUF | Read-only characterization | Correlate silicon vendor/revision with stable timing frontier. |
| Board revision / RCP date code / RDRAM type | Physical metadata | Correlate stable frontier with hardware generation and process variation. |
| Temperature and supply voltage | Physical condition | Timing/retention margin may shift materially; log during long sweeps. |

### Not currently treated as software performance knobs

- CPU/RCP master clock and PLL ratios: do not assume these are safely runtime
  writable merely because boot code configures related state.
- RDRAM address-map changes: technically writable, but classify as topology
  surgery rather than a timing optimization until recovery is bulletproof.
- Emulator-only timing constants: never tune these to make physical results
  look better. Physical measurements remain authoritative.

## Stress matrix to add when activation begins

Every candidate should eventually be tested under multiple simultaneous
requesters, not just a CPU memcpy:

1. CPU uncached write/read integrity.
2. CPU cached read/write plus explicit writeback/invalidate.
3. SP DMA RDRAM -> DMEM and DMEM -> RDRAM.
4. Sustained SC64 PI DMA into a disjoint RDRAM region.
5. PI DMA plus RSP compute overlap.
6. VI active versus blanked.
7. Optional RDP traffic for worst-case shared-memory contention.
8. Long retention dwell followed by full-memory verify for refresh changes.

The result record should include exact raw pre/post RI and RDRAM register
values, candidate ID, board revision, RCP/RDRAM markings if known, Expansion
Pak identity, temperature, supply voltage if available, first bad address,
expected/actual word, CRC, elapsed bytes/transactions, and whether recovery
was automatic.

## Recovery design before dangerous activation

Do not rely on executing ordinary C from RDRAM after changing the fundamental
Rambus timing. The safer design is:

- use the existing crash/watchdog/reset path for coarse recovery;
- make each candidate a single short transaction with baseline restore;
- before RDRAM-device timing writes, move the critical apply/probe/restore
  sequence into RSP IMEM/DMEM or another execution path whose instructions and
  critical state are not fetched from the RDRAM being destabilized;
- persist candidate progress before the dangerous write so a reset can report
  which setting failed;
- never sweep more than one field at a time until the single-parameter frontier
  is characterized.

## Sources used for the scaffolding

- Nintendo/SGI `rcp.h`: RDRAM register offsets and RI register offsets/bit
  descriptions, including RI refresh and DMA-latency fields:
  https://ultra64.ca/files/documentation/online-manuals/man/header/rcp.htm
- NEC uPD488170/uPD488130 RDRAM documentation: Delay, Mode, RefInterval,
  RasInterval, MinInterval and AddressSelect semantics.
- Mupen64Plus RDRAM/RI implementation: register addressing, broadcast address
  bit 19, MODE readback inversion, per-module mapping behavior.
- ares issue #350: confirms that real IPL3 performs RDRAM initialization and
  calibration by pushing operation until memory corruption is observed.
- libdragon/system-test boot documentation: commonly observed post-init
  RI_SELECT value of 0x14.

## Collision note

At creation time the checkout already had active uncommitted PI-calibration
changes in `benchmarks/n64/Makefile`, `benchmarks/n64/bench.c`,
`falcon_decoder.c`, SC64 telemetry files, and new `pi_calibration.[ch]`.
This work intentionally does not edit, stage, format, or build through those
files. Integration into the ROM should happen only after that PI work lands.
