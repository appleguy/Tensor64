# Tensor64-Relevant N64 / SC64 Findings

## High-confidence source-derived findings

### SC64 has a 2 KiB SDRAM locality boundary
The official SDRAM controller maps `address[25:11]` to active bank+row and `address[10:1]` to column. With a 16-bit datapath, one active row spans 2048 bytes.

**Why it matters:** model weight layout should be tested for row-local vs row-crossing access.

### SC64 PI buffering is tiny
The PI FIFO is four 16-bit words deep: 8 bytes.

**Why it matters:** internal SDRAM row changes, refresh, and service latency may leak into N64-visible timing.

### N64 traffic is prioritized over USB/SD/config SDRAM clients
The arbiter orders N64 before config, USB DMA, and SD DMA, and gates non-N64 SDRAM clients during active PI SDRAM transactions.

**Why it matters:** host-side benchmark contamination is likely to concentrate at PI transaction gaps or other shared resources, not arbitrary SDRAM-cycle stealing during an active transaction. This last sentence is an inference and needs physical confirmation.

### ROM SDRAM can be writable
`ROM_WRITE_ENABLE` exposes mutable normal ROM-backed SDRAM to the N64.

**Why it matters:** possible staging, crash/progress metadata, host-preloaded working sets, or unconventional cartridge-side data structures.

### SC64 exposes a low-volume AUX channel
AUX is a 32-bit N64<->PC USB ping-pong interface.

**Why it matters:** sparse status/crash markers may perturb timing less than continuous logging, but this must be measured.

### SC64 PI decode has a 64 KiB crossing caveat
The SC64 documentation warns that device/bus selection uses the starting address's upper 16 bits.

**Why it matters:** benchmark DMA/page sizes and avoid assuming cross-boundary behavior is benign.

## Immediate benchmark matrix

### PI timing
Sweep practical combinations of:
- LAT
- PWD
- PGS
- RLS

Track:
- correctness
- issue-to-completion ticks
- CPU-visible wait
- requested bytes
- retries/errors/crashes

### DMA lengths
Test:
- tiny transfers
- cache-line-scale transfers
- 256 B
- 512 B
- 1 KiB
- 2 KiB
- 4 KiB
- 8 KiB+
- boundary-crossing variants

### SC64 locality
For fixed DMA length compare:
- fully within one 2 KiB row
- crossing one 2 KiB boundary
- many-row sequential
- pseudo-random rows

### Host interference
Compare:
- USB disconnected
- USB attached idle
- AUX-only markers
- continuous USB log traffic
- SD idle
- queued/active SD work
- save writeback activity

## N64-side questions that remain primary gaps

- PI vs SP DMA contention
- PI vs CPU RDRAM contention
- PI vs RSP execution overlap
- cache coherency requirements/cost
- RI/RDRAM timing programmability
- physical revision differences
- PAL/NTSC normalization
- long-running thermal/stability behavior

## Recovery / unattended testing

Promising architecture:
1. persist progress/crash state in reserved RDRAM;
2. optionally mirror compact state into writable SC64 SDRAM;
3. emit one AUX marker from the exception path;
4. retrieve detailed state after the measured interval;
5. use a proven remote reset/relaunch path.

Exact reset semantics remain unresolved and must be characterized before treating this as autonomous recovery.

## Evidence labels

Do not collapse these categories:
- documented fact
- source-code-derived behavior
- physical-hardware observation
- emulator behavior
- community claim
- inference/hypothesis


## Emulator caveat: RI/RDRAM initialization

Ares issue #350 explicitly states that ares largely skips real N64 RDRAM initialization/calibration and instead hardcodes RI state to resemble an already-initialized machine. The issue notes that this is similar to the state after a soft reset, while Mupen64 contains partial emulation of the calibration loop.

**Classification:** emulator/project-maintainer statement, not hardware documentation.

**Tensor64 implication:** do not use ares startup RI state or boot timing as evidence for cold physical-console RI/RDRAM initialization. For RI timing work, prioritize primary Rambus/N64 documentation and physical measurements; use emulator behavior only as a comparison point.

Ares also now models multiple RDRAM requesters explicitly (CPU caches/uncached access, SP DMA, PI DMA, SI/VI/AI/DP traffic), which makes its source useful as executable documentation for arbitration structure, but not automatically authoritative for physical timing.
